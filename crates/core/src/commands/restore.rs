//! `restore` subcommand

use derive_setters::Setters;
use jiff::Timestamp;
use log::{debug, error, info, trace, warn};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use std::{cmp::Ordering, collections::BTreeMap, io::Read, path::PathBuf, sync::Mutex};

use itertools::Itertools;
use rayon::{ThreadPoolBuilder, prelude::*};
use walkdir::{DirEntry, WalkDir};

use crate::{
    backend::{
        FileType, ReadBackend,
        decrypt::DecryptReadBackend,
        local_destination::{LocalDestination, LocalDestinationErrorKind, LocalDestinationResult, same_special},
        node::{Node, NodeType},
    },
    blob::{BlobLocation, BlobLocations, DataId},
    error::{ErrorKind, RusticError, RusticResult},
    repofile::packfile::PackId,
    repository::{IndexedFull, IndexedTree, Open, Repository},
};

pub(crate) mod constants {
    /// The maximum number of reader threads to use for restoring.
    pub(crate) const MAX_READER_THREADS_NUM: usize = 20;
}

type Filenames = Vec<PathBuf>;
type RestoreInfo = BTreeMap<(PackId, BlobLocation), SmallVec<[FileLocation; 1]>>;

#[allow(clippy::struct_excessive_bools)]
#[cfg_attr(feature = "clap", derive(clap::Parser))]
#[derive(Debug, Copy, Clone, Default, Setters)]
#[setters(into)]
#[non_exhaustive]
/// Options for the `restore` command
pub struct RestoreOptions {
    /// Remove all files/dirs in destination which are not contained in snapshot.
    ///
    /// # Warning
    ///
    /// * Use with care, maybe first try this with `--dry-run`?
    #[cfg_attr(feature = "clap", clap(long))]
    pub delete: bool,

    /// Use numeric ids instead of user/group when restoring uid/gui
    #[cfg_attr(feature = "clap", clap(long))]
    pub numeric_id: bool,

    /// Don't restore ownership (user/group)
    #[cfg_attr(feature = "clap", clap(long, conflicts_with = "numeric_id"))]
    pub no_ownership: bool,

    /// Always read and verify existing files (don't trust correct modification time and file size)
    #[cfg_attr(feature = "clap", clap(long))]
    pub verify_existing: bool,

    /// Fail on destination traversal, removal, or metadata errors instead of logging warnings.
    #[cfg_attr(feature = "clap", clap(long))]
    pub strict: bool,

    /// Restore sparse files
    #[cfg_attr(feature = "clap", clap(long))]
    pub sparse: Option<SparseRestore>,
}

/// A file's stat as the restore saw it just before reading it to verify it (see [`FileTouch::Verified`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStat {
    /// Inode number (0 where the platform has none).
    pub ino: u64,
    /// Status-change time, ns since the epoch (0 where the platform has none).
    pub ctime_ns: i64,
    /// Modification time, ns since the epoch.
    pub mtime_ns: i64,
    /// Length in bytes.
    pub size: u64,
}

impl FileStat {
    /// Whether `meta` has another size or modification time: then somebody wrote to the file since, or put another one in its place.
    /// (Not by its other numbers: a new name or mode of it moves ctime, and some filesystems give out new inode numbers.)
    pub(crate) fn differs(&self, meta: &std::fs::Metadata) -> bool {
        let now = Self::of(meta);
        (self.size, self.mtime_ns) != (now.size, now.mtime_ns)
    }

    /// The stat of `meta`.
    #[must_use]
    pub fn of(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                ino: meta.ino(),
                ctime_ns: meta
                    .ctime()
                    .saturating_mul(1_000_000_000)
                    .saturating_add(meta.ctime_nsec()),
                mtime_ns: meta
                    .mtime()
                    .saturating_mul(1_000_000_000)
                    .saturating_add(meta.mtime_nsec()),
                size: meta.len(),
            }
        }
        #[cfg(not(unix))]
        {
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .and_then(|d| i64::try_from(d.as_nanos()).ok())
                .unwrap_or(0);
            Self {
                ino: 0,
                ctime_ns: 0,
                mtime_ns,
                size: meta.len(),
            }
        }
    }
}

/// What a restore did with one regular file (see [`OnFileFn`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileTouch {
    /// Trusted on size and mtime (not read), and its metadata already matched: not touched.
    Untouched,
    /// Read and found equal to its node (every blob matched): no content written, and its metadata set only if it
    /// didn't already match. With the file's stat taken from the open file just before that read: if the file's stat
    /// is still this one later, nothing changed it after the read began (a write moves ctime, whatever the clocks).
    Verified(FileStat),
    /// Written (in whole or in part), or made as a hardlink.
    Written,
}

/// Called by [`crate::Repository::restore_recording`] once per regular file, after its metadata is settled.
///
/// Called with its path relative to the destination, its node, and what the restore did with it ([`FileTouch`]).
pub type OnFileFn<'a> = dyn FnMut(&std::path::Path, &Node, FileTouch) + 'a;

/// Decides whether an existing file whose size and mtime match its node is trusted (not read).
///
/// Called with the file's path relative to the destination, its node, and the open file's metadata; false makes the
/// restore read and compare the file, as `verify_existing` does for every file.
pub type TrustFn<'a> = dyn FnMut(&std::path::Path, &Node, &std::fs::Metadata) -> bool + 'a;

#[derive(Serialize, Default, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
/// How zero ranges are written during restore.
pub enum SparseRestore {
    /// Write all bytes, including zeros.
    #[default]
    No,
    /// Punch zero ranges where supported, otherwise write actual zeros.
    ByContent,
    /// Like `ByContent`, but fail instead of writing dense zeros when hole punching is unsupported.
    ByContentRequired,
}

#[derive(Default, Debug, Clone, Copy)]
#[non_exhaustive]
/// Statistics for files or directories
pub struct FileDirStats {
    /// Number of files or directories to restore
    pub restore: u64,
    /// Number of files or directories which are unchanged (determined by date, but not verified)
    pub unchanged: u64,
    /// Number of files or directories which are verified and unchanged
    pub verified: u64,
    /// Number of files or directories which are modified
    pub modify: u64,
    /// Number of additional entries
    pub additional: u64,
}

#[derive(Default, Debug, Clone, Copy)]
#[non_exhaustive]
/// Restore statistics
pub struct RestoreStats {
    /// file statistics
    pub files: FileDirStats,
    /// directory statistics
    pub dirs: FileDirStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HardlinkKey {
    device_id: u64,
    inode: u64,
}

/// Restore the repository to the given destination.
///
/// # Type Parameters
///
/// * `P` - The progress bar type
/// * `S` - The type of the indexed tree
///
/// # Arguments
///
/// * `file_infos` - The restore information
/// * `repo` - The repository to restore
/// * `opts` - The restore options
/// * `node_streamer` - The node streamer to use
/// * `dest` - The destination to restore to
///
/// # Errors
///
/// * If the restore failed.
pub(crate) fn restore_repository<S: IndexedTree>(
    file_infos: RestorePlan,
    repo: &Repository<S>,
    opts: RestoreOptions,
    node_streamer: impl Iterator<Item = RusticResult<(PathBuf, Node)>>,
    dest: &LocalDestination,
    on_file: Option<&mut OnFileFn<'_>>,
) -> RusticResult<()> {
    repo.warm_up_wait(file_infos.to_packs().into_iter())?;
    let in_place = file_infos.in_place(dest);
    restore_contents(
        repo,
        dest,
        &file_infos.names,
        &in_place,
        &file_infos.seen(dest, &in_place),
        file_infos.file_lengths,
        file_infos.r,
        file_infos.restore_size,
        opts.sparse.unwrap_or_default(),
    )?;

    let p = repo.progress_spinner("setting metadata...");
    let read: BTreeMap<&PathBuf, Option<FileStat>> = file_infos
        .names
        .iter()
        .zip(file_infos.verified.iter().copied())
        .collect();
    restore_metadata(
        node_streamer,
        &file_infos.hardlink_candidates,
        &file_infos.groups,
        opts,
        dest,
        on_file.map(|f| (&read, f)),
    )?;
    p.finish();

    Ok(())
}

/// Collect restore information, scan existing files, create needed dirs and remove superfluous files
///
/// # Type Parameters
///
/// * `P` - The progress bar type.
/// * `S` - The type of the indexed tree.
///
/// # Arguments
///
/// * `repo` - The repository to restore.
/// * `node_streamer` - The node streamer to use.
/// * `dest` - The destination to restore to.
/// * `dry_run` - If true, don't actually restore anything, but only print out what would be done.
///
/// # Errors
///
/// * If a directory could not be created.
/// * If the restore information could not be collected.
#[allow(clippy::too_many_lines)]
pub(crate) fn collect_and_prepare<S: IndexedFull>(
    repo: &Repository<S>,
    opts: RestoreOptions,
    mut node_streamer: impl Iterator<Item = RusticResult<(PathBuf, Node)>>,
    dest: &LocalDestination,
    dry_run: bool,
    mut trust: Option<&mut TrustFn<'_>>,
) -> RusticResult<RestorePlan> {
    let p = repo.progress_spinner("collecting file information...");
    let dest_path = dest.path("").map_err(|err| {
        RusticError::with_source(
            ErrorKind::InputOutput,
            "Failed to resolve destination base path.",
            err,
        )
    })?;

    let mut stats = RestoreStats::default();
    let mut restore_infos = RestorePlan::default();
    // (a dry plan records, in walk order, the changes a real one makes to the destination as it walks, so a caller
    //  can check the plan first and then apply exactly those with `RestorePlan::apply_pending`)
    let pending = std::cell::RefCell::new(Vec::<PendingOp>::new());
    // (the directories a dry plan will create: nothing beneath one exists yet once the plan is applied, whatever the
    //  destination shows there now. A symlink in its place, say, leads elsewhere until apply removes it, and a file
    //  found through it must not count as already restored (sagebrush-agent#968 Codex))
    let created = std::cell::RefCell::new(std::collections::BTreeSet::<PathBuf>::new());
    // (the files, by device and inode, that a dry plan will remove: a file of the snapshot found at one of them (on a
    //  case-folding filesystem, `k` opens the extra `K` the plan removes; or a hard link) isn't there once the plan is
    //  applied, so it can't count as restored (sagebrush-agent#968 Codex round 3))
    let removed = std::cell::RefCell::new(std::collections::BTreeSet::<(u64, u64)>::new());
    // (the snapshot's files a dry plan read or trusted, with the file it opened, and how it was taken: one planned before
    //  the extra it opened was scheduled for removal (case folding with K before k in the walk's order) is put right
    //  after the walk, whether it was taken as already there or only partly (blobs matched from a file then removed))
    let matched = std::cell::RefCell::new(Vec::<(PathBuf, Node, (u64, u64), AddFileResult, usize)>::new());
    let mut additional_existing = false;
    // (a dry plan's record of each directory the walk found, by its path relative to the destination ("" for the
    //  destination itself) and identity: apply checks every directory it walks through against it)
    let seen_dirs = std::cell::RefCell::new(BTreeMap::<PathBuf, EntryId>::new());

    let next_entry = |walker: &mut walkdir::IntoIter| -> RusticResult<Option<DirEntry>> {
        for entry in walker {
            match entry {
                Ok(entry) => {
                    if dry_run && entry.file_type().is_dir() {
                        if let (Ok(rel), Some(id)) = (entry.path().strip_prefix(&dest_path), entry_id(&entry)) {
                            let _ = seen_dirs.borrow_mut().insert(rel.to_path_buf(), id);
                        }
                    }
                    return Ok(Some(entry));
                }
                // (with `delete`, an entry the walk can't read may hide additional entries that would then be left in
                //  place, so it fails the restore as in a strict one)
                Err(err) if opts.strict || opts.delete => {
                    return Err(RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Restore failed to inspect the destination.",
                        err,
                    ));
                }
                Err(err) => error!("Error during collection of files: {err:?}"),
            }
        }
        Ok(None)
    };

    let mut process_existing =
        |walker: &mut walkdir::IntoIter, entry: &DirEntry| -> RusticResult<Option<DirEntry>> {
            if entry.depth() == 0 {
                // don't process the root dir which should be existing
                return next_entry(walker);
            }

            debug!("additional {}", entry.path().display());
            let is_dir = entry.file_type().is_dir();
            if is_dir {
                stats.dirs.additional += 1;
            } else {
                stats.files.additional += 1;
            }
            match (opts.delete, dry_run, is_dir) {
                (true, true, true) => {
                    info!(
                        "would have removed the additional dir: {}",
                        entry.path().display()
                    );
                    let manifest = dir_manifest(entry);
                    // (the files beneath it are gone once applied too: see `removed`)
                    if let Some(m) = &manifest {
                        m.file_ids(&mut |id| {
                            let _ = removed.borrow_mut().insert((id.dev, id.ino));
                        });
                    }
                    pending.borrow_mut().push(PendingOp::RemoveDir(entry.path().to_path_buf(), manifest));
                }
                (true, true, false) => {
                    info!(
                        "would have removed the additional file: {}",
                        entry.path().display()
                    );
                    pending.borrow_mut().push(PendingOp::RemoveFile(entry.path().to_path_buf(), entry_id(entry)));
                    #[cfg(unix)]
                    if let Ok(m) = entry.metadata() {
                        use std::os::unix::fs::MetadataExt;
                        let _ = removed.borrow_mut().insert((m.dev(), m.ino()));
                    }
                }
                (true, false, true) => {
                    check_removal(entry.path(), "remove directory", dest.remove_dir(entry.path()))?;
                }
                (true, false, false) => {
                    check_removal(entry.path(), "remove file", dest.remove_file(entry.path()))?;
                }
                (false, _, _) => {
                    additional_existing = true;
                }
            }

            // don't descend into extra dirs
            if is_dir {
                walker.skip_current_dir();
            }
            next_entry(walker)
        };

    let mut process_node = |path: &PathBuf, node: &Node, exists: bool| -> RusticResult<_> {
        match node.node_type {
            NodeType::Dir => {
                if exists {
                    stats.dirs.modify += 1;
                    trace!("existing dir {}", path.display());
                } else {
                    stats.dirs.restore += 1;
                    debug!("to restore: {}", path.display());
                    if dry_run {
                        pending.borrow_mut().push(PendingOp::CreateDir(path.clone()));
                        let _ = created.borrow_mut().insert(path.clone());
                    }
                    if !dry_run {
                        dest.create_dir(path)
                            .map_err(|err| {
                                RusticError::with_source(
                                    ErrorKind::InputOutput,
                                    "Failed to create the directory `{path}`. Please check the path and try again.",
                                    err
                                )
                                .attach_context("path", path.display().to_string())
                            })?;
                    }
                }
            }
            NodeType::File => {
                if let Some(key) = hardlink_key(node) {
                    match restore_infos.hardlink_candidates.entry(key) {
                        std::collections::btree_map::Entry::Vacant(entry) => {
                            trace!("Adding hardlink candidate {}", path.display());
                            _ = entry.insert(path.clone());
                        }
                        // this is a hardlink to an existing candidate, will be processed later while setting metadata
                        std::collections::btree_map::Entry::Occupied(entry) => {
                            let canonical = entry.get();
                            restore_infos.groups.entry(canonical.clone()).or_insert_with(|| vec![canonical.clone()]).push(path.clone());
                            return Ok(());
                        }
                    }
                }
                // (beneath a directory this dry plan will create, nothing exists yet: see `created`)
                let absent = dry_run && {
                    let created = created.borrow();
                    path.ancestors().skip(1).any(|a| created.contains(a))
                };
                // collect blobs needed for restoring
                let added = restore_infos.add_file(
                    dest,
                    node,
                    path.clone(),
                    repo,
                    opts.verify_existing,
                    trust.as_deref_mut(),
                    absent,
                    &removed.borrow(),
                )?;
                if dry_run
                    && let Some(id) = restore_infos.last_opened
                {
                    // (Verified and Modify added the file as the last name; Existing added nothing)
                    let idx = restore_infos.names.len().saturating_sub(1);
                    matched.borrow_mut().push((path.clone(), node.clone(), id, added, idx));
                }
                match (exists, added) {
                    // Note that exists = false and Existing or Verified can happen if the file is changed between scanning the dir
                    // and calling add_file. So we don't care about exists but trust add_file here.
                    (_, AddFileResult::Existing) => {
                        stats.files.unchanged += 1;
                        trace!("identical file: {}", path.display());
                    }
                    (_, AddFileResult::Verified) => {
                        stats.files.verified += 1;
                        trace!("verified identical file: {}", path.display());
                    }
                    // TODO: The differentiation between files to modify and files to create could be done only by add_file
                    // Currently, add_file never returns Modify, but always New, so we differentiate based on exists
                    (true, AddFileResult::Modify) => {
                        stats.files.modify += 1;
                        debug!("to modify: {}", path.display());
                    }
                    (false, AddFileResult::Modify) => {
                        stats.files.restore += 1;
                        debug!("to restore: {}", path.display());
                    }
                }
            }
            _ => {} // nothing to do for symlink, device, etc.
        }
        Ok(())
    };

    let mut walker = WalkDir::new(&dest_path)
        .follow_links(false)
        .sort_by_file_name()
        .into_iter();

    let mut next_dst = next_entry(&mut walker)?;

    let mut next_node = node_streamer.next().transpose()?;

    loop {
        match (&next_dst, &next_node) {
            (None, None) => break,

            (Some(destination), None) => {
                next_dst = process_existing(&mut walker, destination)?;
            }
            (Some(destination), Some((path, node))) => {
                let target_path = dest.path(path).map_err(|err| {
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Invalid path in snapshot for restore destination: `{path}`.",
                        err,
                    )
                    .attach_context("path", path.display().to_string())
                })?;
                match destination.path().cmp(&target_path) {
                    Ordering::Less => {
                        next_dst = process_existing(&mut walker, destination)?;
                    }
                    Ordering::Equal => {
                        // process existing node
                        let mismatch = (node.is_dir() && !destination.file_type().is_dir())
                            || (node.is_file() && !destination.file_type().is_file())
                            // (one that is the snapshot's already stays)
                            || node.is_special() && !destination.metadata().is_ok_and(|there| same_special(destination.path(), &there, node));
                        if mismatch && node.is_dir() && !opts.delete {
                            // the existing entry stays, so the directory can't be created
                            if !dry_run {
                                return Err(RusticError::new(
                                    ErrorKind::InputOutput,
                                    "Cannot restore the directory `{path}`: the destination holds another type of entry there. Remove it or restore with --delete.",
                                )
                                .attach_context("path", path.display().to_string()));
                            }
                            warn!(
                                "would fail: {} is not a directory in the destination",
                                path.display()
                            );
                            pending.borrow_mut().push(PendingOp::NotADirectory(path.clone()));
                        }
                        if mismatch {
                            // if types do not match, first remove the existing file
                            next_dst = process_existing(&mut walker, destination)?;
                        } else {
                            next_dst = next_entry(&mut walker)?;
                        }
                        // with --delete the mismatching entry is gone, so it must be created anew
                        process_node(path, node, !(mismatch && opts.delete))?;
                        next_node = node_streamer.next().transpose()?;
                    }
                    Ordering::Greater => {
                        process_node(path, node, false)?;
                        next_node = node_streamer.next().transpose()?;
                    }
                }
            }
            (None, Some((path, node))) => {
                process_node(path, node, false)?;
                next_node = node_streamer.next().transpose()?;
            }
        }
    }

    if additional_existing {
        warn!("Note: additional entries exist in destination");
    }

    // (a file taken as already there whose opened file the plan removes after all (an extra planned later in the
    //  walk, as K is before k on a case-folding filesystem) isn't there once applied: restore it)
    if dry_run {
        let removed = removed.borrow();
        for (path, node, id, added, idx) in matched.into_inner() {
            if !removed.contains(&id) {
                continue;
            }
            match added {
                AddFileResult::Verified => {
                    restore_infos.unmatch_file(idx);
                    stats.files.verified = stats.files.verified.saturating_sub(1);
                    stats.files.restore += 1;
                }
                // (partly matched: the blobs it would keep, or lend to other files, come from a file that is then
                //  removed; every one is written instead)
                AddFileResult::Modify => restore_infos.unmatch_file(idx),
                AddFileResult::Existing => {
                    // (it was counted as matched, unread: it isn't any more)
                    restore_infos.matched_size = restore_infos.matched_size.saturating_sub(node.meta.size);
                    let _ = restore_infos.add_file(dest, &node, path, repo, opts.verify_existing, None, true, &removed)?;
                    stats.files.unchanged = stats.files.unchanged.saturating_sub(1);
                    stats.files.restore += 1;
                }
            }
        }
    }
    let anew = restore_infos.in_place(dest);
    restore_infos.anew_size = restore_infos.r.iter()
        .map(|((_, bl), fls)| u64::from(bl.data_length()) * fls.iter().filter(|fl| fl.matches && anew[fl.file_idx].is_none()).count() as u64)
        .sum();
    restore_infos.stats = stats;
    restore_infos.pending = pending.into_inner();
    restore_infos.seen_dirs = seen_dirs.into_inner();
    p.finish();

    Ok(restore_infos)
}

/// A destination entry's identity, as walked (not followed): its device, inode and type, its ctime (which the kernel
/// sets on every change, creation included, and nothing else can set), and, for anything but a directory, its size and
/// mtime. An entry deleted and made again, even at the same inode, has a later ctime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EntryId {
    dev: u64,
    ino: u64,
    kind: u32,
    ctime: (i64, i64),
    size: u64,
    mtime: (i64, i64),
}

impl EntryId {
    const S_IFMT: u32 = 0o170_000;
    const S_IFDIR: u32 = 0o040_000;

    #[cfg(unix)]
    fn of_metadata(m: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;
        Self::new(m.dev(), m.ino(), m.mode(), (m.ctime(), m.ctime_nsec()), m.size(), (m.mtime(), m.mtime_nsec()))
    }

    #[cfg(unix)]
    #[allow(trivial_numeric_casts)] // (the field types differ between systems)
    fn of_stat(st: &rustix::fs::Stat) -> Self {
        Self::new(
            st.st_dev as u64,
            st.st_ino as u64,
            st.st_mode as u32,
            (st.st_ctime as i64, st.st_ctime_nsec as i64),
            st.st_size as u64,
            (st.st_mtime as i64, st.st_mtime_nsec as i64),
        )
    }

    fn new(dev: u64, ino: u64, mode: u32, ctime: (i64, i64), size: u64, mtime: (i64, i64)) -> Self {
        let kind = mode & Self::S_IFMT;
        // (a directory's size and mtime change with its entries; its ctime does too, and is what's compared)
        let (size, mtime) = if kind == Self::S_IFDIR { (0, (0, 0)) } else { (size, mtime) };
        Self { dev, ino, kind, ctime, size, mtime }
    }

    /// The same entry: same device, inode and type.
    fn same_entry(&self, other: &Self) -> bool {
        (self.dev, self.ino, self.kind) == (other.dev, other.ino, other.kind)
    }
}

/// A destination entry's identity, as walked (not followed); None where it can't be read.
fn entry_id(entry: &DirEntry) -> Option<EntryId> {
    #[cfg(unix)]
    {
        entry.metadata().ok().map(|m| EntryId::of_metadata(&m))
    }
    #[cfg(not(unix))]
    {
        let _ = entry;
        None
    }
}

/// What a dry plan saw of a directory it will remove: its identity, and each entry beneath it, by name.
#[derive(Debug, Clone)]
struct DirManifest {
    id: EntryId,
    entries: BTreeMap<std::ffi::OsString, ManifestEntry>,
}

#[derive(Debug, Clone)]
enum ManifestEntry {
    Dir(DirManifest),
    Other(EntryId),
}

impl DirManifest {
    fn file_ids(&self, f: &mut impl FnMut(&EntryId)) {
        for e in self.entries.values() {
            match e {
                ManifestEntry::Dir(d) => d.file_ids(f),
                ManifestEntry::Other(id) => f(id),
            }
        }
    }
}

/// The manifest of an additional directory the walk found (read through handles, never following a symlink); None
/// where it can't be read or isn't the directory the walk found, so applying its removal is refused.
fn dir_manifest(entry: &DirEntry) -> Option<DirManifest> {
    #[cfg(unix)]
    {
        let walked = entry_id(entry)?;
        let m = nofollow::manifest(entry.path()).ok()?;
        (m.id.same_entry(&walked) && m.id.ctime == walked.ctime).then_some(m)
    }
    #[cfg(not(unix))]
    {
        let _ = entry;
        None
    }
}

/// A change to the destination that a real plan makes as it walks, recorded by a dry one (see
/// [`RestorePlan::apply_pending`]).
#[derive(Debug, Clone)]
enum PendingOp {
    /// Remove an additional directory (with `delete`): its path, and what was in it when walked
    RemoveDir(PathBuf, Option<DirManifest>),
    /// Remove an additional file (with `delete`): its path, and its identity when walked
    RemoveFile(PathBuf, Option<EntryId>),
    /// Create a directory the destination lacks
    CreateDir(PathBuf),
    /// The destination holds another type of entry where a directory must go, and `delete` is off: a real plan fails
    NotADirectory(PathBuf),
}

impl RestorePlan {
    /// Take file `idx` (verified, or partly matched) as not there after all: each of its blob locations is to be
    /// written, none is read from it, and it isn't reported as verified.
    fn unmatch_file(&mut self, idx: usize) {
        for ((_, bl), fls) in &mut self.r {
            for fl in fls.iter_mut().filter(|fl| fl.file_idx == idx && fl.matches) {
                fl.matches = false;
                let length: u64 = bl.data_length().into();
                self.matched_size = self.matched_size.saturating_sub(length);
                self.restore_size += length;
            }
        }
        for of in [&mut self.verified, &mut self.compared] {
            if let Some(v) = of.get_mut(idx) {
                *v = None;
            }
        }
    }

    /// Make the changes to the destination that a real plan would have made while walking, recorded by this dry
    /// plan: remove additional entries (with `delete`) and create missing directories, in walk order. With this, a
    /// caller can plan dry (no change to the destination), check the plan (its size, say), and only then change
    /// anything, then [`Repository::restore`] this same plan. A real (not dry) plan has nothing pending.
    ///
    /// # Errors
    ///
    /// * If a directory can't be created, or an entry can't be removed (strict or not). A directory that isn't
    ///   owner-writable is made so for the change in it, then has its mode put back.
    /// * If a directory must go where the destination holds another type of entry and `delete` is off.
    /// * On unix: if an entry to change, or one of its ancestors, is no longer what the plan walked. On other systems
    ///   entries are removed by path, without this check.
    pub fn apply_pending(&self, dest: &LocalDestination, _opts: &RestoreOptions) -> RusticResult<()> {
        #[cfg(unix)]
        {
            self.apply_pending_unix(dest)
        }
        #[cfg(not(unix))]
        {
            self.apply_pending_by_path(dest)
        }
    }

    /// `apply_pending` by path (systems without the handle-relative calls). This does NOT re-validate: an entry is
    /// removed by its path, whatever is there now, and a path may lead through a link. A caller that applies
    /// `delete` on such a system while others can change the destination needs its own handle-based path.
    #[cfg(not(unix))]
    fn apply_pending_by_path(&self, dest: &LocalDestination) -> RusticResult<()> {
        for op in &self.pending {
            match op {
                PendingOp::RemoveDir(p, _) => {
                    check_removal(p, "remove directory", dest.remove_dir(p))?;
                }
                PendingOp::RemoveFile(p, _) => {
                    check_removal(p, "remove file", dest.remove_file(p))?;
                }
                PendingOp::CreateDir(p) => dest.create_dir(p).map_err(|err| {
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Failed to create the directory `{path}`. Please check the path and try again.",
                        err,
                    )
                    .attach_context("path", p.display().to_string())
                })?,
                PendingOp::NotADirectory(p) => return Err(not_a_directory(p)),
            }
        }
        Ok(())
    }

    /// `apply_pending` relative to one handle on the destination. Each change walks to its parent directory through
    /// handles opened without following a symlink, and every directory on the way must still be the one the plan's
    /// walk found (or one this apply made): same device, inode and type, and the same ctime until this apply changes
    /// that directory itself. A removal first checks that the entry is still the one the plan walked (same identity,
    /// ctime included, so a file made again at a reused inode differs). A directory is removed entry by entry: only what
    /// the plan saw beneath it, unchanged, is removed; anything new or changed stops the apply and is kept. A removal
    /// whose identity the walk couldn't read is refused. The changes are made after the whole dry walk, so the
    /// destination may have changed in between; anything that isn't as planned is refused, and nothing more is
    /// changed. (A change within the filesystem's timestamp granularity of the walk's own reading, at the same inode,
    /// can't be told apart.)
    #[cfg(unix)]
    fn apply_pending_unix(&self, dest: &LocalDestination) -> RusticResult<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let root = dest.path("").map_err(|err| {
            RusticError::with_source(ErrorKind::InputOutput, "Failed to resolve the destination.", err)
        })?;
        let changed = |p: &std::path::Path| {
            RusticError::new(
                ErrorKind::InputOutput,
                "The destination changed while the restore was planned: `{path}` is no longer what the plan found there. Nothing more was changed; run it again.",
            )
            .attach_context("path", p.display().to_string())
        };
        let io = |p: &std::path::Path, what: &'static str, err: std::io::Error| {
            RusticError::with_source(ErrorKind::InputOutput, what, err).attach_context("path", p.display().to_string())
        };
        let rootfd = nofollow::open_root(&root).map_err(|e| io(&root, "Failed to open the destination `{path}`.", e))?;
        let mut state = nofollow::Checked { seen: &self.seen_dirs, made: BTreeMap::new(), touched: std::collections::BTreeSet::new(), unlinked: std::collections::BTreeSet::new() };
        if !state.dir_ok(std::path::Path::new(""), &rootfd) {
            return Err(changed(&root));
        }
        for op in &self.pending {
            match op {
                PendingOp::RemoveFile(p, id) => {
                    let rel = p.strip_prefix(&root).map_err(|_| changed(p))?;
                    let Ok((dir, name)) = state.parent(&rootfd, rel) else { return Err(changed(p)) };
                    let Some(st) = nofollow::stat(&dir, &name) else { continue }; // (already gone)
                    let Some(id) = id else { return Err(changed(p)) };
                    if !state.entry_ok(id, &EntryId::of_stat(&st)) {
                        return Err(changed(p));
                    }
                    let res = state.unlink(&dir, &name, &st);
                    check_removal(p, "remove file", res.map_err(crate::backend::local_destination::LocalDestinationErrorKind::FileRemovalFailed))?;
                }
                PendingOp::RemoveDir(p, manifest) => {
                    let rel = p.strip_prefix(&root).map_err(|_| changed(p))?;
                    let Ok((dir, name)) = state.parent(&rootfd, rel) else { return Err(changed(p)) };
                    if nofollow::stat(&dir, &name).is_none() {
                        continue; // (already gone)
                    }
                    let Some(m) = manifest else { return Err(changed(p)) };
                    match state.remove_tree(&dir, &name, m) {
                        Ok(true) => {}
                        Ok(false) => return Err(changed(p)),
                        Err(e) => check_removal(p, "remove directory", Err(crate::backend::local_destination::LocalDestinationErrorKind::FileRemovalFailed(e)))?,
                    }
                }
                PendingOp::CreateDir(p) => {
                    let Ok((dir, name)) = state.parent(&rootfd, p) else { return Err(changed(p)) };
                    state.mkdir(&dir, &name, p).map_err(|e| io(p, "Failed to create the directory `{path}`. Please check the path and try again.", e))?;
                }
                PendingOp::NotADirectory(p) => return Err(not_a_directory(p)),
            }
        }
        Ok(())
    }
}

fn not_a_directory(p: &std::path::Path) -> Box<RusticError> {
    RusticError::new(
        ErrorKind::InputOutput,
        "Cannot restore the directory `{path}`: the destination holds another type of entry there. Remove it or restore with --delete.",
    )
    .attach_context("path", p.display().to_string())
}

/// Directory-handle-relative file operations that never follow a symlink below the handle they start from.
#[cfg(unix)]
mod nofollow {
    use super::{DirManifest, EntryId, ManifestEntry};
    use rustix::fs::{AtFlags, FileType, Mode, OFlags, Stat};
    use std::collections::{BTreeMap, BTreeSet};
    use std::ffi::{CStr, CString, OsStr};
    use std::io;
    use std::os::fd::OwnedFd;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path, PathBuf};

    fn dir_flags() -> OFlags {
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC
    }

    /// Open the directory `path` as given (the destination root, chosen by the caller).
    pub(super) fn open_root(path: &Path) -> io::Result<OwnedFd> {
        Ok(rustix::fs::open(path, dir_flags(), Mode::empty())?)
    }

    /// Open the directory `name` in `dir` without following a symlink.
    fn open_sub(dir: &OwnedFd, name: &OsStr) -> io::Result<OwnedFd> {
        Ok(rustix::fs::openat(dir, name, dir_flags() | OFlags::NOFOLLOW, Mode::empty())?)
    }

    /// The entry `name` in `dir` itself (not followed), or None if it is missing.
    pub(super) fn stat(dir: &OwnedFd, name: &CStr) -> Option<Stat> {
        rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW).ok()
    }

    fn is_dir(st: &Stat) -> bool {
        FileType::from_raw_mode(st.st_mode) == FileType::Directory
    }

    #[allow(trivial_numeric_casts)] // (the field types differ between systems)
    fn id_of(st: &Stat) -> (u64, u64) {
        (st.st_dev as u64, st.st_ino as u64)
    }

    /// The manifest of the directory at `path` (opened without following a symlink at its last name), read through
    /// handles.
    pub(super) fn manifest(path: &Path) -> io::Result<DirManifest> {
        let fd = rustix::fs::open(path, dir_flags() | OFlags::NOFOLLOW, Mode::empty())?;
        manifest_of(&fd)
    }

    fn manifest_of(fd: &OwnedFd) -> io::Result<DirManifest> {
        let id = EntryId::of_stat(&rustix::fs::fstat(fd)?);
        let mut entries = BTreeMap::new();
        for e in rustix::fs::Dir::read_from(fd)? {
            let e = e?;
            let n = e.file_name();
            if n.to_bytes() == b"." || n.to_bytes() == b".." {
                continue;
            }
            let st = rustix::fs::statat(fd, n, AtFlags::SYMLINK_NOFOLLOW)?;
            let name = OsStr::from_bytes(n.to_bytes()).to_os_string();
            let entry = if is_dir(&st) {
                let sub = open_sub(fd, &name)?;
                let m = manifest_of(&sub)?;
                if m.id.ino != id_of(&st).1 {
                    return Err(io::Error::other("changed while read"));
                }
                ManifestEntry::Dir(m)
            } else {
                ManifestEntry::Other(EntryId::of_stat(&st))
            };
            let _ = entries.insert(name, entry);
        }
        Ok(DirManifest { id, entries })
    }

    /// An apply's checks: the directories the plan's walk found, those this apply made, the directories it changed
    /// itself (their ctime moves), and the inodes it unlinked a name of (a hard link's other names change ctime too).
    pub(super) struct Checked<'a> {
        pub(super) seen: &'a BTreeMap<PathBuf, EntryId>,
        pub(super) made: BTreeMap<PathBuf, EntryId>,
        pub(super) touched: BTreeSet<(u64, u64)>,
        pub(super) unlinked: BTreeSet<(u64, u64)>,
    }

    impl Checked<'_> {
        /// Whether the open directory `fd`, at `rel` below the destination, is the one the walk found there (or this
        /// apply made).
        pub(super) fn dir_ok(&self, rel: &Path, fd: &OwnedFd) -> bool {
            let Ok(st) = rustix::fs::fstat(fd) else { return false };
            let now = EntryId::of_stat(&st);
            match self.seen.get(rel).or_else(|| self.made.get(rel)) {
                Some(want) => want.same_entry(&now) && (want.ctime == now.ctime || self.touched.contains(&id_of(&st))),
                None => false,
            }
        }

        /// Whether an entry still has the identity the plan recorded (its ctime too, unless this apply unlinked
        /// another name of its inode).
        pub(super) fn entry_ok(&self, want: &EntryId, now: &EntryId) -> bool {
            want.same_entry(now)
                && (*want == *now || (want.size, want.mtime) == (now.size, now.mtime) && self.unlinked.contains(&(now.dev, now.ino)))
        }

        /// The parent directory of `rel` (a relative path of normal components), walked one component at a time
        /// without following a symlink, each one checked (see `dir_ok`), and the last component's name.
        pub(super) fn parent(&self, root: &OwnedFd, rel: &Path) -> io::Result<(OwnedFd, CString)> {
            let names: Vec<&OsStr> = rel
                .components()
                .map(|c| match c {
                    Component::Normal(n) => Ok(n),
                    _ => Err(io::Error::from(io::ErrorKind::InvalidInput)),
                })
                .collect::<io::Result<_>>()?;
            let (last, dirs) = names.split_last().ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
            let mut dir = root.try_clone()?;
            let mut at = PathBuf::new();
            for d in dirs {
                dir = open_sub(&dir, d)?;
                at.push(d);
                if !self.dir_ok(&at, &dir) {
                    return Err(io::Error::other("changed"));
                }
            }
            Ok((dir, CString::new(last.as_bytes()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?))
        }

        fn note_change(&mut self, dir: &OwnedFd) {
            if let Ok(st) = rustix::fs::fstat(dir) {
                let _ = self.touched.insert(id_of(&st));
            }
        }

        /// Run `f` with the directory `dir` owner-writable: one that isn't (a `0555` directory, say) is made so for
        /// `f` and has its mode put back after, whatever `f` returns. A directory whose mode can't be changed (one
        /// owned by another user) is left as it is, and `f`'s change in it fails as it would have. Both mode changes
        /// are this apply's own, so the directory's moved ctime isn't taken for a change by someone else.
        fn with_write<T>(&mut self, dir: &OwnedFd, f: impl FnOnce(&mut Self) -> io::Result<T>) -> io::Result<T> {
            let old = rustix::fs::fstat(dir).ok().map(|st| st.st_mode & 0o7777);
            let made = match old {
                Some(m) if m & 0o200 == 0 => {
                    rustix::fs::fchmod(dir, Mode::from_raw_mode(m | 0o200)).is_ok()
                }
                _ => false,
            };
            if made {
                self.note_change(dir);
            }
            let res = f(self);
            if let (true, Some(m)) = (made, old) {
                let back = rustix::fs::fchmod(dir, Mode::from_raw_mode(m));
                self.note_change(dir);
                if let Err(e) = back {
                    return res.and(Err(e.into()));
                }
            }
            res
        }

        pub(super) fn unlink(&mut self, dir: &OwnedFd, name: &CStr, st: &Stat) -> io::Result<()> {
            self.with_write(dir, |me| {
                rustix::fs::unlinkat(dir, name, AtFlags::empty())?;
                let _ = me.unlinked.insert(id_of(st));
                me.note_change(dir);
                Ok(())
            })
        }

        /// Make the directory `name` in `dir` (at `rel`); one already there (a real directory, not followed) is fine.
        /// Either way it is recorded as made here.
        pub(super) fn mkdir(&mut self, dir: &OwnedFd, name: &CStr, rel: &Path) -> io::Result<()> {
            match self.with_write(dir, |_| Ok(rustix::fs::mkdirat(dir, name, Mode::from_raw_mode(0o777))))? {
                Ok(()) => self.note_change(dir),
                Err(rustix::io::Errno::EXIST) if stat(dir, name).is_some_and(|st| is_dir(&st)) => {}
                Err(e) => return Err(e.into()),
            }
            let sub = open_sub(dir, OsStr::from_bytes(name.to_bytes()))?;
            let st = rustix::fs::fstat(&sub)?;
            let _ = self.made.insert(rel.to_path_buf(), EntryId::of_stat(&st));
            Ok(())
        }

        /// Remove the directory `name` in `dir` as the plan saw it (`m`), entry by entry, never following a symlink
        /// (one inside is removed as the link it is). False, with whatever isn't as planned kept, if the directory or
        /// anything beneath it isn't: an entry the plan didn't see, or one that changed.
        pub(super) fn remove_tree(&mut self, dir: &OwnedFd, name: &CStr, m: &DirManifest) -> io::Result<bool> {
            let Some(st) = stat(dir, name) else { return Ok(true) }; // (already gone)
            if !(m.id == EntryId::of_stat(&st) || m.id.same_entry(&EntryId::of_stat(&st)) && self.touched.contains(&id_of(&st))) {
                return Ok(false);
            }
            let sub = open_sub(dir, OsStr::from_bytes(name.to_bytes()))?;
            if id_of(&rustix::fs::fstat(&sub)?) != id_of(&st) {
                return Ok(false);
            }
            let mut children = vec![];
            for e in rustix::fs::Dir::read_from(&sub)? {
                let e = e?;
                let n = e.file_name();
                if n.to_bytes() != b"." && n.to_bytes() != b".." {
                    children.push(n.to_owned());
                }
            }
            let emptied = self.with_write(&sub, |me| {
                for child in children {
                    let Some(cst) = stat(&sub, &child) else { continue };
                    match m.entries.get(OsStr::from_bytes(child.to_bytes())) {
                        Some(ManifestEntry::Dir(cm)) if is_dir(&cst) => {
                            if !me.remove_tree(&sub, &child, cm)? {
                                return Ok(false);
                            }
                        }
                        Some(ManifestEntry::Other(id)) if !is_dir(&cst) && me.entry_ok(id, &EntryId::of_stat(&cst)) => {
                            me.unlink(&sub, &child, &cst)?;
                        }
                        _ => return Ok(false), // (not seen by the plan, or changed: kept)
                    }
                }
                Ok(true)
            })?;
            if !emptied {
                return Ok(false);
            }
            match self.with_write(dir, |_| Ok(rustix::fs::unlinkat(dir, name, AtFlags::REMOVEDIR)))? {
                Ok(()) => {
                    self.note_change(dir);
                    Ok(true)
                }
                // (something appeared after the listing: kept)
                Err(rustix::io::Errno::NOTEMPTY | rustix::io::Errno::EXIST) => Ok(false),
                Err(e) => Err(e.into()),
            }
        }
    }
}

/// Restore the metadata of the files and directories.
///
/// # Arguments
///
/// * `node_streamer` - The node streamer to use
/// * `opts` - The restore options to use
/// * `dest` - The destination to restore to
///
/// # Errors
///
/// * If the restore failed.
fn restore_metadata(
    mut node_streamer: impl Iterator<Item = RusticResult<(PathBuf, Node)>>,
    hardlink_candidates: &BTreeMap<HardlinkKey, PathBuf>,
    groups: &BTreeMap<PathBuf, Vec<PathBuf>>,
    opts: RestoreOptions,
    dest: &LocalDestination,
    mut recording: Option<(&BTreeMap<&PathBuf, Option<FileStat>>, &mut OnFileFn<'_>)>,
) -> RusticResult<()> {
    let mut dir_stack = Vec::new();
    while let Some((path, node)) = node_streamer.next().transpose()? {
        let mut linked = false;
        // Create hardlink directly, if this is one.
        if let Some(key) = hardlink_key(&node)
            && let Some(canonical) = hardlink_candidates.get(&key)
            && canonical != &path
        {
            linked = true;
            debug!(
                "restoring hardlink {} -> {}",
                path.display(),
                canonical.display()
            );
            dest.hard_link(canonical, &path).map_err(|err| {
                RusticError::with_source(
                    ErrorKind::InputOutput,
                    "Failed to recreate the hardlink `{path}` from `{canonical}`.",
                    err,
                )
                .attach_context("path", path.display().to_string())
                .attach_context("canonical", canonical.display().to_string())
            })?;
        }

        match node.node_type {
            NodeType::Dir => {
                // set metadata for all non-parent paths in stack
                while let Some((stackpath, _)) = dir_stack.last() {
                    if path.starts_with(stackpath) {
                        break;
                    }
                    let (path, node) = dir_stack.pop().unwrap();
                    set_metadata(dest, opts, &path, &node)?;
                }
                // push current path to the stack
                dir_stack.push((path, node));
            }
            NodeType::File if recording.is_some() => {
                let (read, on_file) = recording.as_mut().unwrap();
                // (a hardlink the restore made, or a file it wrote, is Written; one it read and found equal is
                //  Verified, and like an untouched one keeps its metadata (and so its ctime) when that already matches)
                let mut touch = match (linked, read.get(&path)) {
                    (true, _) | (false, Some(None)) => FileTouch::Written,
                    (false, Some(Some(stat))) => FileTouch::Verified(*stat),
                    (false, None) => FileTouch::Untouched,
                };
                let uid_gid = !opts.no_ownership && opts.numeric_id;
                let owner_irrelevant = opts.no_ownership || opts.numeric_id;
                if touch == FileTouch::Written
                    || !owner_irrelevant
                    || !dest.file_metadata_matches(&path, &node, uid_gid)
                {
                    if not_shared(dest, opts, groups, hardlink_candidates, &path, &node)? {
                        touch = FileTouch::Written;
                    }
                    set_metadata(dest, opts, &path, &node)?;
                }
                on_file(&path, &node, touch);
            }
            _ => {
                _ = not_shared(dest, opts, groups, hardlink_candidates, &path, &node)?;
                set_metadata(dest, opts, &path, &node)?;
            }
        }
    }

    // empty dir stack and set metadata
    for (path, node) in dir_stack.into_iter().rev() {
        set_metadata(dest, opts, &path, &node)?;
    }

    Ok(())
}

/// Before the metadata of the file at `path` is set: whether it had to be made anew for that, since it has another name than those the
/// snapshot gives it, which would get that metadata too. Not when it has it already.
#[cfg_attr(windows, allow(clippy::unnecessary_wraps, unused_variables))]
fn not_shared(
    dest: &LocalDestination,
    opts: RestoreOptions,
    groups: &BTreeMap<PathBuf, Vec<PathBuf>>,
    hardlink_candidates: &BTreeMap<HardlinkKey, PathBuf>,
    path: &PathBuf,
    node: &Node,
) -> RusticResult<bool> {
    #[cfg(not(windows))]
    {
        let canonical = hardlink_key(node).and_then(|key| hardlink_candidates.get(&key)).unwrap_or(path);
        // (the group is looked at last: else each of its names would look at all the others)
        if node.is_file()
            && dest.names_in_place(path, &[]).is_none()
            && !((opts.no_ownership || opts.numeric_id) && dest.file_metadata_matches(path, node, !opts.no_ownership))
            && dest.names_in_place(path, group(groups, canonical)).is_none()
        {
            debug!("making a file with other names anew: {}", path.display());
            dest.make_anew(path, opts.sparse.unwrap_or_default() != SparseRestore::No)
                .map_err(|err| restore_failed(path, "make a file anew that has other names", err))?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn hardlink_key(node: &Node) -> Option<HardlinkKey> {
    (matches!(node.node_type, NodeType::File)
        && node.meta.links > 1
        && node.meta.device_id != 0
        && node.meta.inode != 0)
        .then_some(HardlinkKey {
            device_id: node.meta.device_id,
            inode: node.meta.inode,
        })
}

/// Set the metadata of the given file or directory.
///
/// # Arguments
///
/// * `dest` - The destination to restore to
/// * `opts` - The restore options to use
/// * `path` - The path of the file or directory
/// * `node` - The node information of the file or directory
///
/// # Errors
///
/// If the metadata could not be set.
pub(crate) fn set_metadata(
    dest: &LocalDestination,
    opts: RestoreOptions,
    path: &PathBuf,
    node: &Node,
) -> RusticResult<()> {
    debug!("setting metadata for {}", path.display());
    let check = |action, result| check_restore_metadata(opts.strict, path, action, result);
    if let Err(err) = dest.create_special(path, node) {
        // (without it the restored tree isn't the snapshot's, so that ends the restore, strict or not; except for a device that this
        //  process may not make, whoever runs it: that is left out, as ever)
        #[cfg(not(windows))]
        if matches!(node.node_type, NodeType::Dev { .. } | NodeType::Chardev { .. }) && err.is_not_permitted() {
            dest.leave_out(path);
            return check("create special file", Err(err));
        }
        return Err(restore_failed(path, "create special file", err));
    }
    // (an entry that can't be looked at at all lacks all of it)
    if let Err(err) = dest.path(path).map(std::fs::symlink_metadata).and_then(|there| there.map_err(LocalDestinationErrorKind::OpeningFileFailed)) {
        dest.count_not_set(true, true, true);
        return check("set metadata", Err(err));
    }
    match (opts.no_ownership, opts.numeric_id) {
        (true, _) => {}
        (false, true) => check("set UID/GID", dest.set_uid_gid(path, &node.meta))?,
        (false, false) => check("set user/group", dest.set_user_group(path, &node.meta))?,
    }
    // (extended attributes on an owner-writable entry, then the mode: the kernel refuses `user.*` attributes on an entry
    //  without owner write, whether the snapshot makes it read-only (a 0555 directory, a 0444 file) or it is read-only
    //  here already. The final mode then also brings an access ACL set here in line with it, as chmod does: both were
    //  taken together at backup)
    #[cfg(unix)]
    let had = node.meta.mode.filter(|_| !node.is_symlink()).and_then(|_| {
        use std::os::unix::fs::PermissionsExt;
        let abs = dest.path(path).ok()?;
        let md = std::fs::symlink_metadata(&abs).ok()?;
        let mode = md.permissions().mode();
        if !md.file_type().is_symlink() && mode & 0o200 == 0 {
            let _ = std::fs::set_permissions(&abs, std::fs::Permissions::from_mode(mode | 0o200));
        }
        Some(mode & 0o7777)
    });
    let attributes = dest.set_extended_attributes(path, &node.meta.extended_attributes);
    let mode = dest.set_permission(path, node);
    #[cfg(unix)]
    if had.zip(node.meta.mode).is_some_and(|(had, to)| mode.is_ok() && had != crate::backend::ignore::mapper::nix_mapper::map_mode_from_go(to) & 0o7777) {
        dest.mode_changed();
    }
    let times = dest.set_times(path, &node.meta);
    dest.count_not_set(attributes.acl || mode.is_err(), times.is_err(), attributes.other);
    check("set extended attributes", attributes.failed.map_or(Ok(()), Err))?;
    check("set permissions", mode)?;
    check("set file times", times)?;
    Ok(())
}

/// A removal (with `delete`) that failed fails the restore, strict or not: the destination would otherwise keep an entry
/// the snapshot doesn't have, and say nothing.
fn check_removal(path: &std::path::Path, action: &str, result: LocalDestinationResult<()>) -> RusticResult<()> {
    result.map_err(|err| {
        RusticError::with_source(ErrorKind::InputOutput, "Restore failed to {action} `{path}`.", err)
            .attach_context("action", action)
            .attach_context("path", path.display().to_string())
    })
}

fn restore_failed(path: &std::path::Path, action: &str, err: LocalDestinationErrorKind) -> Box<RusticError> {
    // (by a name of its own, `too_large_attribute`, so that a caller can tell it from a disk without room)
    if let Some(name) = err.too_large_attribute().map(str::to_string) {
        return RusticError::with_source(
            ErrorKind::InputOutput,
            "Restore failed: the extended attribute `{too_large_attribute}` of `{path}` is too large for the filesystem there, which has room otherwise.",
            err,
        )
        .attach_context("too_large_attribute", name)
        .attach_context("path", path.display().to_string());
    }
    RusticError::with_source(ErrorKind::InputOutput, "Restore failed to {action} for `{path}`.", err)
        .attach_context("action", action)
        .attach_context("path", path.display().to_string())
}

fn check_restore_metadata(
    strict: bool,
    path: &std::path::Path,
    action: &str,
    result: LocalDestinationResult<()>,
) -> RusticResult<()> {
    if let Err(err) = result {
        // (the disk refuses, whatever it is for)
        if strict || err.is_the_disks() || err.too_large_attribute().is_some() {
            return Err(restore_failed(path, action, err));
        }
        warn!("restore {}: {action} failed: {err}", path.display());
    }
    Ok(())
}

struct PackInfo {
    pack_id: PackId,
    from_file: Option<(usize, u64, u32, DataId)>,
    locations: BlobLocations<SmallVec<[(usize, u64); 1]>>,
}

impl PackInfo {
    #[allow(clippy::result_large_err)]
    /// coalesce two `PackInfo` if possible
    fn coalesce(self, other: Self) -> Result<Self, (Self, Self)> {
        if self.pack_id == other.pack_id // if the pack is identical
           && self.from_file.is_none() // and we don't read from a present file
           // and the blobs can be coalesced
           && self.locations.can_coalesce(&other.locations)
        {
            Ok(Self {
                pack_id: self.pack_id,
                from_file: self.from_file,
                locations: self.locations.append(other.locations),
            })
        } else {
            Err((self, other))
        }
    }
}

/// [`restore_contents`] restores all files contents as described by `file_infos`
/// using the [`DecryptReadBackend`] `be` and writing them into the [`LocalDestination`] `dest`.
///
/// # Type Parameters
///
/// * `P` - The progress bar type.
/// * `S` - The state the repository is in.
///
/// # Arguments
///
/// * `repo` - The repository to restore.
/// * `dest` - The destination to restore to.
/// * `file_infos` - The restore information.
///
/// # Errors
///
/// * If the length of a file could not be set.
/// * If the restore failed.
#[allow(clippy::too_many_lines)]
fn restore_contents<S: Open>(
    repo: &Repository<S>,
    dest: &LocalDestination,
    filenames: &Filenames,
    in_place: &[Option<u64>],
    seen: &[Option<FileStat>],
    file_lengths: Vec<u64>,
    restore_info: RestoreInfo,
    restore_size: u64,
    sparse: SparseRestore,
) -> RusticResult<()> {
    let be = repo.dbe();

    // first create needed empty files, as they are not created later.
    for (i, _) in file_lengths.iter().enumerate().filter(|(_, size)| **size == 0) {
        let path = &filenames[i];
        match in_place[i] {
            Some(names) => dest.set_length(path, 0, names, seen[i].as_ref()),
            #[cfg(not(windows))]
            None => dest.begin_anew(path, 0, seen[i].as_ref()).and_then(crate::backend::local_destination::Anew::put_in_place),
            #[cfg(windows)]
            None => unreachable!("every file is written in place"),
        }
        .map_err(|err| {
            RusticError::with_source(
                ErrorKind::InputOutput,
                "Failed to set the length of the file `{path}`. Please check the path and try again.",
                err,
            )
            .attach_context("path", path.display().to_string())
        })?;
    }

    #[cfg(not(windows))]
    let anew = parts_anew(&restore_info, in_place);
    #[cfg(not(windows))]
    let lengths = file_lengths.clone();
    let sizes = &Mutex::new(file_lengths);

    let p = repo.progress_bytes("restoring file contents...");
    p.set_length(restore_size);

    let packs: Vec<_> = restore_info
        .into_iter()
        // (a blob every location of which already holds it needs no read at all: the planner verified those bytes.
        //  Without this filter its entry still became a read of the existing file, with nowhere to write it, so a
        //  verified file was read twice, once to verify and once here (sagebrush-agent#886))
        // (nor one that only files need which are made anew: they come after the others)
        .filter(|(_, fls)| fls.iter().any(|fl| !fl.matches && in_place[fl.file_idx].is_some()))
        .map(|((pack_id, bl), fls)| {
            let from_file = fls
                .iter()
                .find(|fl| fl.matches)
                .map(|fl| (fl.file_idx, fl.file_start, bl.data_length(), fl.id));

            let name_dests = fls
                .iter()
                .filter(|fl| !fl.matches && in_place[fl.file_idx].is_some())
                .map(|fl| (fl.file_idx, fl.file_start))
                .collect();

            PackInfo {
                pack_id,
                from_file,
                locations: BlobLocations::from_blob_location(bl, name_dests),
            }
        })
        // optimize reading from backend by reading many blobs in a row
        .coalesce(PackInfo::coalesce)
        .collect();

    let threads = constants::MAX_READER_THREADS_NUM;

    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|err| {
            RusticError::with_source(
                ErrorKind::Internal,
                "Failed to create the thread pool with `{num_threads}` threads. Please try again.",
                err,
            )
            .attach_context("num_threads", threads.to_string())
        })?;

    // try_for_each joins in-flight work before returning an I/O error. A restore
    // failure must not panic in a detached task or report successful completion.
    pool.install(|| {
        packs.into_par_iter().try_for_each(
            |PackInfo {
                 pack_id,
                 from_file,
                 locations:
                     BlobLocations {
                         offset,
                         length,
                         blobs,
                     },
             }|
             -> RusticResult<()> {
                if !blobs.is_empty() {
                    // read from existing file, if it still has that
                    let there = from_file.and_then(|(file_idx, offset_file, length_file, id)| {
                        dest.read_matching(&filenames[file_idx], offset_file, length_file.into(), &id)
                    });
                    let from_file = there.is_some();
                    let read_data = match there {
                        Some(data) => data,
                        // read needed part of the pack
                        None => be.read_partial(FileType::Pack, &pack_id, false, offset, length)?,
                    };

                    // Parallelize packs, not one queued task per repeated chunk reference.
                    for (bl, name_dests) in blobs {
                        let size = bl.data_length().into();
                        let data = if from_file {
                            read_data.clone()
                        } else {
                            let start = usize::try_from(bl.offset - offset)
                                .expect("convert from u32 to usize should not fail!");
                            let end = usize::try_from(bl.offset + bl.length - offset)
                                .expect("convert from u32 to usize should not fail!");
                            be.read_encrypted_from_partial(
                                &read_data[start..end],
                                bl.uncompressed_length,
                            )?
                        };

                        let zero_ranges = (sparse != SparseRestore::No)
                            .then(|| crate::backend::sparse::ZeroRanges::new(&data));
                        for (file_idx, start) in name_dests {
                            let path = &filenames[file_idx];
                            let names = in_place[file_idx].unwrap_or(1);
                            // Allocate file if it is not yet allocated
                            let mut sizes_guard = sizes.lock().unwrap();
                            let filesize = sizes_guard[file_idx];
                            if filesize > 0 {
                                dest.set_length(path, filesize, names, seen[file_idx].as_ref()).map_err(|err| {
                                    RusticError::with_source(
                                        ErrorKind::InputOutput,
                                        "Failed to set restore file length for `{path}`.",
                                        err,
                                    )
                                    .attach_context("path", path.display().to_string())
                                })?;
                                sizes_guard[file_idx] = 0;
                            }
                            drop(sizes_guard);
                            match sparse {
                                SparseRestore::No => dest.write_at(path, start, &data, names),
                                SparseRestore::ByContent | SparseRestore::ByContentRequired => dest
                                    .write_sparse_at(
                                        path,
                                        start,
                                        &data,
                                        sparse == SparseRestore::ByContentRequired,
                                        zero_ranges.as_ref().expect("sparse ranges were computed"),
                                        names,
                                    ),
                            }
                            .map_err(|err| {
                                RusticError::with_source(
                                    ErrorKind::InputOutput,
                                    "Failed to write restore contents for `{path}` at `{offset}`.",
                                    err,
                                )
                                .attach_context("path", path.display().to_string())
                                .attach_context("offset", start.to_string())
                            })?;
                            p.inc(size);
                        }
                    }
                }
                Ok(())
            },
        )
    })?;

    #[cfg(not(windows))]
    pool.install(|| {
        // (those of a few parts several at a time, and then the others, each with its own parts at the same time: so there are never more
        //  begun than there are threads)
        let one = |file_idx: usize, parts: &[Part], together: bool| -> RusticResult<()> {
            let path = &filenames[file_idx];
            let failed = |err| {
                RusticError::with_source(ErrorKind::InputOutput, "Failed to make the file `{path}` anew, which has other names.", err)
                    .attach_context("path", path.display().to_string())
            };
            let new = dest.begin_anew(path, lengths[file_idx], seen[file_idx].as_ref()).map_err(failed)?;
            let write = |part: &Part| -> RusticResult<()> {
                let there = part.from.and_then(|(file_idx, start)| dest.read_matching(&filenames[file_idx], start, part.length, &part.id));
                let data = if let Some(data) = there { data } else {
                    let (pack, bl) = &part.stored;
                    let data = be.read_partial(FileType::Pack, pack, false, bl.offset, bl.length)?;
                    be.read_encrypted_from_partial(&data, bl.uncompressed_length)?
                };
                new.write(part.start, &data, sparse != SparseRestore::No).map_err(failed)?;
                if !part.there {
                    p.inc(part.length);
                }
                Ok(())
            };
            if together { parts.par_iter().try_for_each(write)?; } else { parts.iter().try_for_each(write)?; }
            new.put_in_place().map_err(failed)
        };
        let (large, small): (Vec<_>, Vec<_>) = anew.iter().partition(|(_, parts)| parts.len() > 4);
        small.into_par_iter().try_for_each(|(file_idx, parts)| one(*file_idx, parts, false))?;
        large.into_iter().try_for_each(|(file_idx, parts)| one(*file_idx, parts, true))
    })?;

    p.finish();

    Ok(())
}

/// A part of a file that is made anew.
#[cfg(not(windows))]
struct Part {
    start: u64,
    length: u64,
    /// This file should have it, from there on: the old one itself, or another that was restored just before.
    from: Option<(usize, u64)>,
    stored: (PackId, BlobLocation),
    id: DataId,
    /// The old file has it.
    there: bool,
}

/// The parts of each file that is made anew, and where each comes from once the others are written.
#[cfg(not(windows))]
fn parts_anew(restore_info: &RestoreInfo, in_place: &[Option<u64>]) -> BTreeMap<usize, Vec<Part>> {
    let mut anew = BTreeMap::<usize, Vec<Part>>::new();
    for ((pack, bl), fls) in restore_info {
        for fl in fls.iter().filter(|fl| in_place[fl.file_idx].is_none()) {
            // (a name always has what matched: its old file isn't written into, and the new one has it at the same place)
            let from = if fl.matches { Some(fl) } else { fls.iter().find(|other| other.matches || in_place[other.file_idx].is_some()) };
            anew.entry(fl.file_idx).or_default().push(Part {
                start: fl.file_start,
                length: bl.data_length().into(),
                from: from.map(|from| (from.file_idx, from.file_start)),
                stored: (*pack, *bl),
                id: fl.id,
                there: fl.matches,
            });
        }
    }
    anew
}

/// Information about what will be restored.
///
/// Struct that contains information of file contents grouped by
/// 1) pack ID,
/// 2) blob within this pack
/// 3) the actual files and position of this blob within those
/// 4) Statistical information
#[derive(Debug, Default)]
pub struct RestorePlan {
    /// The names of the files to restore
    names: Filenames,
    /// The length of the files to restore
    file_lengths: Vec<u64>,
    /// Per entry of `names`: if that file was read and found equal to its node (verified, nothing to write), its stat
    /// from just before the read
    verified: Vec<Option<FileStat>>,
    /// Per entry of `names`: if that file was compared with its node, equal or not, its stat from just before that
    compared: Vec<Option<FileStat>>,
    /// The restore information
    r: RestoreInfo,
    /// candidates for hardlinks
    hardlink_candidates: BTreeMap<HardlinkKey, PathBuf>,
    /// For the first name of each file that the snapshot links to others, its canonical one: all of its names that are restored here
    groups: BTreeMap<PathBuf, Vec<PathBuf>>,
    /// The total restore size
    pub restore_size: u64,
    /// What restoring needs in room beyond `restore_size`: a file to write that has other names than those the snapshot gives it is
    /// made anew, so what is there already of its content takes room a second time. (Not files of which only the metadata changes.)
    pub anew_size: u64,
    /// The total size of matched content, i.e. content with needs no restore.
    pub matched_size: u64,
    /// Statistics about the restore.
    pub stats: RestoreStats,
    /// A dry plan's record of the changes a real one makes to the destination while walking (see `apply_pending`)
    pending: Vec<PendingOp>,
    /// A dry plan's record of the directories its walk found (see `apply_pending`)
    seen_dirs: BTreeMap<PathBuf, EntryId>,
    /// The file the last `add_file` opened (device, inode), if any
    last_opened: Option<(u64, u64)>,
}

/// [`FileLocation`] contains information about a file within a blob
#[derive(Debug)]
struct FileLocation {
    // TODO: The index of the file within ... ?
    file_idx: usize,
    /// The start of the file within the blob
    file_start: u64,
    /// The blob, which is the hash of what it holds
    id: DataId,
    /// Whether the file matches the blob
    ///
    /// This indicates that the file exists and these contents are already correct.
    matches: bool,
}

/// [`AddFileResult`] indicates the result of adding a file to [`FileLocation`]
// TODO: Add documentation!
#[derive(Debug, Clone, Copy)]
enum AddFileResult {
    Existing,
    Verified,
    Modify,
}

/// The names that the snapshot gives the file at `path`, of those that are restored here.
fn group<'a>(groups: &'a BTreeMap<PathBuf, Vec<PathBuf>>, path: &'a PathBuf) -> &'a [PathBuf] {
    groups.get(path).map_or_else(|| std::slice::from_ref(path), Vec::as_slice)
}

impl RestorePlan {
    /// Per file to restore: how many names it may have while it is written in place, or `None` when it has to be made anew
    /// ([`LocalDestination::names_in_place`]). For all of them before any is written: making one anew takes a name from the old file.
    fn in_place(&self, dest: &LocalDestination) -> Vec<Option<u64>> {
        let verified = self.verified.iter().map(Option::is_some);
        self.names.iter().zip(verified)
            .map(|(path, verified)| if verified { Some(1) } else { dest.names_in_place(path, group(&self.groups, path)) })
            .collect()
    }

    /// Per file to restore: what it has to be still like when it is first written to. The plan's comparison may be minutes old by then, and
    /// what somebody saved since isn't what the plan has compared.
    fn seen(&self, dest: &LocalDestination, in_place: &[Option<u64>]) -> Vec<Option<FileStat>> {
        let mut met = BTreeMap::<u64, Vec<usize>>::new();
        for (i, stat) in self.compared.iter().enumerate().filter_map(|(i, stat)| Some((i, stat.as_ref()?))) {
            met.entry(stat.ino).or_default().push(i);
        }
        let mut seen = self.compared.clone();
        // (one name here that is two of the snapshot's, in a directory that is mounted at two places of the destination: this restore itself
        //  changes what the second one is, so nothing can be told by its stat. Whether it is that is asked by its real directory)
        for of in met.values().filter(|of| of.len() > 1) {
            let mut names = BTreeMap::<_, Vec<usize>>::new();
            for i in of.iter().copied().filter(|i| in_place[*i].is_none() || self.verified[*i].is_none()) {
                names.entry(dest.real_name(&self.names[i])).or_default().push(i);
            }
            for i in names.into_iter().filter(|(name, of)| name.is_none() || of.len() > 1).flat_map(|(_, of)| of) {
                seen[i] = None;
            }
        }
        seen
    }

    /// Add the file to [`FileLocation`] using `index` to get blob information.
    ///
    /// # Type Parameters
    ///
    /// * `P` - The progress bar type.
    /// * `S` - The type of the indexed tree.
    ///
    /// # Arguments
    ///
    /// * `dest` - The destination to restore to.
    /// * `file` - The file to add.
    /// * `name` - The name of the file.
    /// * `repo` - The repository to restore.
    /// * `ignore_mtime` - If true, ignore the modification time of the file.
    /// * `trust` - If given, a file whose size and mtime match is trusted only if it returns true.
    ///
    /// # Errors
    ///
    /// * If the file could not be added.
    fn add_file<S: IndexedFull>(
        &mut self,
        dest: &LocalDestination,
        file: &Node,
        name: PathBuf,
        repo: &Repository<S>,
        ignore_mtime: bool,
        trust: Option<&mut TrustFn<'_>>,
        absent: bool,
        removed: &std::collections::BTreeSet<(u64, u64)>,
    ) -> RusticResult<AddFileResult> {
        // (`absent`: the file can't exist yet once the plan is applied, so nothing at its path now is looked at;
        //  `removed`: the files a dry plan will remove, by device and inode, which nothing may be matched against)
        let mut open_file = if absent { None } else { dest.get_matching_file(&name, file.meta.size) };
        #[cfg(unix)]
        if !removed.is_empty()
            && let Some(f) = &open_file
            && let Ok(m) = f.metadata()
        {
            use std::os::unix::fs::MetadataExt;
            if removed.contains(&(m.dev(), m.ino())) {
                open_file = None;
            }
        }
        #[cfg(not(unix))]
        let _ = removed;
        // (which file this call opened, for the dry plan's reconciliation after its walk)
        self.last_opened = None;
        #[cfg(unix)]
        if let Some(m) = open_file.as_ref().and_then(|f| f.metadata().ok()) {
            use std::os::unix::fs::MetadataExt;
            self.last_opened = Some((m.dev(), m.ino()));
        }

        // Empty files which exists with correct size should always return Ok(Existing)!
        if file.meta.size == 0
            && let Some(meta) = open_file
                .as_ref()
                .map(std::fs::File::metadata)
                .transpose()
                .map_err(|err|
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Failed to get the metadata of the file `{path}`. Please check the path and try again.",
                        err
                    )
                    .attach_context("path", name.display().to_string())
                )?
                && meta.len() == 0 {
                    // Empty file exists
                    return Ok(AddFileResult::Existing);
                }

        if !ignore_mtime
            && let Some(meta) = open_file
                .as_ref()
                .map(std::fs::File::metadata)
                .transpose()
                .map_err(|err|
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Failed to get the metadata of the file `{path}`. Please check the path and try again.",
                        err
                    )
                    .attach_context("path", name.display().to_string())
                )?
            {
                // TODO: This is the same logic as in backend/ignore.rs => consolidate!
                let mtime = meta
                    .modified()
                    .ok()
                    .and_then(|t| Timestamp::try_from(t).ok());
                if meta.len() == file.meta.size
                    && mtime == file.meta.mtime
                    && trust.is_none_or(|trust| trust(&name, file, &meta))
                {
                    // File exists with fitting mtime => we suspect this file is ok!
                    debug!("file {} exists with suitable size and mtime, accepting it!",name.display());
                    self.matched_size += file.meta.size;
                    return Ok(AddFileResult::Existing);
                }
            }

        // (the open file's stat before any byte of it is read: reported with a verified file, so the caller can tell
        //  whether anything changed it after the read began)
        let pre_stat = open_file
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map(|m| FileStat::of(&m));
        let file_idx = self.names.len();
        self.names.push(name);
        self.verified.push(None);
        self.compared.push(pre_stat);
        let mut open_file = open_file
            .take()
            .map(crate::backend::source_reader::SourceReader::<std::fs::File>::file)
            .transpose()
            .map_err(|err| {
                RusticError::with_source(
                    ErrorKind::InputOutput,
                    "Failed to open sparse verification reader.",
                    err,
                )
            })?;
        let mut zero_hash = None;
        let mut file_pos = 0;
        let mut has_unmatched = false;
        for id in file.content.iter().flatten() {
            let ie = repo.get_index_entry(id)?;
            let bl = ie.location;
            let length: u64 = bl.data_length().into();

            let matches = match open_file.as_mut() {
                None => false,
                Some(file) => blob_matches_with_holes(id, length, file, &mut zero_hash)?,
            };

            let blob_location = self.r.entry((ie.pack, bl)).or_default();
            blob_location.push(FileLocation {
                file_idx,
                file_start: file_pos,
                id: *id,
                matches,
            });

            if matches {
                self.matched_size += length;
            } else {
                self.restore_size += length;
                has_unmatched = true;
            }

            file_pos += length;
        }

        self.file_lengths.push(file_pos);

        if !has_unmatched
            && open_file.is_some()
            && let Some(stat) = pre_stat
        {
            self.verified[file_idx] = Some(stat);
            Ok(AddFileResult::Verified)
        } else {
            Ok(AddFileResult::Modify)
        }
    }

    /// Get a list of all pack files needed to perform the restore
    ///
    /// This can be used e.g. to warm-up those pack files before doing the actual restore.
    #[must_use]
    pub fn to_packs(&self) -> Vec<PackId> {
        self.r
            .iter()
            // filter out packs which we need
            .filter(|(_, fls)| fls.iter().all(|fl| !fl.matches))
            .map(|((pack, _), _)| *pack)
            .dedup()
            .collect()
    }
}

/// Whether the file at `path` (relative to `dest`) holds exactly `node`'s content: its size, then each blob's hash.
pub(crate) fn file_matches_node<S: IndexedFull>(
    repo: &Repository<S>,
    dest: &LocalDestination,
    path: &std::path::Path,
    node: &Node,
) -> RusticResult<bool> {
    let Some(file) = dest.get_matching_file(path, node.meta.size) else {
        return Ok(false);
    };
    let mut file = crate::backend::source_reader::SourceReader::<std::fs::File>::file(file)
        .map_err(|err| {
            RusticError::with_source(
                ErrorKind::InputOutput,
                "Failed to open a file to verify.",
                err,
            )
        })?;
    let mut zero_hash = None;
    let mut pos = 0;
    for id in node.content.iter().flatten() {
        let length: u64 = repo.get_index_entry(id)?.location.data_length().into();
        if !blob_matches_with_holes(id, length, &mut file, &mut zero_hash)? {
            return Ok(false);
        }
        pos += length;
    }
    Ok(pos == node.meta.size)
}

/// Verify discovered holes by their zero-content hash, without reading their logical bytes.
fn blob_matches_with_holes(
    id: &crate::blob::DataId,
    length: u64,
    file: &mut crate::backend::source_reader::SourceReader<std::fs::File>,
    zero_hash: &mut Option<(u64, crate::blob::DataId)>,
) -> RusticResult<bool> {
    let length_usize = usize::try_from(length).map_err(|err| {
        RusticError::with_source(ErrorKind::InputOutput, "Invalid verification length.", err)
    })?;
    let hole = file.skip_hole(length_usize).map_err(|err| {
        RusticError::with_source(
            ErrorKind::InputOutput,
            "Failed to discover verification holes.",
            err,
        )
    })?;
    if !hole {
        return Ok(id.blob_matches_reader(length, file));
    }
    let expected = match *zero_hash {
        Some((size, hash)) if size == length => hash,
        _ => {
            let hash = crate::crypto::hasher::hash_reader(std::io::repeat(0).take(length))
                .map_err(|err| {
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Failed to hash zero chunk.",
                        err,
                    )
                })?
                .into();
            *zero_hash = Some((length, hash));
            hash
        }
    };
    Ok(*id == expected)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn plan_with(pending: Vec<PendingOp>, root: &std::path::Path) -> RestorePlan {
        // (the destination itself, as the walk would have recorded it)
        let mut seen_dirs = BTreeMap::new();
        let _ = seen_dirs.insert(PathBuf::new(), EntryId::of_metadata(&std::fs::symlink_metadata(root).unwrap()));
        RestorePlan { pending, seen_dirs, ..RestorePlan::default() }
    }

    fn id(p: &std::path::Path) -> EntryId {
        EntryId::of_metadata(&std::fs::symlink_metadata(p).unwrap())
    }

    fn setup() -> (tempfile::TempDir, PathBuf, LocalDestination, RestoreOptions) {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("dest");
        std::fs::create_dir_all(root.join("d/e")).unwrap();
        std::fs::write(root.join("d/e/g"), b"g").unwrap();
        std::fs::write(root.join("f"), b"x").unwrap();
        let dest = LocalDestination::new(root.to_str().unwrap(), false, false).unwrap();
        (tmp, root, dest, RestoreOptions::default().delete(true))
    }

    #[test]
    fn apply_refuses_a_removal_whose_identity_was_not_read() {
        let (_tmp, root, dest, opts) = setup();
        for op in [PendingOp::RemoveFile(root.join("f"), None), PendingOp::RemoveDir(root.join("d"), None)] {
            assert!(plan_with(vec![op], &root).apply_pending(&dest, &opts).is_err());
        }
        assert!(root.join("f").is_file());
        assert!(root.join("d/e/g").is_file());
    }

    #[test]
    fn apply_removes_an_entry_whose_identity_matches() {
        let (_tmp, root, dest, opts) = setup();
        let ops = vec![
            PendingOp::RemoveFile(root.join("f"), Some(id(&root.join("f")))),
            PendingOp::RemoveDir(root.join("d"), Some(nofollow::manifest(&root.join("d")).unwrap())),
        ];
        plan_with(ops, &root).apply_pending(&dest, &opts).unwrap();
        assert!(!root.join("f").exists());
        assert!(!root.join("d").exists());
    }

    /// The identity includes the ctime: the same device, inode, type, size and mtime with another ctime (an entry
    /// made again at a reused inode) is refused, whatever the filesystem does with inodes.
    #[test]
    fn apply_refuses_an_entry_whose_ctime_differs() {
        let (_tmp, root, dest, opts) = setup();
        let mut other = id(&root.join("f"));
        other.ctime.1 = (other.ctime.1 + 1) % 1_000_000_000;
        assert!(plan_with(vec![PendingOp::RemoveFile(root.join("f"), Some(other))], &root).apply_pending(&dest, &opts).is_err());
        assert!(root.join("f").is_file());
        let mut m = nofollow::manifest(&root.join("d")).unwrap();
        let Some(ManifestEntry::Dir(e)) = m.entries.get_mut(std::ffi::OsStr::new("e")) else { panic!("no e") };
        let Some(ManifestEntry::Other(g)) = e.entries.get_mut(std::ffi::OsStr::new("g")) else { panic!("no g") };
        g.ctime.1 = (g.ctime.1 + 1) % 1_000_000_000;
        assert!(plan_with(vec![PendingOp::RemoveDir(root.join("d"), Some(m))], &root).apply_pending(&dest, &opts).is_err());
        assert!(root.join("d/e/g").is_file());
    }

    /// A directory is removed only as the plan saw it: an entry it didn't see is kept, with the directory.
    #[test]
    fn apply_keeps_an_entry_the_plan_did_not_see_in_a_directory_it_removes() {
        let (_tmp, root, dest, opts) = setup();
        let m = nofollow::manifest(&root.join("d")).unwrap();
        std::fs::write(root.join("d/e/new"), b"new").unwrap();
        assert!(plan_with(vec![PendingOp::RemoveDir(root.join("d"), Some(m))], &root).apply_pending(&dest, &opts).is_err());
        assert_eq!(std::fs::read(root.join("d/e/new")).unwrap(), b"new");
    }

    /// A directory on the way that isn't the one the walk found (another real directory in its place) is refused.
    #[test]
    fn apply_refuses_a_change_beneath_a_directory_the_walk_did_not_find_there() {
        let (_tmp, root, dest, opts) = setup();
        let mut plan = plan_with(vec![PendingOp::CreateDir(PathBuf::from("d/new"))], &root);
        let _ = plan.seen_dirs.insert(PathBuf::from("d"), id(&root.join("d")));
        std::fs::rename(root.join("d"), root.join("d.moved")).unwrap();
        std::fs::create_dir(root.join("d")).unwrap();
        assert!(plan.apply_pending(&dest, &opts).is_err());
        assert!(!root.join("d/new").exists());
    }

    /// Apply's own changes to a directory don't count as someone else's: several removals and creations in one
    /// directory go through.
    #[test]
    fn apply_makes_several_changes_in_one_directory() {
        let (_tmp, root, dest, opts) = setup();
        std::fs::write(root.join("f2"), b"y").unwrap();
        // (a hard link: removing one name changes the inode's ctime, not what it is)
        std::fs::hard_link(root.join("f"), root.join("f3")).unwrap();
        let ops = vec![
            PendingOp::RemoveFile(root.join("f"), Some(id(&root.join("f")))),
            PendingOp::CreateDir(PathBuf::from("n")),
            PendingOp::RemoveFile(root.join("f2"), Some(id(&root.join("f2")))),
            PendingOp::RemoveFile(root.join("f3"), Some(id(&root.join("f3")))),
            PendingOp::CreateDir(PathBuf::from("n/m")),
        ];
        plan_with(ops, &root).apply_pending(&dest, &opts).unwrap();
        assert!(!root.join("f").exists() && !root.join("f2").exists() && !root.join("f3").exists());
        assert!(root.join("n/m").is_dir());
    }

    /// A link or a named pipe that can't be made ends the restore, whatever the reason; also where it would replace one, and then the
    /// reason is still the system's. A device that this process may not make is left out.
    #[test]
    #[cfg(unix)]
    fn an_entry_that_cant_be_made_ends_the_restore() -> Result<(), Box<dyn std::error::Error>> {
        use crate::backend::node::Metadata;
        let temp = tempfile::tempdir()?;
        let dest = LocalDestination::new(temp.path().join("to").to_str().unwrap(), true, false)?;
        let opts = RestoreOptions::default().no_ownership(true);
        let make = |name: &str, node_type| {
            set_metadata(&dest, opts, &PathBuf::from(name), &Node::new_node(std::ffi::OsStr::new(name), node_type, Metadata::default()))
        };
        let link = |to: &str| NodeType::from_link(std::path::Path::new(to));
        let long = "t".repeat(5000);

        make("l", link("target"))?;
        for name in ["l", "new"] {
            let err = make(name, link(&long)).expect_err("a target that is too long").to_string();
            assert!(err.contains("Restore failed to create special file") && err.contains(name) && err.contains("code: 36"), "{err}");
        }
        assert_eq!(std::fs::read_link(temp.path().join("to/l"))?, std::path::Path::new("target"));
        assert!(make(&"p".repeat(300), NodeType::Fifo).is_err());
        make("p", NodeType::Fifo)?;
        if !nix::unistd::geteuid().is_root() {
            make("null", NodeType::Chardev { device: 259 })?;
            assert!(!temp.path().join("to/null").exists());
            assert_eq!(dest.left_out(), [PathBuf::from("null")]);
        }
        Ok(())
    }

    /// What the disk refuses ends the restore, whatever it is for; what this user, or this filesystem, may not have doesn't.
    #[test]
    #[cfg(unix)]
    fn a_disk_that_refuses_ends_the_restore() {
        use nix::errno::Errno;
        let path = std::path::Path::new("f");
        let io = |errno: Errno| std::io::Error::from_raw_os_error(errno as i32);
        let all = |errno: Errno| {
            [
                LocalDestinationErrorKind::OpeningFileFailed(io(errno)),
                LocalDestinationErrorKind::SettingTimeMetadataFailed(io(errno)),
                LocalDestinationErrorKind::SettingFilePermissionsFailed(io(errno)),
                LocalDestinationErrorKind::FromErrnoError(errno),
            ]
        };
        for errno in [Errno::ENOSPC, Errno::EDQUOT, Errno::EIO, Errno::EROFS] {
            for err in all(errno) {
                let shown = format!("{err:?}");
                assert!(check_restore_metadata(false, path, "set permissions", Err(err)).is_err(), "{shown}");
            }
        }
        for errno in [Errno::EPERM, Errno::EACCES, Errno::ENOTSUP, Errno::EINVAL, Errno::E2BIG] {
            for err in all(errno) {
                let shown = format!("{err:?}");
                assert!(check_restore_metadata(false, path, "set permissions", Err(err)).is_ok(), "{shown}");
            }
        }
    }

    /// What couldn't be set is counted, one entry at most once in each number; an entry that can't be opened for it counts in all three.
    #[test]
    #[cfg(target_os = "linux")]
    fn what_cant_be_set_is_counted() -> Result<(), Box<dyn std::error::Error>> {
        use crate::backend::{local_destination::NotSet, node::{ExtendedAttribute, Metadata}};
        if nix::unistd::geteuid().is_root() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let to = temp.path().join("to");
        let dest = LocalDestination::new(to.to_str().unwrap(), true, false)?;
        let counted = |modes, times, attributes| NotSet { modes, times, attributes, any_mode_changed: true };
        let set = |name: &str, attributes: &[&str]| {
            let extended_attributes = attributes.iter().map(|name| ExtendedAttribute { name: (*name).into(), value: Some(b"v".to_vec()) }).collect();
            let meta = Metadata { mode: Some(0o600), mtime: Some(jiff::Timestamp::UNIX_EPOCH), extended_attributes, ..Metadata::default() };
            set_metadata(&dest.clone(), RestoreOptions::default().no_ownership(true), &PathBuf::from(name), &Node::new_node(std::ffi::OsStr::new(name), NodeType::File, meta))
        };
        assert_eq!(dest.not_set(), NotSet::default());
        std::fs::write(to.join("f"), "")?;
        std::fs::set_permissions(to.join("f"), std::os::unix::fs::PermissionsExt::from_mode(0o644))?;
        set("f", &["user.a"])?;
        assert_eq!(dest.not_set(), counted(0, 0, 0));
        set("f", &["trusted.a", "trusted.b", "user.a"])?;
        assert_eq!(dest.not_set(), counted(0, 0, 1));
        // (an access control list: with the mode set, though without it)
        set("f", &["system.posix_acl_access"])?;
        assert_eq!(dest.not_set(), counted(1, 0, 1));
        set("missing", &[])?;
        assert_eq!(dest.not_set(), counted(2, 1, 2));
        Ok(())
    }
}
