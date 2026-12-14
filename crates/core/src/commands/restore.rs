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
        local_destination::{LocalDestination, LocalDestinationResult},
        node::{Node, NodeType},
    },
    blob::{BlobLocation, BlobLocations},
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
    restore_contents(
        repo,
        dest,
        &file_infos.names,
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

    let next_entry = |walker: &mut walkdir::IntoIter| -> RusticResult<Option<DirEntry>> {
        for entry in walker {
            match entry {
                Ok(entry) => return Ok(Some(entry)),
                Err(err) if opts.strict => {
                    return Err(RusticError::with_source(
                        ErrorKind::InputOutput,
                        "Strict restore failed to inspect destination.",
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
                    pending.borrow_mut().push(PendingOp::RemoveDir(entry.path().to_path_buf(), entry_id(entry)));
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
                    check_restore_metadata(
                        opts.strict,
                        entry.path(),
                        "remove directory",
                        dest.remove_dir(entry.path()),
                    )?;
                }
                (true, false, false) => {
                    check_restore_metadata(
                        opts.strict,
                        entry.path(),
                        "remove file",
                        dest.remove_file(entry.path()),
                    )?;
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
                        std::collections::btree_map::Entry::Occupied(_) => return Ok(()), // this is a hardlink to an existing candidate, will be processed later while setting metadata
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
                            || node.is_special();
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
    restore_infos.stats = stats;
    restore_infos.pending = pending.into_inner();
    p.finish();

    Ok(restore_infos)
}

/// The device and inode of a destination entry, as walked (not followed); None where they can't be read.
fn entry_id(entry: &DirEntry) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        entry.metadata().ok().map(|m| (m.dev(), m.ino()))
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
    /// Remove an additional directory (with `delete`): its path, and its device and inode when walked
    RemoveDir(PathBuf, Option<(u64, u64)>),
    /// Remove an additional file (with `delete`): its path, and its device and inode when walked
    RemoveFile(PathBuf, Option<(u64, u64)>),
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
        if let Some(v) = self.verified.get_mut(idx) {
            *v = None;
        }
    }

    /// Make the changes to the destination that a real plan would have made while walking, recorded by this dry
    /// plan: remove additional entries (with `delete`) and create missing directories, in walk order. With this, a
    /// caller can plan dry (no change to the destination), check the plan (its size, say), and only then change
    /// anything, then [`Repository::restore`] this same plan. A real (not dry) plan has nothing pending.
    ///
    /// # Errors
    ///
    /// * If a directory can't be created, or (with `strict`) an entry can't be removed.
    /// * If a directory must go where the destination holds another type of entry and `delete` is off.
    /// * On unix: if an entry to change, or one of its ancestors, is no longer what the plan walked. On other systems
    ///   entries are removed by path, without this check.
    pub fn apply_pending(&self, dest: &LocalDestination, opts: &RestoreOptions) -> RusticResult<()> {
        #[cfg(unix)]
        {
            self.apply_pending_unix(dest, opts)
        }
        #[cfg(not(unix))]
        {
            self.apply_pending_by_path(dest, opts)
        }
    }

    /// `apply_pending` by path (systems without the handle-relative calls). This does NOT re-validate: an entry is
    /// removed by its path, whatever is there now, and a path may lead through a link. A caller that applies
    /// `delete` on such a system while others can change the destination needs its own handle-based path.
    #[cfg(not(unix))]
    fn apply_pending_by_path(&self, dest: &LocalDestination, opts: &RestoreOptions) -> RusticResult<()> {
        for op in &self.pending {
            match op {
                PendingOp::RemoveDir(p, _) => {
                    check_restore_metadata(opts.strict, p, "remove directory", dest.remove_dir(p))?;
                }
                PendingOp::RemoveFile(p, _) => {
                    check_restore_metadata(opts.strict, p, "remove file", dest.remove_file(p))?;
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

    /// `apply_pending` relative to one handle on the destination: each change walks to its parent directory through
    /// handles opened without following a symlink, and a removal first checks that the entry is still the one the
    /// plan walked (same device and inode); a removal whose device and inode the walk couldn't read is refused. The
    /// changes are made after the whole dry walk, so the destination may have changed in between; anything that
    /// isn't as planned is refused.
    #[cfg(unix)]
    fn apply_pending_unix(&self, dest: &LocalDestination, opts: &RestoreOptions) -> RusticResult<()> {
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
        for op in &self.pending {
            match op {
                PendingOp::RemoveDir(p, id) | PendingOp::RemoveFile(p, id) => {
                    let is_dir = matches!(op, PendingOp::RemoveDir(..));
                    let rel = p.strip_prefix(&root).map_err(|_| changed(p))?;
                    let Ok((dir, name)) = nofollow::parent(&rootfd, rel, false) else { return Err(changed(p)) };
                    let Some(st) = nofollow::stat(&dir, &name) else { continue }; // (already gone)
                    let now = (st.st_dev as u64, st.st_ino as u64);
                    // A removal whose identity the walk couldn't read is refused too (fail closed).
                    if *id != Some(now) || is_dir != nofollow::is_dir(&st) {
                        return Err(changed(p));
                    }
                    let res = if is_dir { nofollow::remove_tree(&dir, &name) } else { nofollow::unlink(&dir, &name) };
                    let what = if is_dir { "remove directory" } else { "remove file" };
                    check_restore_metadata(opts.strict, p, what, res.map_err(|e| crate::backend::local_destination::LocalDestinationErrorKind::FileRemovalFailed(e)))?;
                }
                PendingOp::CreateDir(p) => {
                    let (dir, name) = nofollow::parent(&rootfd, p, true).map_err(|_| changed(p))?;
                    nofollow::mkdir(&dir, &name).map_err(|e| io(p, "Failed to create the directory `{path}`. Please check the path and try again.", e))?;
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
    use rustix::fs::{AtFlags, FileType, Mode, OFlags, Stat};
    use std::ffi::{CStr, CString, OsStr};
    use std::io;
    use std::os::fd::OwnedFd;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path};

    fn dir_flags() -> OFlags {
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC
    }

    /// Open the directory `path` as given (the destination root, chosen by the caller).
    pub(super) fn open_root(path: &Path) -> io::Result<OwnedFd> {
        Ok(rustix::fs::open(path, dir_flags(), Mode::empty())?)
    }

    /// Open the directory `name` in `dir` without following a symlink; with `create`, make it first if missing.
    fn open_sub(dir: &OwnedFd, name: &OsStr, create: bool) -> io::Result<OwnedFd> {
        let flags = dir_flags() | OFlags::NOFOLLOW;
        match rustix::fs::openat(dir, name, flags, Mode::empty()) {
            Err(rustix::io::Errno::NOENT) if create => {
                match rustix::fs::mkdirat(dir, name, Mode::from_raw_mode(0o777)) {
                    Ok(()) | Err(rustix::io::Errno::EXIST) => {}
                    Err(e) => return Err(e.into()),
                }
                Ok(rustix::fs::openat(dir, name, flags, Mode::empty())?)
            }
            r => Ok(r?),
        }
    }

    /// The parent directory of `rel` (a relative path of normal components) below `root`, walked one component at a
    /// time without following a symlink (with `create`, missing ones are made), and the last component's name.
    pub(super) fn parent(root: &OwnedFd, rel: &Path, create: bool) -> io::Result<(OwnedFd, CString)> {
        let names: Vec<&OsStr> = rel
            .components()
            .map(|c| match c {
                Component::Normal(n) => Ok(n),
                _ => Err(io::Error::from(io::ErrorKind::InvalidInput)),
            })
            .collect::<io::Result<_>>()?;
        let (last, dirs) = names.split_last().ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        let mut dir = root.try_clone()?;
        for d in dirs {
            dir = open_sub(&dir, d, create)?;
        }
        Ok((dir, CString::new(last.as_bytes()).map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?))
    }

    /// The entry `name` in `dir` itself (not followed), or None if it is missing.
    pub(super) fn stat(dir: &OwnedFd, name: &CStr) -> Option<Stat> {
        rustix::fs::statat(dir, name, AtFlags::SYMLINK_NOFOLLOW).ok()
    }

    pub(super) fn is_dir(st: &Stat) -> bool {
        FileType::from_raw_mode(st.st_mode) == FileType::Directory
    }

    pub(super) fn unlink(dir: &OwnedFd, name: &CStr) -> io::Result<()> {
        Ok(rustix::fs::unlinkat(dir, name, AtFlags::empty())?)
    }

    /// Make the directory `name` in `dir`; one already there (a real directory, not followed) is fine.
    pub(super) fn mkdir(dir: &OwnedFd, name: &CStr) -> io::Result<()> {
        match rustix::fs::mkdirat(dir, name, Mode::from_raw_mode(0o777)) {
            Ok(()) => Ok(()),
            Err(rustix::io::Errno::EXIST) if stat(dir, name).is_some_and(|st| is_dir(&st)) => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    /// Remove the directory `name` in `dir` and everything in it, never following a symlink (one inside is removed
    /// as the link it is).
    pub(super) fn remove_tree(dir: &OwnedFd, name: &CStr) -> io::Result<()> {
        let sub = open_sub(dir, OsStr::from_bytes(name.to_bytes()), false)?;
        let mut children = vec![];
        for e in rustix::fs::Dir::read_from(&sub)? {
            let e = e?;
            let n = e.file_name();
            if n.to_bytes() != b"." && n.to_bytes() != b".." {
                children.push(n.to_owned());
            }
        }
        for child in children {
            match stat(&sub, &child) {
                Some(st) if is_dir(&st) => remove_tree(&sub, &child)?,
                Some(_) => unlink(&sub, &child)?,
                None => {}
            }
        }
        Ok(rustix::fs::unlinkat(dir, name, AtFlags::REMOVEDIR)?)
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
                let touch = match (linked, read.get(&path)) {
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
                    set_metadata(dest, opts, &path, &node)?;
                }
                on_file(&path, &node, touch);
            }
            _ => set_metadata(dest, opts, &path, &node)?,
        }
    }

    // empty dir stack and set metadata
    for (path, node) in dir_stack.into_iter().rev() {
        set_metadata(dest, opts, &path, &node)?;
    }

    Ok(())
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
    check("create special file", dest.create_special(path, node))?;
    match (opts.no_ownership, opts.numeric_id) {
        (true, _) => {}
        (false, true) => check("set UID/GID", dest.set_uid_gid(path, &node.meta))?,
        (false, false) => check("set user/group", dest.set_user_group(path, &node.meta))?,
    }
    check("set permissions", dest.set_permission(path, node))?;
    check(
        "set extended attributes",
        dest.set_extended_attributes(path, &node.meta.extended_attributes),
    )?;
    check("set file times", dest.set_times(path, &node.meta))?;
    Ok(())
}

fn check_restore_metadata(
    strict: bool,
    path: &std::path::Path,
    action: &str,
    result: LocalDestinationResult<()>,
) -> RusticResult<()> {
    if let Err(err) = result {
        if strict {
            return Err(RusticError::with_source(
                ErrorKind::InputOutput,
                "Strict restore failed to {action} for `{path}`.",
                err,
            )
            .attach_context("action", action)
            .attach_context("path", path.display().to_string()));
        }
        warn!("restore {}: {action} failed: {err}", path.display());
    }
    Ok(())
}

struct PackInfo {
    pack_id: PackId,
    from_file: Option<(usize, u64, u32)>,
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
    file_lengths: Vec<u64>,
    restore_info: RestoreInfo,
    restore_size: u64,
    sparse: SparseRestore,
) -> RusticResult<()> {
    let be = repo.dbe();

    // first create needed empty files, as they are not created later.
    for (i, size) in file_lengths.iter().enumerate() {
        if *size == 0 {
            let path = &filenames[i];
            dest.set_length(path, *size).map_err(|err| {
                RusticError::with_source(
                    ErrorKind::InputOutput,
                    "Failed to set the length of the file `{path}`. Please check the path and try again.",
                    err,
                )
                .attach_context("path", path.display().to_string())
            })?;
        }
    }

    let sizes = &Mutex::new(file_lengths);

    let p = repo.progress_bytes("restoring file contents...");
    p.set_length(restore_size);

    let packs: Vec<_> = restore_info
        .into_iter()
        // (a blob every location of which already holds it needs no read at all: the planner verified those bytes.
        //  Without this filter its entry still became a read of the existing file, with nowhere to write it, so a
        //  verified file was read twice, once to verify and once here (sagebrush-agent#886))
        .filter(|(_, fls)| fls.iter().any(|fl| !fl.matches))
        .map(|((pack_id, bl), fls)| {
            let from_file = fls
                .iter()
                .find(|fl| fl.matches)
                .map(|fl| (fl.file_idx, fl.file_start, bl.data_length()));

            let name_dests = fls
                .iter()
                .filter(|fl| !fl.matches)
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
                    let read_data = match &from_file {
                        Some((file_idx, offset_file, length_file)) => {
                            // read from existing file
                            dest.read_at(&filenames[*file_idx], *offset_file, (*length_file).into())
                                .map_err(|err| {
                                    RusticError::with_source(
                                        ErrorKind::InputOutput,
                                        "Failed to read existing restore contents.",
                                        err,
                                    )
                                })?
                        }
                        None => {
                            // read needed part of the pack
                            be.read_partial(FileType::Pack, &pack_id, false, offset, length)?
                        }
                    };

                    // Parallelize packs, not one queued task per repeated chunk reference.
                    for (bl, name_dests) in blobs {
                        let size = bl.data_length().into();
                        let data = if from_file.is_some() {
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
                            // Allocate file if it is not yet allocated
                            let mut sizes_guard = sizes.lock().unwrap();
                            let filesize = sizes_guard[file_idx];
                            if filesize > 0 {
                                dest.set_length(path, filesize).map_err(|err| {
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
                                SparseRestore::No => dest.write_at(path, start, &data),
                                SparseRestore::ByContent | SparseRestore::ByContentRequired => dest
                                    .write_sparse_at(
                                        path,
                                        start,
                                        &data,
                                        sparse == SparseRestore::ByContentRequired,
                                        zero_ranges.as_ref().expect("sparse ranges were computed"),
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

    p.finish();

    Ok(())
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
    /// The restore information
    r: RestoreInfo,
    /// candidates for hardlinks
    hardlink_candidates: BTreeMap<HardlinkKey, PathBuf>,
    /// The total restore size
    pub restore_size: u64,
    /// The total size of matched content, i.e. content with needs no restore.
    pub matched_size: u64,
    /// Statistics about the restore.
    pub stats: RestoreStats,
    /// A dry plan's record of the changes a real one makes to the destination while walking (see `apply_pending`)
    pending: Vec<PendingOp>,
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

impl RestorePlan {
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

    fn plan_with(pending: Vec<PendingOp>) -> RestorePlan {
        RestorePlan { pending, ..RestorePlan::default() }
    }

    #[test]
    fn apply_refuses_a_removal_whose_identity_was_not_read() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("dest");
        std::fs::create_dir_all(root.join("d")).unwrap();
        std::fs::write(root.join("f"), b"x").unwrap();
        let dest = LocalDestination::new(root.to_str().unwrap(), false, false).unwrap();
        let opts = RestoreOptions::default().delete(true);
        for op in [PendingOp::RemoveFile(root.join("f"), None), PendingOp::RemoveDir(root.join("d"), None)] {
            assert!(plan_with(vec![op]).apply_pending(&dest, &opts).is_err());
        }
        assert!(root.join("f").is_file());
        assert!(root.join("d").is_dir());
    }

    #[test]
    fn apply_removes_an_entry_whose_identity_matches() {
        use std::os::unix::fs::MetadataExt;
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("dest");
        std::fs::create_dir_all(root.join("d/e")).unwrap();
        std::fs::write(root.join("f"), b"x").unwrap();
        let id = |p: &std::path::Path| {
            let m = std::fs::symlink_metadata(p).unwrap();
            Some((m.dev(), m.ino()))
        };
        let dest = LocalDestination::new(root.to_str().unwrap(), false, false).unwrap();
        let opts = RestoreOptions::default().delete(true);
        let ops = vec![
            PendingOp::RemoveFile(root.join("f"), id(&root.join("f"))),
            PendingOp::RemoveDir(root.join("d"), id(&root.join("d"))),
        ];
        plan_with(ops).apply_pending(&dest, &opts).unwrap();
        assert!(!root.join("f").exists());
        assert!(!root.join("d").exists());
    }
}
