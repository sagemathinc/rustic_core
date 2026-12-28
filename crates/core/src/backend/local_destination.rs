#[cfg(not(windows))]
use std::os::unix::fs::{PermissionsExt, symlink};

use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    num::TryFromIntError,
    path::{Path, PathBuf},
};

use bytes::Bytes;
use filetime::{FileTime, set_symlink_file_times};
#[cfg(not(windows))]
use log::warn;
#[cfg(not(windows))]
use nix::errno::Errno;
#[cfg(not(windows))]
use nix::sys::stat::{Mode, SFlag, mknod};
#[cfg(not(windows))]
use nix::{
    fcntl::{AT_FDCWD, AtFlags},
    unistd::{Gid, Uid, fchownat},
};

#[cfg(not(windows))]
use crate::backend::ignore::mapper::nix_mapper::map_mode_from_go;
#[cfg(not(windows))]
use crate::backend::node::NodeType;
use crate::{
    backend::node::{ExtendedAttribute, Metadata, Node},
    blob::DataId,
    commands::restore::FileStat,
    error::{ErrorKind, RusticError, RusticResult},
};

#[cfg(not(windows))]
mod helpers {
    // Helper function to cache mapping user name -> uid
    #![allow(clippy::needless_pass_by_value)]

    use cached::macros::cached;
    use log::warn;
    use nix::unistd::{Gid, Group, Uid, User};

    #[cached]
    pub(super) fn uid_from_name(name: String) -> Option<Uid> {
        User::from_name(&name)
            .inspect_err(|err| warn!("Cannot determine UID from name {name}: {err}. Using UID 0."))
            .unwrap_or_default()
            .map(|u| u.uid)
    }

    // Helper function to cache mapping group name -> gid
    #[cached]
    pub(super) fn gid_from_name(name: String) -> Option<Gid> {
        Group::from_name(&name)
            .inspect_err(|err| warn!("Cannot determine GID from name {name}: {err}. Using UID 0."))
            .unwrap_or_default()
            .map(|g| g.gid)
    }
}

/// [`LocalDestinationErrorKind`] describes the errors that can be returned by an action on the filesystem in Backends
#[derive(thiserror::Error, Debug, displaydoc::Display)]
pub enum LocalDestinationErrorKind {
    /// directory creation failed: `{0:?}`
    DirectoryCreationFailed(std::io::Error),
    /// item path `{0:?}` contains invalid components or escapes destination
    ItemPathEscapesDestination(PathBuf),
    /// file `{0:?}` should have a parent
    FileDoesNotHaveParent(PathBuf),
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "openbsd",
        all(target_os = "android", target_pointer_width = "32")
    ))]
    /// `DeviceID` could not be converted to other type `{target}` of device `{device}`: `{source}`
    DeviceIdConversionFailed {
        target: String,
        device: u64,
        source: TryFromIntError,
    },
    /// Length conversion failed for `{target}` of length `{length}`: `{source}`
    LengthConversionFailed {
        target: String,
        length: u64,
        source: TryFromIntError,
    },
    /// `{0}`
    #[error(transparent)]
    #[cfg(not(windows))]
    FromErrnoError(Errno),
    /// listing xattrs on `{path:?}`: `{source:?}`
    #[cfg(not(any(windows, target_os = "openbsd")))]
    ListingXattrsFailed {
        path: PathBuf,
        source: std::io::Error,
    },
    /// setting xattr `{name}` on `{filename:?}` with `{source:?}`
    #[cfg(not(any(windows, target_os = "openbsd")))]
    SettingXattrFailed {
        name: String,
        filename: PathBuf,
        source: std::io::Error,
    },
    /// the extended attribute `{name}` of `{filename:?}` ({size} bytes) is too large for the filesystem there, which has room otherwise
    #[cfg(not(any(windows, target_os = "openbsd")))]
    XattrTooLarge {
        name: String,
        filename: PathBuf,
        size: usize,
    },
    /// getting xattr `{name}` on `{filename:?}` with `{source:?}`
    #[cfg(not(any(windows, target_os = "openbsd")))]
    GettingXattrFailed {
        name: String,
        filename: PathBuf,
        source: std::io::Error,
    },
    /// removing directories failed: `{0:?}`
    DirectoryRemovalFailed(std::io::Error),
    /// removing file failed: `{0:?}`
    FileRemovalFailed(std::io::Error),
    /// setting time metadata failed: `{0:?}`
    SettingTimeMetadataFailed(std::io::Error),
    /// opening file failed: `{0:?}`
    OpeningFileFailed(std::io::Error),
    /// setting file length failed: `{0:?}`
    SettingFileLengthFailed(std::io::Error),
    /// can't jump to position in file: `{0:?}`
    CouldNotSeekToPositionInFile(std::io::Error),
    /// couldn't write to buffer: `{0:?}`
    CouldNotWriteToBuffer(std::io::Error),
    /// reading exact length of file contents failed: `{0:?}`
    ReadingExactLengthOfFileFailed(std::io::Error),
    /// setting file permissions failed: `{0:?}`
    #[cfg(not(windows))]
    SettingFilePermissionsFailed(std::io::Error),
    /// failed to symlink target `{linktarget:?}` from `{filename:?}` with `{source:?}`
    #[cfg(not(windows))]
    SymlinkingFailed {
        linktarget: PathBuf,
        filename: PathBuf,
        source: std::io::Error,
    },
    /// `{0:?}` got another name while it was restored: nothing more is written into it, since that name would get it too
    AnotherName(PathBuf),
    /// `{0:?}` was changed since the restore compared it, or while it made it anew
    ChangedMeanwhile(PathBuf),
    /// failed to create hardlink from `{source_path:?}` to `{filename:?}` with `{source:?}`
    HardLinkingFailed {
        source_path: PathBuf,
        filename: PathBuf,
        source: std::io::Error,
    },
}

impl LocalDestinationErrorKind {
    /// What the operating system said, if it was it that refused.
    fn system_error(&self) -> Option<(std::io::ErrorKind, Option<i32>)> {
        let err = match self {
            Self::DirectoryCreationFailed(err)
            | Self::DirectoryRemovalFailed(err)
            | Self::FileRemovalFailed(err)
            | Self::SettingTimeMetadataFailed(err)
            | Self::OpeningFileFailed(err)
            | Self::SettingFileLengthFailed(err)
            | Self::CouldNotSeekToPositionInFile(err)
            | Self::CouldNotWriteToBuffer(err)
            | Self::ReadingExactLengthOfFileFailed(err)
            | Self::HardLinkingFailed { source: err, .. } => err,
            #[cfg(not(windows))]
            Self::SettingFilePermissionsFailed(err) | Self::SymlinkingFailed { source: err, .. } => err,
            #[cfg(not(any(windows, target_os = "openbsd")))]
            Self::ListingXattrsFailed { source: err, .. }
            | Self::SettingXattrFailed { source: err, .. }
            | Self::GettingXattrFailed { source: err, .. } => err,
            #[cfg(not(windows))]
            Self::FromErrnoError(errno) => {
                return Some((std::io::Error::from(*errno).kind(), Some(*errno as i32)));
            }
            _ => return None,
        };
        Some((err.kind(), err.raw_os_error()))
    }

    /// Whether the disk itself refused: no room, or none within a quota, an input/output error, or a filesystem that is
    /// read-only (by now). Whatever it was for, the restore isn't complete, and what comes after it won't be either.
    pub(crate) fn is_the_disks(&self) -> bool {
        use std::io::ErrorKind::{QuotaExceeded, ReadOnlyFilesystem, StorageFull};
        self.system_error().is_some_and(|(kind, code)| {
            #[cfg(not(windows))]
            let failing = code == Some(Errno::EIO as i32);
            #[cfg(windows)]
            // (ERROR_CRC, ERROR_IO_DEVICE)
            let failing = matches!(code, Some(23 | 1117));
            failing || matches!(kind, StorageFull | QuotaExceeded | ReadOnlyFilesystem)
        })
    }

    /// The extended attribute that is too large for its filesystem, if that is what this is about.
    pub(crate) fn too_large_attribute(&self) -> Option<&str> {
        match self {
            #[cfg(not(any(windows, target_os = "openbsd")))]
            Self::XattrTooLarge { name, .. } => Some(name),
            _ => None,
        }
    }

    /// How bad it is, when only one failure is told: the disk's, then an attribute that has no place, then any other.
    #[cfg(not(any(windows, target_os = "openbsd")))]
    fn weight(&self) -> u8 {
        if self.is_the_disks() { 2 } else { u8::from(self.too_large_attribute().is_some()) }
    }

    /// Whether the system says that this process may not do that: of a device, which mostly only the superuser may make, and that one not
    /// everywhere either (in a container, say).
    #[cfg(not(windows))]
    pub(crate) fn is_not_permitted(&self) -> bool {
        self.system_error().is_some_and(|(_, code)| code == Some(Errno::EPERM as i32))
    }
}

pub(crate) type LocalDestinationResult<T> = Result<T, LocalDestinationErrorKind>;

/// Whether `there`, the entry at `path`, is `node`'s symlink, device, named pipe or socket already, and has no other name.
#[cfg(not(windows))]
pub(crate) fn same_special(path: &Path, there: &fs::Metadata, node: &Node) -> bool {
    use std::os::unix::fs::MetadataExt;
    there.nlink() == 1
        && same_kind(there.file_type(), node)
        && match &node.node_type {
            NodeType::Symlink { .. } => fs::read_link(path).is_ok_and(|to| to == node.node_type.to_link()),
            NodeType::Dev { device } | NodeType::Chardev { device } => there.rdev() == *device,
            _ => true,
        }
}
/// (Windows: they aren't restored.)
#[cfg(windows)]
pub(crate) fn same_special(_path: &Path, _there: &fs::Metadata, _node: &Node) -> bool {
    false
}

/// Whether `node` is a symlink, a device, a named pipe or a socket, and `there` is one of the same kind.
#[cfg(not(windows))]
fn same_kind(there: fs::FileType, node: &Node) -> bool {
    use std::os::unix::fs::FileTypeExt;
    match node.node_type {
        NodeType::Symlink { .. } => there.is_symlink(),
        NodeType::Dev { .. } => there.is_block_device(),
        NodeType::Chardev { .. } => there.is_char_device(),
        NodeType::Fifo => there.is_fifo(),
        NodeType::Socket => there.is_socket(),
        NodeType::File | NodeType::Dir => false,
    }
}

/// What it means that `value` couldn't be set as the attribute `name` of `filename`. A filesystem that keeps an entry's attributes in one
/// block says "no space" of a larger one too, though there is plenty: then a file of that size has room beside the entry (in it, for a
/// directory: another filesystem may be mounted there).
#[cfg(not(any(windows, target_os = "openbsd")))]
fn xattr_not_set(filename: &Path, name: &str, value: &[u8], source: std::io::Error) -> LocalDestinationErrorKind {
    let is_dir = fs::symlink_metadata(filename).is_ok_and(|meta| meta.is_dir());
    let dir = if is_dir { Some(filename) } else { filename.parent() };
    if source.kind() == std::io::ErrorKind::StorageFull && dir.is_some_and(|dir| has_room(dir, value.len())) {
        return LocalDestinationErrorKind::XattrTooLarge { name: name.to_string(), filename: filename.to_path_buf(), size: value.len() };
    }
    LocalDestinationErrorKind::SettingXattrFailed { name: name.to_string(), filename: filename.to_path_buf(), source }
}

/// Whether the filesystem has room for a small file in `dir`, of `size` bytes at least.
#[cfg(not(any(windows, target_os = "openbsd")))]
#[must_use]
pub fn has_room(dir: &Path, size: usize) -> bool {
    // (a file without a name, so that there is none to see or to leave behind)
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{Mode, OFlags, open};
        if let Ok(file) = open(dir, OFlags::TMPFILE | OFlags::WRONLY | OFlags::CLOEXEC, Mode::from_raw_mode(0o600)) {
            return std::io::Write::write_all(&mut File::from(file), &vec![0; size.max(4096)]).is_ok();
        }
    }
    // (where there are none of these: by what the filesystem says is free. Much more than any attribute is large)
    #[allow(clippy::unnecessary_cast)]
    nix::sys::statvfs::statvfs(dir).is_ok_and(|st| (st.blocks_available() as u64).saturating_mul(st.fragment_size() as u64) >= 1 << 20)
}

/// How many entries of a restore lack something of what the snapshot says about them, and weren't left out for it: it couldn't be set
/// here, and the restore went on ([`LocalDestination::not_set`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct NotSet {
    /// Entries whose permissions aren't the snapshot's: the mode, or an access control list, by which others may be allowed more.
    pub modes: u64,
    /// Entries whose times aren't.
    pub times: u64,
    /// Entries whose other extended attributes aren't.
    pub attributes: u64,
    /// Whether a mode was changed at all, on any entry. With `modes`, and without this, the filesystem may not keep any.
    pub any_mode_changed: bool,
}

/// What came of setting an entry's extended attributes.
#[derive(Debug, Default)]
pub(crate) struct AttributesSet {
    /// An access control list isn't the snapshot's.
    pub(crate) acl: bool,
    /// Another attribute isn't.
    pub(crate) other: bool,
    /// The worst failure.
    pub(crate) failed: Option<LocalDestinationErrorKind>,
}

#[cfg(not(any(windows, target_os = "openbsd")))]
impl AttributesSet {
    fn failed(&mut self, name: &str, err: LocalDestinationErrorKind) {
        // (stored as attributes, but permissions: with one, the group's part of the mode is only the most that it allows)
        if matches!(name, "system.posix_acl_access" | "system.posix_acl_default") {
            self.acl = true;
        } else {
            self.other = true;
        }
        if self.failed.as_ref().is_none_or(|worst| err.weight() > worst.weight()) {
            self.failed = Some(err);
        }
    }
}

#[derive(Clone, Debug)]
/// Local destination, used when restoring.
pub struct LocalDestination {
    /// The base path of the destination.
    path: PathBuf,
    /// Whether we expect a single file as destination.
    is_file: bool,
    /// What restores into it couldn't set, counted by the clones together.
    not_set: std::sync::Arc<std::sync::Mutex<NotSet>>,
    /// The devices that such restores left out.
    left_out: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
}

impl LocalDestination {
    /// Create a new [`LocalDestination`]
    ///
    /// # Arguments
    ///
    /// * `path` - The base path of the destination
    /// * `create` - If `create` is true, create the base path if it doesn't exist.
    /// * `expect_file` - Whether we expect a single file as destination.
    ///
    /// # Errors
    ///
    /// * If the directory could not be created.
    // TODO: We should use `impl Into<Path/PathBuf>` here. we even use it in the body!
    pub fn new(path: &str, create: bool, expect_file: bool) -> RusticResult<Self> {
        let is_dir = path.ends_with('/');
        let path: PathBuf = path.into();
        let is_file = path.is_file() || (!path.is_dir() && !is_dir && expect_file);

        // FIXME: Refactor logic to avoid duplication
        if create {
            if is_file {
                if let Some(path) = path.parent() {
                    fs::create_dir_all(path).map_err(|err| {
                        RusticError::with_source(
                            ErrorKind::InputOutput,
                            "The directory `{path}` could not be created.",
                            err,
                        )
                        .attach_context("path", path.display().to_string())
                    })?;
                }
            } else {
                fs::create_dir_all(&path).map_err(|err| {
                    RusticError::with_source(
                        ErrorKind::InputOutput,
                        "The directory `{path}` could not be created.",
                        err,
                    )
                    .attach_context("path", path.display().to_string())
                })?;
            }
        }

        Ok(Self {
            path,
            is_file,
            not_set: std::sync::Arc::default(),
            left_out: std::sync::Arc::default(),
        })
    }

    /// What the restores into this destination, and into its clones, couldn't set so far, though they went on. All 0: every entry has
    /// the permissions, times and extended attributes that the snapshot gives it. Owners aren't counted: an ordinary user can't give
    /// files away. Nor are devices that this process may not make: they aren't there ([`Self::left_out`]).
    #[must_use]
    pub fn not_set(&self) -> NotSet {
        *self.not_set.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The devices (relative to the base path) that restores into it, and into its clones, left out, since this process may not
    /// make one.
    #[must_use]
    pub fn left_out(&self) -> Vec<PathBuf> {
        self.left_out.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
    }

    #[cfg(not(windows))]
    pub(crate) fn leave_out(&self, device: &Path) {
        self.left_out.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(device.to_path_buf());
    }

    #[cfg(not(windows))]
    pub(crate) fn mode_changed(&self) {
        self.not_set.lock().unwrap_or_else(std::sync::PoisonError::into_inner).any_mode_changed = true;
    }

    /// Count an entry by what of it couldn't be set.
    pub(crate) fn count_not_set(&self, mode: bool, times: bool, attributes: bool) {
        let mut all = self.not_set.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        all.modes += u64::from(mode);
        all.times += u64::from(times);
        all.attributes += u64::from(attributes);
    }

    /// Path to the given item (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The item to get the path for
    ///
    /// # Returns
    ///
    /// The path to the item.
    ///
    /// # Notes
    ///
    /// * If the destination is a file, this will return the base path.
    /// * If the destination is a directory, this will return the base path joined with the item.
    pub(crate) fn path(&self, item: impl AsRef<Path>) -> LocalDestinationResult<PathBuf> {
        let item = item.as_ref();
        if self.is_file {
            return Ok(self.path.clone());
        }

        let mut res = self.path.clone();
        for comp in item.components() {
            match comp {
                std::path::Component::Prefix(_)
                | std::path::Component::RootDir
                | std::path::Component::ParentDir => {
                    return Err(LocalDestinationErrorKind::ItemPathEscapesDestination(
                        item.to_path_buf(),
                    ));
                }
                std::path::Component::CurDir => {}
                std::path::Component::Normal(c) => {
                    res.push(c);
                }
            }
        }
        Ok(res)
    }

    /// Remove the given directory (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `dirname` - The directory to remove
    ///
    /// # Errors
    ///
    /// * If the directory could not be removed.
    ///
    /// # Notes
    ///
    /// This will remove the directory recursively.
    #[allow(clippy::unused_self)]
    pub(crate) fn remove_dir(&self, dirname: impl AsRef<Path>) -> LocalDestinationResult<()> {
        fs::remove_dir_all(dirname).map_err(LocalDestinationErrorKind::DirectoryRemovalFailed)
    }

    /// Remove the given file (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `filename` - The file to remove
    ///
    /// # Errors
    ///
    /// * If the file could not be removed.
    ///
    /// # Notes
    ///
    /// This will remove the file.
    ///
    /// * If the file is a symlink, the symlink will be removed, not the file it points to.
    /// * If the file is a directory or device, this will fail.
    #[allow(clippy::unused_self)]
    pub(crate) fn remove_file(&self, filename: impl AsRef<Path>) -> LocalDestinationResult<()> {
        fs::remove_file(filename).map_err(LocalDestinationErrorKind::FileRemovalFailed)
    }

    /// Create the given directory (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The directory to create
    ///
    /// # Errors
    ///
    /// * If the directory could not be created.
    ///
    /// # Notes
    ///
    /// This will create the directory structure recursively.
    pub(crate) fn create_dir(&self, item: impl AsRef<Path>) -> LocalDestinationResult<()> {
        let dirname = self.path(item)?;
        fs::create_dir_all(dirname).map_err(LocalDestinationErrorKind::DirectoryCreationFailed)?;
        Ok(())
    }

    /// Set changed and modified times for `item` (relative to the base path) utilizing the file metadata
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the times for
    /// * `meta` - The metadata to get the times from
    ///
    /// # Errors
    ///
    /// * If the times could not be set
    pub(crate) fn set_times(
        &self,
        item: impl AsRef<Path>,
        meta: &Metadata,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;
        if let Some(mtime) = meta.mtime {
            let atime = meta.atime.unwrap_or(mtime);
            let (atime, mtime) = (FileTime::from_system_time(atime.into()), FileTime::from_system_time(mtime.into()));
            if let Err(err) = set_symlink_file_times(&filename, atime, mtime) {
                // (another user's file that has this time already lacks nothing)
                if err.kind() != std::io::ErrorKind::PermissionDenied || !fs::symlink_metadata(&filename).is_ok_and(|now| FileTime::from_last_modification_time(&now) == mtime) {
                    return Err(LocalDestinationErrorKind::SettingTimeMetadataFailed(err));
                }
            }
        }

        Ok(())
    }

    #[cfg(windows)]
    // TODO: Windows support
    /// Set user/group for `item` (relative to the base path) utilizing the file metadata
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the user/group for
    /// * `meta` - The metadata to get the user/group from
    ///
    /// # Errors
    ///
    /// * If the user/group could not be set.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn set_user_group(
        &self,
        _item: impl AsRef<Path>,
        _meta: &Metadata,
    ) -> LocalDestinationResult<()> {
        // https://learn.microsoft.com/en-us/windows/win32/fileio/file-security-and-access-rights
        // https://microsoft.github.io/windows-docs-rs/doc/windows/Win32/Security/struct.SECURITY_ATTRIBUTES.html
        // https://microsoft.github.io/windows-docs-rs/doc/windows/Win32/Storage/FileSystem/struct.CREATEFILE2_EXTENDED_PARAMETERS.html#structfield.lpSecurityAttributes
        Ok(())
    }

    #[cfg(not(windows))]
    /// Set user/group for `item` (relative to the base path) utilizing the file metadata
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the user/group for
    /// * `meta` - The metadata to get the user/group from
    ///
    /// # Errors
    ///
    /// * If the user/group could not be set.
    #[allow(clippy::similar_names)]
    pub(crate) fn set_user_group(
        &self,
        item: impl AsRef<Path>,
        meta: &Metadata,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;

        let user = meta.user.clone().and_then(helpers::uid_from_name);
        // use uid from user if valid, else from saved uid (if saved)
        let uid = user.or_else(|| meta.uid.map(Uid::from_raw));

        let group = meta.group.clone().and_then(helpers::gid_from_name);
        // use gid from group if valid, else from saved gid (if saved)
        let gid = group.or_else(|| meta.gid.map(Gid::from_raw));

        fchownat(AT_FDCWD, &filename, uid, gid, AtFlags::AT_SYMLINK_NOFOLLOW)
            .map_err(LocalDestinationErrorKind::FromErrnoError)?;
        Ok(())
    }

    #[cfg(windows)]
    // TODO: Windows support
    /// Set uid/gid for `item` (relative to the base path) utilizing the file metadata
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the uid/gid for
    /// * `meta` - The metadata to get the uid/gid from
    ///
    /// # Errors
    ///
    /// * If the uid/gid could not be set.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn set_uid_gid(
        &self,
        _item: impl AsRef<Path>,
        _meta: &Metadata,
    ) -> LocalDestinationResult<()> {
        Ok(())
    }

    #[cfg(not(windows))]
    /// Set uid/gid for `item` (relative to the base path) utilizing the file metadata
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the uid/gid for
    /// * `meta` - The metadata to get the uid/gid from
    ///
    /// # Errors
    ///
    /// * If the uid/gid could not be set.
    #[allow(clippy::similar_names)]
    pub(crate) fn set_uid_gid(
        &self,
        item: impl AsRef<Path>,
        meta: &Metadata,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;

        let uid = meta.uid.map(Uid::from_raw);
        let gid = meta.gid.map(Gid::from_raw);

        fchownat(AT_FDCWD, &filename, uid, gid, AtFlags::AT_SYMLINK_NOFOLLOW)
            .map_err(LocalDestinationErrorKind::FromErrnoError)?;
        Ok(())
    }

    #[cfg(windows)]
    // TODO: Windows support
    /// Set permissions for `item` (relative to the base path) from `node`
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the permissions for
    /// * `node` - The node to get the permissions from
    ///
    /// # Errors
    ///
    /// * If the permissions could not be set.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn set_permission(
        &self,
        _item: impl AsRef<Path>,
        _node: &Node,
    ) -> LocalDestinationResult<()> {
        Ok(())
    }

    #[cfg(windows)]
    #[allow(clippy::unused_self)]
    /// Whether `item`'s metadata already matches `node` (unknown on Windows: false, so it is always set).
    pub(crate) fn file_metadata_matches(
        &self,
        _item: impl AsRef<Path>,
        _node: &Node,
        _uid_gid: bool,
    ) -> bool {
        false
    }

    #[cfg(not(windows))]
    /// Whether the regular file `item` (relative to the base path) already has `node`'s permissions, mtime and
    /// extended attributes (the same names with the same values, none missing and none extra), and (with `uid_gid`)
    /// its numeric owner, so that setting its metadata would change nothing but its ctime.
    pub(crate) fn file_metadata_matches(
        &self,
        item: impl AsRef<Path>,
        node: &Node,
        uid_gid: bool,
    ) -> bool {
        use std::os::unix::fs::MetadataExt;
        if !node.is_file() {
            return false;
        }
        let Ok(filename) = self.path(item) else {
            return false;
        };
        if !Self::xattrs_match(&filename, &node.meta.extended_attributes) {
            return false;
        }
        let Ok(md) = fs::symlink_metadata(filename) else {
            return false;
        };
        let mode_ok = node
            .meta
            .mode
            .is_none_or(|m| md.permissions().mode() & 0o7777 == map_mode_from_go(m) & 0o7777);
        let mtime_ok = node.meta.mtime.is_none_or(|t| {
            md.modified()
                .ok()
                .and_then(|m| jiff::Timestamp::try_from(m).ok())
                == Some(t)
        });
        let owner_ok = !uid_gid
            || (node.meta.uid.is_none_or(|u| u == md.uid())
                && node.meta.gid.is_none_or(|g| g == md.gid()));
        md.is_file() && mode_ok && mtime_ok && owner_ok
    }

    #[cfg(not(any(windows, target_os = "openbsd")))]
    /// Whether `filename`'s extended attributes are exactly `want` (what [`Self::set_extended_attributes`] would leave:
    /// a missing value is an empty one). Unreadable ones never match.
    fn xattrs_match(filename: &Path, want: &[ExtendedAttribute]) -> bool {
        let Ok(names) = xattr::list(filename) else {
            return false;
        };
        let mut have = Vec::new();
        for name in names {
            let Ok(value) = xattr::get(filename, &name) else {
                return false;
            };
            have.push((
                name.to_string_lossy().into_owned(),
                value.unwrap_or_default(),
            ));
        }
        let mut want: Vec<_> = want
            .iter()
            .map(|ExtendedAttribute { name, value }| {
                (name.clone(), value.clone().unwrap_or_default())
            })
            .collect();
        have.sort();
        want.sort();
        have == want
    }

    #[cfg(target_os = "openbsd")]
    /// Extended attributes aren't restored here: only a node without any matches.
    fn xattrs_match(_filename: &Path, want: &[ExtendedAttribute]) -> bool {
        want.is_empty()
    }

    #[cfg(not(windows))]
    /// Set permissions for `item` (relative to the base path) from `node`
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the permissions for
    /// * `node` - The node to get the permissions from
    ///
    /// # Errors
    ///
    /// * If the permissions could not be set.
    #[allow(clippy::similar_names)]
    pub(crate) fn set_permission(
        &self,
        item: impl AsRef<Path>,
        node: &Node,
    ) -> LocalDestinationResult<()> {
        if node.is_symlink() {
            return Ok(());
        }

        let filename = self.path(item)?;

        if let Some(mode) = node.meta.mode {
            let mode = map_mode_from_go(mode);
            let refused = match fs::set_permissions(&filename, fs::Permissions::from_mode(mode)) {
                Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => Some(err),
                set => set.map(|()| None).map_err(LocalDestinationErrorKind::SettingFilePermissionsFailed)?,
            };
            // (some filesystems say yes and keep theirs, and the system takes a set-group-id bit away without a word; and
            //  another user's file that has this mode already lacks nothing)
            let now = fs::metadata(&filename).map_err(LocalDestinationErrorKind::SettingFilePermissionsFailed)?.permissions().mode() & 0o7777;
            if now != mode & 0o7777 {
                let err = refused.unwrap_or_else(|| std::io::Error::other(format!("the mode is {now:o} still")));
                return Err(LocalDestinationErrorKind::SettingFilePermissionsFailed(err));
            }
        }
        Ok(())
    }

    #[cfg(any(windows, target_os = "openbsd"))]
    // TODO: Windows support
    // TODO: openbsd support
    /// Set extended attributes for `item` (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the extended attributes for
    /// * `extended_attributes` - The extended attributes to set
    ///
    /// # Errors
    ///
    /// * If the extended attributes could not be set.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn set_extended_attributes(
        &self,
        _item: impl AsRef<Path>,
        _extended_attributes: &[ExtendedAttribute],
    ) -> AttributesSet {
        AttributesSet::default()
    }

    #[cfg(not(any(windows, target_os = "openbsd")))]
    /// Set the extended attributes of `item` (relative to the base path) to `extended_attributes`, all of them: what is there and isn't one of these is removed.
    ///
    /// Every one is tried, and the worst failure is returned: one that fails (a user attribute on an entry that refuses it) must not
    /// keep the others, an access ACL among them, from being set, nor hide that the disk refused another.
    pub(crate) fn set_extended_attributes(&self, item: impl AsRef<Path>, extended_attributes: &[ExtendedAttribute]) -> AttributesSet {
        let mut set = AttributesSet::default();
        let filename = match self.path(item) {
            Ok(filename) => filename,
            Err(err) => return AttributesSet { acl: true, other: true, failed: Some(err) },
        };
        let mut done = vec![false; extended_attributes.len()];
        let setting = |name: &str, source| LocalDestinationErrorKind::SettingXattrFailed {
            name: name.to_string(),
            filename: filename.clone(),
            source,
        };
        let there = match xattr::list(&filename) {
            Ok(there) => there,
            Err(source) => {
                // (a filesystem without any has none too many; which one is missing is all that is known otherwise)
                let none = source.kind() == std::io::ErrorKind::Unsupported;
                for ExtendedAttribute { name, .. } in extended_attributes {
                    set.failed(name, setting(name, std::io::Error::from(source.kind())));
                }
                set.acl |= !none;
                set.failed = Some(LocalDestinationErrorKind::ListingXattrsFailed { source, path: filename.clone() });
                return set;
            }
        };

        for curr_name in there {
            match extended_attributes.iter().enumerate().find(
                |(_, ExtendedAttribute { name, .. })| name == curr_name.to_string_lossy().as_ref(),
            ) {
                Some((index, ExtendedAttribute { name, value })) => {
                    done[index] = true;
                    match xattr::get(&filename, name) {
                        Err(source) => set.failed(name, LocalDestinationErrorKind::GettingXattrFailed {
                            name: name.clone(),
                            filename: filename.clone(),
                            source,
                        }),
                        Ok(curr_value) if value != &curr_value => {
                            if let Err(err) = xattr::set(&filename, name, value.as_deref().unwrap_or_default()) {
                                set.failed(name, xattr_not_set(&filename, name, value.as_deref().unwrap_or_default(), err));
                            }
                        }
                        Ok(_) => {}
                    }
                }
                None => {
                    if let Err(err) = xattr::remove(&filename, &curr_name) {
                        let name = curr_name.to_string_lossy();
                        warn!("error removing xattr {name} on {}: {err}", filename.display());
                        let err = setting(&name, err);
                        // (the system's own label, which it puts on every file here, isn't the entry's)
                        if err.is_the_disks() || !name.starts_with("security.") {
                            set.failed(&name, err);
                        }
                    }
                }
            }
        }

        for (index, ExtendedAttribute { name, value }) in extended_attributes.iter().enumerate() {
            if !done[index] {
                if let Err(err) = xattr::set(&filename, name, value.as_deref().unwrap_or_default()) {
                    set.failed(name, xattr_not_set(&filename, name, value.as_deref().unwrap_or_default(), err));
                }
            }
        }
        set
    }

    /// Set length of `item` (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The item to set the length for
    /// * `size` - The size to set the length to
    ///
    /// # Errors
    ///
    /// * If the file does not have a parent.
    /// * If the directory could not be created.
    /// * If the file could not be opened.
    /// * If the length of the file could not be set.
    ///
    /// # Notes
    ///
    /// Existing bytes within the new length are preserved for matching-chunk reuse. A file with more than `names` names isn't touched
    /// ([`Self::names_in_place`]); the same goes for the writes.
    /// If it doesn't exist, create a new (empty) one with given length. With `seen`, it has to be there and still be like this.
    pub(crate) fn set_length(
        &self,
        item: impl AsRef<Path>,
        size: u64,
        names: u64,
        seen: Option<&FileStat>,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;
        let dir = filename
            .parent()
            .ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(filename.clone()))?;
        fs::create_dir_all(dir).map_err(LocalDestinationErrorKind::DirectoryCreationFailed)?;

        let changed = || LocalDestinationErrorKind::ChangedMeanwhile(filename.clone());
        let file = OpenOptions::new()
            .create(seen.is_none())
            .truncate(false)
            .write(true)
            .open(&filename)
            .map_err(|e| if seen.is_some() && e.kind() == std::io::ErrorKind::NotFound { changed() } else { LocalDestinationErrorKind::OpeningFileFailed(e) })?;
        if let Some(seen) = seen
            && seen.differs(&file.metadata().map_err(LocalDestinationErrorKind::OpeningFileFailed)?)
        {
            return Err(changed());
        }
        no_other_name(&file, filename, names)?;
        file.set_len(size)
            .map_err(LocalDestinationErrorKind::SettingFileLengthFailed)
    }

    #[cfg(windows)]
    // TODO: Windows support
    /// Create a special file (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The item to create
    /// * `node` - The node to get the type from
    ///
    /// # Errors
    ///
    /// * If the special file could not be created.
    ///
    /// # Returns
    ///
    /// Ok if the special file was created.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn create_special(
        &self,
        _item: impl AsRef<Path>,
        _node: &Node,
    ) -> LocalDestinationResult<()> {
        Ok(())
    }

    #[cfg(not(windows))]
    /// Create a special file (relative to the base path). One that is there already and is `node`'s stays; another one of the same
    /// kind, a link to somewhere else say, gives way to it in one step.
    ///
    /// # Arguments
    ///
    /// * `item` - The item to create
    /// * `node` - The node to get the type from
    ///
    /// # Errors
    ///
    /// * If an entry of another kind is there.
    /// * If the symlink could not be created.
    /// * If the device could not be converted to the correct type.
    /// * If the device could not be created.
    pub(crate) fn create_special(
        &self,
        item: impl AsRef<Path>,
        node: &Node,
    ) -> LocalDestinationResult<()> {
        if !node.is_special() {
            return Ok(());
        }
        let filename = self.path(item)?;
        let Some(there) = fs::symlink_metadata(&filename).ok().filter(|there| same_kind(there.file_type(), node)) else {
            return Self::make_special(filename, node);
        };
        if same_special(&filename, &there, node) {
            return Ok(());
        }
        // (made beside it first, at a name that nothing has: without room for that, the one that is there stays)
        let dir = filename.parent().ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(filename.clone()))?;
        for _ in 0..64 {
            let beside = dir.join(format!(".rustic-{}-{}", std::process::id(), rand::random::<u32>()));
            if fs::symlink_metadata(&beside).is_ok() {
                continue;
            }
            Self::make_special(beside.clone(), node)?;
            return fs::rename(&beside, &filename).map_err(|err| {
                let _ = fs::remove_file(&beside);
                LocalDestinationErrorKind::OpeningFileFailed(err)
            });
        }
        Err(LocalDestinationErrorKind::OpeningFileFailed(std::io::Error::from(std::io::ErrorKind::AlreadyExists)))
    }

    /// Make the symlink, device, named pipe or socket of `node` at `filename`.
    #[cfg(not(windows))]
    fn make_special(filename: PathBuf, node: &Node) -> LocalDestinationResult<()> {
        match &node.node_type {
            NodeType::Symlink { .. } => {
                let linktarget = node.node_type.to_link();
                symlink(linktarget, &filename).map_err(|err| {
                    LocalDestinationErrorKind::SymlinkingFailed {
                        linktarget: linktarget.to_path_buf(),
                        filename,
                        source: err,
                    }
                })?;
            }
            NodeType::Dev { device } => {
                #[cfg(not(any(
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "openbsd",
                    all(target_os = "android", target_pointer_width = "32")
                )))]
                let device = *device;
                #[cfg(any(target_os = "macos", target_os = "ios", target_os = "openbsd"))]
                let device = i32::try_from(*device).map_err(|err| {
                    LocalDestinationErrorKind::DeviceIdConversionFailed {
                        target: "i32".to_string(),
                        device: *device,
                        source: err,
                    }
                })?;
                #[cfg(all(target_os = "android", target_pointer_width = "32"))]
                let device = u32::try_from(*device).map_err(|err| {
                    LocalDestinationErrorKind::DeviceIdConversionFailed {
                        target: "u32".to_string(),
                        device: *device,
                        source: err,
                    }
                })?;
                mknod(&filename, SFlag::S_IFBLK, Mode::empty(), device)
                    .map_err(LocalDestinationErrorKind::FromErrnoError)?;
            }
            NodeType::Chardev { device } => {
                #[cfg(not(any(
                    target_os = "macos",
                    target_os = "ios",
                    target_os = "openbsd",
                    all(target_os = "android", target_pointer_width = "32")
                )))]
                let device = *device;
                #[cfg(any(target_os = "macos", target_os = "ios", target_os = "openbsd"))]
                let device = i32::try_from(*device).map_err(|err| {
                    LocalDestinationErrorKind::DeviceIdConversionFailed {
                        target: "i32".to_string(),
                        device: *device,
                        source: err,
                    }
                })?;
                #[cfg(all(target_os = "android", target_pointer_width = "32"))]
                let device = u32::try_from(*device).map_err(|err| {
                    LocalDestinationErrorKind::DeviceIdConversionFailed {
                        target: "u32".to_string(),
                        device: *device,
                        source: err,
                    }
                })?;
                mknod(&filename, SFlag::S_IFCHR, Mode::empty(), device)
                    .map_err(LocalDestinationErrorKind::FromErrnoError)?;
            }
            NodeType::Fifo => {
                mknod(&filename, SFlag::S_IFIFO, Mode::empty(), 0)
                    .map_err(LocalDestinationErrorKind::FromErrnoError)?;
            }
            NodeType::Socket => {
                mknod(&filename, SFlag::S_IFSOCK, Mode::empty(), 0)
                    .map_err(LocalDestinationErrorKind::FromErrnoError)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Read the given item (relative to the base path)
    ///
    /// # Arguments
    ///
    /// * `item` - The item to read
    /// * `offset` - The offset to read from
    /// * `length` - The length to read
    ///
    /// # Errors
    ///
    /// * If the file could not be opened.
    /// * If the file could not be sought to the given position.
    /// * If the length of the file could not be converted to u32.
    /// * If the length of the file could not be read.
    pub(crate) fn read_at(
        &self,
        item: impl AsRef<Path>,
        offset: u64,
        length: u64,
    ) -> LocalDestinationResult<Bytes> {
        let filename = self.path(item)?;
        let mut file =
            File::open(filename).map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        _ = file
            .seek(SeekFrom::Start(offset))
            .map_err(LocalDestinationErrorKind::CouldNotSeekToPositionInFile)?;
        let mut vec = vec![
            0;
            length.try_into().map_err(|err| {
                LocalDestinationErrorKind::LengthConversionFailed {
                    target: "u8".to_string(),
                    length,
                    source: err,
                }
            })?
        ];
        file.read_exact(&mut vec)
            .map_err(LocalDestinationErrorKind::ReadingExactLengthOfFileFailed)?;
        Ok(vec.into())
    }

    /// [`Self::read_at`], if that is `id`'s content: somebody may have saved the file since it was compared. `None` too when it can't be read.
    pub(crate) fn read_matching(&self, item: impl AsRef<Path>, offset: u64, length: u64, id: &DataId) -> Option<Bytes> {
        self.read_at(item, offset, length).ok().filter(|data| id.blob_matches_reader(length, &mut data.as_ref()))
    }

    /// Check if a matching file exists.
    ///
    /// # Arguments
    ///
    /// * `item` - The item to check
    /// * `size` - The size to check
    ///
    /// # Returns
    ///
    /// If a file exists and size matches, this returns a `File` open for reading.
    /// In all other cases, returns `None`
    pub fn get_matching_file(&self, item: impl AsRef<Path>, size: u64) -> Option<File> {
        let filename = self.path(item).ok()?;
        fs::symlink_metadata(&filename).map_or_else(
            |_| None,
            |meta| {
                if meta.is_file() && meta.len() == size {
                    File::open(&filename).ok()
                } else {
                    None
                }
            },
        )
    }

    /// Write `data` to given item (relative to the base path) at `offset`
    ///
    /// # Arguments
    ///
    /// * `item` - The item to write to
    /// * `offset` - The offset to write at
    /// * `data` - The data to write
    ///
    /// # Errors
    ///
    /// * If the file could not be opened.
    /// * If the file could not be sought to the given position.
    /// * If the bytes could not be written to the file.
    ///
    /// # Notes
    ///
    /// This will create the file if it doesn't exist.
    pub(crate) fn write_at(
        &self,
        item: impl AsRef<Path>,
        offset: u64,
        data: &[u8],
        names: u64,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;
        let mut file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&filename)
            .map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        no_other_name(&file, filename, names)?;
        _ = file
            .seek(SeekFrom::Start(offset))
            .map_err(LocalDestinationErrorKind::CouldNotSeekToPositionInFile)?;
        file.write_all(data)
            .map_err(LocalDestinationErrorKind::CouldNotWriteToBuffer)?;
        Ok(())
    }

    /// Write sparse contents without leaving stale bytes in an existing destination.
    /// The restore planner has already set the final file length.
    pub(crate) fn write_sparse_at(
        &self,
        item: impl AsRef<Path>,
        offset: u64,
        data: &[u8],
        required: bool,
        ranges: &super::sparse::ZeroRanges,
        names: u64,
    ) -> LocalDestinationResult<()> {
        let filename = self.path(item)?;
        let mut file = OpenOptions::new()
            .write(true)
            .open(&filename)
            .map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        no_other_name(&file, filename, names)?;
        super::sparse::write_sparse(&mut file, offset, data, required, ranges)
            .map_err(LocalDestinationErrorKind::CouldNotWriteToBuffer)
    }

    /// How many names the ordinary file at `item` may have for it to be changed in place: the one, or all that it has when they are just
    /// those that the snapshot gives one file, its `group`. `None` when it has another one, here or outside of the destination. Whoever
    /// uses that name would get the change too, so the file has to be made anew ([`Self::begin_anew`], [`Self::make_anew`]).
    #[cfg(not(windows))]
    pub(crate) fn names_in_place(&self, item: impl AsRef<Path>, group: &[PathBuf]) -> Option<u64> {
        use std::os::unix::fs::MetadataExt;
        let Ok(there) = self.path(item).map(fs::symlink_metadata) else { return Some(1) };
        let Some(there) = there.ok().filter(|there| there.is_file() && there.nlink() > 1) else { return Some(1) };
        // (each name once, by its real directory: a directory can be mounted at two places of the destination. And a file that is
        //  mounted by itself isn't a name)
        let names: std::collections::BTreeSet<_> = group
            .iter()
            .filter_map(|name| {
                let path = self.path(name).ok()?;
                let same = fs::symlink_metadata(&path).is_ok_and(|m| (m.dev(), m.ino()) == (there.dev(), there.ino()));
                if same && !is_mounted(&path) { self.real_name(name) } else { None }
            })
            .collect();
        (names.len() as u64 == there.nlink()).then_some(there.nlink())
    }

    #[cfg(windows)]
    /// How many names a file has isn't asked on Windows.
    #[allow(clippy::unused_self, clippy::unnecessary_wraps)]
    pub(crate) fn names_in_place(&self, _item: impl AsRef<Path>, _group: &[PathBuf]) -> Option<u64> {
        Some(1)
    }

    /// Which name `item` is, by its real directory: a directory can be mounted at two places. `None` where that can't be asked.
    #[cfg(not(windows))]
    pub(crate) fn real_name(&self, item: impl AsRef<Path>) -> Option<(u64, u64, std::ffi::OsString)> {
        use std::os::unix::fs::MetadataExt;
        let path = self.path(item).ok()?;
        let dir = fs::metadata(path.parent()?).ok()?;
        Some((dir.dev(), dir.ino(), path.file_name()?.to_owned()))
    }

    #[cfg(windows)]
    /// The path itself: a directory has no number on Windows.
    pub(crate) fn real_name(&self, item: impl AsRef<Path>) -> Option<(u64, u64, std::ffi::OsString)> {
        Some((0, 0, self.path(item).ok()?.into_os_string()))
    }

    /// Begin a new file of `size` zeros that is to take the place of the ordinary file at `item`, whose other names keep the old one.
    /// With `seen`, only if that one is still like this.
    #[cfg(not(windows))]
    pub(crate) fn begin_anew(&self, item: impl AsRef<Path>, size: u64, seen: Option<&FileStat>) -> LocalDestinationResult<Anew> {
        let to = self.path(item)?;
        let dir = to.parent().ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(to.clone()))?;
        let unnamed = unnamed(dir);
        Self::begin(unnamed, to, size, seen)
    }

    /// [`Self::begin_anew`] with this file, or else one that has a name.
    #[cfg(not(windows))]
    fn begin(unnamed: Option<File>, to: PathBuf, size: u64, seen: Option<&FileStat>) -> LocalDestinationResult<Anew> {
        use std::os::unix::fs::OpenOptionsExt;
        let dir = to.parent().ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(to.clone()))?;
        // (a name that nothing has. A symlink isn't followed)
        let (file, named) = match unnamed {
            Some(file) => (file, None),
            None => beside(dir, |at| OpenOptions::new().read(true).write(true).create_new(true).mode(0o600).open(at))
                .map(|(file, at)| (file, Some(at)))
                .map_err(LocalDestinationErrorKind::OpeningFileFailed)?,
        };
        let there = fs::symlink_metadata(&to).ok();
        let changed = seen.is_some_and(|seen| there.as_ref().is_none_or(|there| seen.differs(there)));
        let new = Anew { file, named, was: there.map(|m| as_it_is(&m)), to };
        if changed {
            return Err(LocalDestinationErrorKind::ChangedMeanwhile(new.to.clone()));
        }
        new.file.set_len(size).map_err(LocalDestinationErrorKind::SettingFileLengthFailed)?;
        Ok(new)
    }

    /// Put a copy in the place of the ordinary file at `item`, readable for its owner alone, so that its metadata can be changed and its
    /// other names keep the old one. With `holes`, what is all zeros takes no room in it.
    #[cfg(not(windows))]
    pub(crate) fn make_anew(&self, item: impl AsRef<Path>, holes: bool) -> LocalDestinationResult<()> {
        self.copy_anew(item, holes, || ())
    }

    /// [`Self::make_anew`], with `copied` called once the copy is made.
    #[cfg(not(windows))]
    fn copy_anew(&self, item: impl AsRef<Path>, holes: bool, copied: impl FnOnce()) -> LocalDestinationResult<()> {
        use std::os::unix::fs::{FileExt, OpenOptionsExt};
        let path = self.path(&item)?;
        let old = OpenOptions::new()
            .read(true)
            .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_NONBLOCK)
            .open(&path)
            .map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        let was = old.metadata().map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        if !was.is_file() {
            return Err(LocalDestinationErrorKind::ChangedMeanwhile(path));
        }
        // (the file that is read, and not what has its name by now)
        let mut new = self.begin_anew(item, was.len(), None)?;
        new.was = Some(as_it_is(&was));
        let (mut at, mut data) = (0, vec![0; 1 << 20]);
        while at < was.len() {
            // (over a hole at once)
            #[cfg(target_os = "linux")]
            if holes {
                match rustix::fs::seek(&old, rustix::fs::SeekFrom::Data(at)) {
                    Ok(next) => at = next.min(was.len()),
                    Err(rustix::io::Errno::NXIO) => break,
                    Err(_) => {}
                }
            }
            let many = usize::try_from(was.len() - at).unwrap_or(usize::MAX).min(data.len());
            let many = old.read_at(&mut data[..many], at).map_err(LocalDestinationErrorKind::ReadingExactLengthOfFileFailed)?;
            if many == 0 {
                break;
            }
            new.write(at, &data[..many], holes)?;
            at += many as u64;
        }
        copied();
        new.put_in_place()
    }

    /// Create a hardlink `item` pointing to `source_item`, both relative to the base path.
    ///
    /// An entry that already exists at `item` is replaced, unless it already is that hardlink.
    ///
    /// # Arguments
    ///
    /// * `source_item` - The already-restored file to link to
    /// * `item` - The path to create as a hardlink
    ///
    /// # Errors
    ///
    /// * If the new hardlink does not have a parent directory.
    /// * If the directory could not be created.
    /// * If the hardlink could not be created.
    pub(crate) fn hard_link(
        &self,
        source_item: impl AsRef<Path>,
        item: impl AsRef<Path>,
    ) -> LocalDestinationResult<()> {
        let source_path = self.path(source_item)?;
        let filename = self.path(item)?;
        let dir = filename
            .parent()
            .ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(filename.clone()))?;
        fs::create_dir_all(dir).map_err(LocalDestinationErrorKind::DirectoryCreationFailed)?;
        // Publish the replacement atomically; removing the destination first
        // would lose it if link creation failed (e.g. quota or permission error).
        let link_result = match fs::hard_link(&source_path, &filename) {
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                // (nothing to do for a file that is linked already, so that it doesn't get a third name for a moment)
                if same_file(&source_path, &filename) {
                    return Ok(());
                }
                beside(dir, |at| fs::hard_link(&source_path, at)).and_then(|((), at)| {
                    let result = fs::rename(&at, &filename);
                    // rename may be a no-op when both paths already refer to the same inode.
                    let cleanup = fs::remove_file(&at);
                    result?;
                    match cleanup {
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
                        result => result,
                    }
                })
            }
            result => result,
        };
        link_result.map_err(|err| LocalDestinationErrorKind::HardLinkingFailed {
            source_path,
            filename,
            source: err,
        })?;
        Ok(())
    }
}

/// Whether nobody gave the open `file` at `path` more than `names` names meanwhile.
fn no_other_name(file: &File, path: PathBuf, names: u64) -> LocalDestinationResult<()> {
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::MetadataExt;
        if file.metadata().map_err(LocalDestinationErrorKind::OpeningFileFailed)?.nlink() > names {
            return Err(LocalDestinationErrorKind::AnotherName(path));
        }
    }
    #[cfg(windows)]
    let _ = (file, path, names);
    Ok(())
}

/// Whether something is mounted at `path` itself.
#[cfg(not(windows))]
fn is_mounted(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{AtFlags, CWD, StatxAttributes, StatxFlags, statx};
        statx(CWD, path, AtFlags::SYMLINK_NOFOLLOW, StatxFlags::empty())
            .is_ok_and(|st| st.stx_attributes.contains(StatxAttributes::MOUNT_ROOT))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// A new file in `dir`, readable for its owner alone, that has no name while it is written, so that a process which is killed leaves
/// nothing. `None` where there are no such files, or where they can't get a name: that is done by /proc.
#[cfg(not(windows))]
fn unnamed(dir: &Path) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use rustix::fs::{Mode, OFlags, open};
        open(dir, OFlags::TMPFILE | OFlags::RDWR | OFlags::CLOEXEC, Mode::from_raw_mode(0o600))
            .ok()
            .map(File::from)
            .filter(|file| fs::symlink_metadata(by_descriptor(file)).is_ok())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = dir;
        None
    }
}

#[cfg(target_os = "linux")]
fn by_descriptor(file: &File) -> PathBuf {
    use std::os::fd::AsRawFd;
    format!("/proc/self/fd/{}", file.as_raw_fd()).into()
}

/// Whether the entries at both paths are one file.
fn same_file(one: &Path, other: &Path) -> bool {
    #[cfg(not(windows))]
    {
        use std::os::unix::fs::MetadataExt;
        let id = |path| fs::symlink_metadata(path).map(|m| (m.dev(), m.ino())).ok();
        id(one).is_some() && id(one) == id(other)
    }
    #[cfg(windows)]
    {
        let _ = (one, other);
        false
    }
}

/// `make` something at a name in `dir` that nothing has.
fn beside<T>(dir: &Path, make: impl Fn(&Path) -> std::io::Result<T>) -> std::io::Result<(T, PathBuf)> {
    for _ in 0..64 {
        let at = dir.join(format!(".rustic-{}-{}", std::process::id(), rand::random::<u32>()));
        match make(&at) {
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            result => return result.map(|it| (it, at)),
        }
    }
    Err(std::io::ErrorKind::AlreadyExists.into())
}

/// What a change of a file would change: which one it is, its size and its time. (Not its change time: another name of it may have been put
/// aside just before, which changes that.)
#[cfg(not(windows))]
fn as_it_is(m: &fs::Metadata) -> [i128; 5] {
    use std::os::unix::fs::MetadataExt;
    [m.dev().into(), m.ino().into(), m.len().into(), m.mtime().into(), m.mtime_nsec().into()]
}

/// A file that takes the place of another once it is whole ([`LocalDestination::begin_anew`]). Dropped before that, it is gone, and the
/// old one is as it was.
#[cfg(not(windows))]
#[derive(Debug)]
pub(crate) struct Anew {
    file: File,
    /// The name it has beside the old one, if any.
    named: Option<PathBuf>,
    /// The old one, if there is one ([`as_it_is`]).
    was: Option<[i128; 5]>,
    to: PathBuf,
}

#[cfg(not(windows))]
impl Anew {
    /// Write `data` at `offset`, where nothing was written yet. With `holes`, what is all zeros takes no room.
    pub(crate) fn write(&self, offset: u64, data: &[u8], holes: bool) -> LocalDestinationResult<()> {
        let ranges = holes.then(|| super::sparse::ZeroRanges::new(data));
        super::sparse::write_fresh(&self.file, offset, data, ranges.as_ref()).map_err(LocalDestinationErrorKind::CouldNotWriteToBuffer)
    }

    /// Put it, whole, in the old one's place, unless somebody changed that one meanwhile.
    pub(crate) fn put_in_place(mut self) -> LocalDestinationResult<()> {
        // (on the disk before it has a name: else a power failure could leave the name without the content)
        self.file.sync_data().map_err(LocalDestinationErrorKind::CouldNotWriteToBuffer)?;
        #[cfg(target_os = "linux")]
        if self.named.is_none() {
            use rustix::fs::{AtFlags, CWD, linkat};
            let dir = self.to.parent().ok_or_else(|| LocalDestinationErrorKind::FileDoesNotHaveParent(self.to.clone()))?;
            let ((), at) = beside(dir, |at| Ok(linkat(CWD, by_descriptor(&self.file), CWD, at, AtFlags::SYMLINK_FOLLOW)?))
                .map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
            self.named = Some(at);
        }
        if fs::symlink_metadata(&self.to).ok().map(|m| as_it_is(&m)) != self.was {
            return Err(LocalDestinationErrorKind::ChangedMeanwhile(self.to.clone()));
        }
        if let Some(at) = &self.named {
            fs::rename(at, &self.to).map_err(LocalDestinationErrorKind::OpeningFileFailed)?;
        }
        self.named = None;
        Ok(())
    }
}

#[cfg(not(windows))]
impl Drop for Anew {
    fn drop(&mut self) {
        if let Some(at) = &self.named {
            let _ = fs::remove_file(at);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn hard_link_leaves_a_directory_in_place() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;
        fs::write(temp.path().join("canonical"), "restored")?;
        fs::create_dir(temp.path().join("link"))?;

        assert!(dest.hard_link("canonical", "link").is_err());

        assert!(temp.path().join("link").is_dir());
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn hard_link_replaces_a_symlink_to_the_canonical_file() -> Result<(), Box<dyn std::error::Error>>
    {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;
        fs::write(temp.path().join("canonical"), "restored")?;
        symlink("canonical", temp.path().join("link"))?;

        dest.hard_link("canonical", "link")?;

        assert!(!fs::symlink_metadata(temp.path().join("link"))?.is_symlink());
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn hard_link_keeps_the_file_when_a_symlinked_directory_makes_both_paths_one()
    -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;
        fs::create_dir(temp.path().join("real"))?;
        symlink("real", temp.path().join("alias"))?;
        fs::write(temp.path().join("real/canonical"), "restored")?;

        dest.hard_link("real/canonical", "alias/canonical")?;

        assert_eq!(
            fs::read_to_string(temp.path().join("real/canonical"))?,
            "restored"
        );
        Ok(())
    }

    #[test]
    fn test_path_sanitization() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;

        // Valid relative paths
        assert_eq!(dest.path("foo/bar")?, temp.path().join("foo/bar"));
        assert_eq!(dest.path("./foo")?, temp.path().join("foo"));
        assert_eq!(dest.path("")?, temp.path());

        // Path traversal attempts
        assert!(dest.path("../escaped").is_err());
        assert!(dest.path("../../etc/passwd").is_err());
        assert!(dest.path("a/../../b").is_err());
        assert!(dest.path("/absolute/path").is_err());

        Ok(())
    }

    #[test]
    fn test_operations_reject_traversal() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;

        assert!(dest.create_dir("../escaped_dir").is_err());
        assert!(dest.write_at("../escaped_file", 0, b"data", 1).is_err());
        assert!(dest.read_at("../escaped_file", 0, 4).is_err());
        assert!(dest.get_matching_file("../escaped_file", 4).is_none());

        Ok(())
    }

    #[test]
    fn a_file_that_was_changed_since_it_was_compared_is_neither_written_nor_read_from() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let a = temp.path().join("a");
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), false, false)?;
        let time = || filetime::set_file_mtime(&a, filetime::FileTime::from_unix_time(1, 2));
        fs::write(&a, "compared")?;
        time()?;
        let seen = FileStat::of(&fs::metadata(&a)?);
        let id = DataId::from(crate::crypto::hasher::hash(b"pare"));
        let read = || dest.read_matching("a", 3, 4, &id);
        assert_eq!(read().as_deref(), Some(b"pare".as_slice()));
        dest.set_length("a", 8, 1, Some(&seen))?;
        let write = || dest.set_length("a", 4, 1, Some(&seen));
        // (the same size, and a time of its own; a longer one with the same time; and none)
        fs::write(&a, "saved it")?;
        for how in ["time", "size", "gone"] {
            assert_eq!(read(), None, "{how}");
            let is = fs::read(&a).ok();
            assert!(matches!(write(), Err(LocalDestinationErrorKind::ChangedMeanwhile(path)) if path == a), "{how}");
            assert_eq!(fs::read(&a).ok(), is, "{how}");
            if how == "time" {
                fs::write(&a, "saved it once more")?;
                time()?;
            } else if how == "size" {
                fs::remove_file(&a)?;
            }
        }
        // (without having been compared, it is made. What is read goes by the content alone)
        dest.set_length("a", 4, 1, None)?;
        assert_eq!((fs::read(&a)?, read()), (vec![0; 4], None));
        fs::write(&a, "prepared again")?;
        assert_eq!(read().as_deref(), Some(b"pare".as_slice()));
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn a_file_is_changed_in_place_only_when_the_snapshot_gives_it_all_of_its_names() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let at = |name: &str| temp.path().join(name);
        fs::create_dir_all(at("to/sub"))?;
        let dest = LocalDestination::new(at("to").to_str().unwrap(), true, false)?;
        fs::write(at("to/a"), "one")?;
        symlink("a", at("to/link"))?;
        symlink("sub", at("to/same"))?;
        let ask = |item: &str, group: &[&str]| dest.names_in_place(item, &group.iter().map(PathBuf::from).collect::<Vec<_>>());
        assert_eq!(ask("a", &["a"]), Some(1));
        for other in ["missing", "sub", "link"] {
            assert_eq!(ask(other, &[other]), Some(1), "{other}");
        }
        fs::hard_link(at("to/a"), at("to/b"))?;
        fs::hard_link(at("to/a"), at("to/sub/c"))?;
        assert_eq!(ask("a", &["a", "b", "sub/c"]), Some(3));
        // (one that is another file, or not there, doesn't count; and one by two paths counts once)
        fs::write(at("to/d"), "one")?;
        assert_eq!(ask("a", &["a", "b", "sub/c", "d", "missing"]), Some(3));
        for group in [&["a"][..], &["a", "b"], &["a", "b", "d"], &["a", "sub/c", "same/c"]] {
            assert_eq!(ask("a", group), None, "{group:?}");
        }
        fs::hard_link(at("to/a"), at("outside"))?;
        assert_eq!(ask("a", &["a", "b", "sub/c"]), None);
        assert_eq!(ask("sub/c", &["a", "b", "sub/c", "same/c"]), None);
        // (and one that got a name since it was asked isn't written)
        assert!(matches!(dest.set_length("a", 1, 3, None), Err(LocalDestinationErrorKind::AnotherName(path)) if path == at("to/a")));
        assert!(matches!(dest.write_at("a", 0, b"two", 3), Err(LocalDestinationErrorKind::AnotherName(_))));
        let ranges = crate::backend::sparse::ZeroRanges::new(b"two");
        assert!(matches!(dest.write_sparse_at("a", 0, b"two", false, &ranges, 3), Err(LocalDestinationErrorKind::AnotherName(_))));
        assert_eq!(fs::read(at("outside"))?, b"one");
        dest.write_at("a", 0, b"two", 4)?;
        assert_eq!(fs::read(at("outside"))?, b"two");
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn a_file_that_is_made_anew_leaves_the_other_name_alone() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::MetadataExt;
        let temp = tempdir()?;
        let at = |name: &str| temp.path().join(name);
        let dest = LocalDestination::new(at("to").to_str().unwrap(), true, false)?;
        // (with a file that has no name while it is written, where there are some, and with one that has)
        for with in [unnamed(&at("to")), None] {
            let hidden = with.is_some();
            fs::write(at("to/a"), "one")?;
            fs::set_permissions(at("to/a"), fs::Permissions::from_mode(0o644))?;
            let _ = fs::remove_file(at("other"));
            fs::hard_link(at("to/a"), at("other"))?;
            let begin = |file| LocalDestination::begin(file, at("to/a"), 6, None);
            let beside = || fs::read_dir(at("to")).unwrap().count() - 1;
            // (dropped before it is whole: nothing is left)
            let new = begin(if hidden { unnamed(&at("to")) } else { None })?;
            new.write(0, b"two", false)?;
            assert_eq!(beside(), usize::from(!hidden));
            drop(new);
            assert_eq!((beside(), fs::read(at("to/a"))?), (0, b"one".to_vec()));
            let new = begin(with)?;
            new.write(4, b"\0x", true)?;
            new.write(0, b"two", true)?;
            new.put_in_place()?;
            assert_eq!((beside(), fs::read(at("to/a"))?, fs::read(at("other"))?), (0, b"two\0\0x".to_vec(), b"one".to_vec()));
            assert_eq!((fs::metadata(at("to/a"))?.mode() & 0o7777, fs::metadata(at("other"))?.mode() & 0o7777), (0o600, 0o644));
        }
        // (one that isn't what the plan saw any more isn't begun, whatever its size is: not for another name, but for its time or content)
        let seen = FileStat::of(&fs::metadata(at("to/a"))?);
        let begin = || dest.begin_anew("a", 3, Some(&seen)).map(drop);
        fs::hard_link(at("to/a"), at("fourth"))?;
        begin()?;
        fs::remove_file(at("fourth"))?;
        fs::write(at("to/a"), "sixsix")?;
        assert!(matches!(begin(), Err(LocalDestinationErrorKind::ChangedMeanwhile(path)) if path == at("to/a")));
        fs::remove_file(at("to/a"))?;
        assert!(matches!(begin(), Err(LocalDestinationErrorKind::ChangedMeanwhile(_))));
        assert_eq!(fs::read_dir(at("to"))?.count(), 0);
        fs::write(at("to/a"), "one")?;
        // (one that is changed while the new one is written)
        let new = LocalDestination::begin(unnamed(&at("to")), at("to/a"), 3, None)?;
        new.write(0, b"two", false)?;
        fs::write(at("to/a"), "saved")?;
        assert!(matches!(new.put_in_place(), Err(LocalDestinationErrorKind::ChangedMeanwhile(path)) if path == at("to/a")));
        assert_eq!((fs::read(at("to/a"))?, fs::read_dir(at("to"))?.count()), (b"saved".to_vec(), 1));
        // (a copy, holes too)
        let mut data = vec![0; 5_000_000];
        data[2_500_000] = 1;
        fs::write(at("to/a"), &data)?;
        fs::hard_link(at("to/a"), at("again"))?;
        for (holes, most) in [(false, u64::MAX), (true, 2_000)] {
            dest.make_anew("a", holes)?;
            assert_eq!(fs::read(at("to/a"))?, data);
            let now = fs::metadata(at("to/a"))?;
            assert!(now.nlink() == 1 && now.blocks() <= most, "{now:?}");
        }
        assert_eq!(fs::metadata(at("again"))?.nlink(), 1);
        // (one that is changed, or replaced, while it is copied isn't lost. One that gets another name is the same)
        let change = |how: &dyn Fn()| dest.copy_anew("a", true, how);
        let longer = || fs::write(at("to/a"), "longer").unwrap();
        let another = || {
            fs::write(at("to/new"), "new").unwrap();
            fs::rename(at("to/new"), at("to/a")).unwrap();
        };
        let time = || filetime::set_file_mtime(at("to/a"), filetime::FileTime::from_unix_time(1, 2)).unwrap();
        for (how, now) in [(&longer as &dyn Fn(), "longer"), (&another, "new"), (&time, "new")] {
            assert!(matches!(change(how), Err(LocalDestinationErrorKind::ChangedMeanwhile(path)) if path == at("to/a")));
            assert_eq!((fs::read_to_string(at("to/a"))?, fs::read_dir(at("to"))?.count()), (now.to_owned(), 1));
        }
        change(&|| fs::hard_link(at("to/a"), at("third")).unwrap())?;
        assert_eq!((fs::read(at("to/a"))?, fs::metadata(at("third"))?.nlink()), (b"new".to_vec(), 1));
        Ok(())
    }

    #[test]
    #[cfg(not(windows))]
    fn a_file_that_is_linked_already_is_left_as_it_is() -> Result<(), Box<dyn std::error::Error>> {
        use std::os::unix::fs::MetadataExt;
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().to_str().unwrap(), true, false)?;
        fs::write(temp.path().join("a"), "one")?;
        dest.hard_link("a", "b")?;
        let was = fs::metadata(temp.path().join("a"))?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        dest.hard_link("a", "b")?;
        let is = fs::metadata(temp.path().join("a"))?;
        assert_eq!((is.nlink(), is.ctime_nsec()), (2, was.ctime_nsec()));
        Ok(())
    }

    /// Every attribute is tried, and the failure that is reported is the one that ends the restore, though another came before it.
    /// (An attribute that is larger than a block has no room on ext4; elsewhere there is nothing to see)
    #[test]
    #[cfg(target_os = "linux")]
    fn the_worst_failure_of_the_attributes_is_reported() -> Result<(), Box<dyn std::error::Error>> {
        let temp = tempdir()?;
        let dest = LocalDestination::new(temp.path().join("to").to_str().unwrap(), true, false)?;
        fs::write(temp.path().join("to/f"), "")?;
        let large = vec![b'x'; 60_000];
        let no_room = xattr::set(temp.path().join("to/f"), "user.large", &large).is_err_and(|e| e.raw_os_error() == Some(Errno::ENOSPC as i32));
        if !no_room || nix::unistd::geteuid().is_root() {
            return Ok(());
        }
        let attribute = |name: &str, value: &[u8]| ExtendedAttribute { name: name.into(), value: Some(value.to_vec()) };
        let refused = attribute("trusted.mine", b"1");
        let file = temp.path().join("to/f");
        let set = |attributes: &[ExtendedAttribute]| dest.set_extended_attributes("f", attributes);

        let some = set(&[refused.clone(), attribute("user.a", b"a")]);
        assert!((some.acl, some.other) == (false, true) && !some.failed.unwrap().is_the_disks());
        // (no list at all: refused. The attribute with it is set)
        let acl = attribute("system.posix_acl_access", b"none");
        let some = set(&[acl.clone(), attribute("user.a", b"a")]);
        assert!((some.acl, some.other) == (true, false) && some.failed.is_some());
        let both = set(&[acl, refused.clone()]);
        assert!(both.acl && both.other);
        assert!(set(&[]).failed.is_none());
        // (and one that the disk has no room for isn't too large)
        let full = |name: &str| xattr_not_set(&file, name, &[], std::io::Error::from_raw_os_error(Errno::EDQUOT as i32));
        let mut both = AttributesSet::default();
        both.failed("user.large", xattr_not_set(&file, "user.large", &large, std::io::Error::from_raw_os_error(Errno::ENOSPC as i32)));
        assert_eq!(both.failed.as_ref().unwrap().too_large_attribute(), Some("user.large"));
        both.failed("user.c", full("user.c"));
        both.failed("user.d", full("user.d"));
        assert!(both.failed.as_ref().is_some_and(|e| e.is_the_disks() && e.to_string().contains("user.c")));
        for attributes in [
            [refused.clone(), attribute("user.large", &large), attribute("user.b", b"b")],
            [attribute("user.large", &large), refused.clone(), attribute("user.b", b"b")],
        ] {
            let err = set(&attributes).failed.unwrap();
            assert!(!err.is_the_disks() && err.too_large_attribute() == Some("user.large"), "{err}");
            assert_eq!(xattr::get(temp.path().join("to/f"), "user.b")?.as_deref(), Some(&b"b"[..]));
        }
        Ok(())
    }
}
