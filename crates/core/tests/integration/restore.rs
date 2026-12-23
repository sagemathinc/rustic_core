use std::{fs, path::PathBuf, str::FromStr};

#[cfg(not(windows))]
use std::os::unix::fs::MetadataExt;

use anyhow::Result;
use pretty_assertions::assert_eq;
use rstest::rstest;
use tempfile::tempdir;

use rustic_core::{
    BackupOptions, FileStat, FileTouch, LocalDestination, LsOptions, RestoreOptions, SparseRestore,
    repofile::SnapshotFile,
};

use super::{RepoOpen, TestSource, set_up_repo, tar_gz_testdata};

#[rstest]
#[cfg(not(windows))]
fn test_restore_preserves_hardlinks(
    tar_gz_testdata: Result<TestSource>,
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let (source, repo) = (tar_gz_testdata?, set_up_repo?.to_indexed_ids()?);

    let opts = BackupOptions::default().as_path(PathBuf::from_str("test")?);
    let _snapshot = repo.backup(&opts, &source.path_list(), SnapshotFile::default())?;

    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let ls_opts = LsOptions::default();
    let ls = repo.ls(&node, &ls_opts)?;

    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(
        restore_dir
            .path()
            .to_str()
            .expect("restore path is valid utf-8"),
        true,
        !node.is_dir(),
    )?;
    let restore_opts = RestoreOptions::default();
    let restore = || -> Result<()> {
        let plan = repo.prepare_restore(&restore_opts, ls.clone(), &dest, false)?;
        repo.restore(plan, &restore_opts, ls.clone(), &dest)?;
        Ok(())
    };
    restore()?;

    let hardlink = restore_dir.path().join("test/0/tests/testfile-hardlink");
    let linked = restore_dir.path().join("test/0/tests/testfile");
    let symlink = restore_dir.path().join("test/0/tests/testfile-symlink");

    let hardlink_meta = fs::metadata(&hardlink)?;
    let linked_meta = fs::metadata(&linked)?;
    assert_eq!(hardlink_meta.dev(), linked_meta.dev());
    assert_eq!(hardlink_meta.ino(), linked_meta.ino());
    assert_eq!(hardlink_meta.nlink(), 2);
    assert_eq!(linked_meta.nlink(), 2);
    assert_eq!(fs::read_to_string(&hardlink)?, fs::read_to_string(&linked)?);
    assert_eq!(fs::read_link(&symlink)?, PathBuf::from("testfile"));

    restore()?;
    assert_eq!(fs::metadata(&hardlink)?.ino(), linked_meta.ino());

    fs::remove_file(&hardlink)?;
    fs::write(&hardlink, "stale")?;
    restore()?;
    assert_eq!(fs::metadata(&hardlink)?.ino(), linked_meta.ino());

    Ok(())
}

#[rstest]
#[cfg(target_os = "linux")]
fn sparse_restore_roundtrip_and_overwrite(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    let mut mixed = vec![0; 16 * 1024 * 1024];
    for offset in (0..mixed.len()).step_by(65536) {
        mixed[offset..offset + 4096].fill(7);
    }
    let fixtures = [
        ("mixed", mixed),
        ("zero", vec![0; 1024 * 1024]),
        ("tail", [vec![9; 17], vec![0; 32768]].concat()),
        ("empty", vec![]),
    ];
    for (name, bytes) in &fixtures {
        fs::write(source.path().join(name), bytes)?;
    }
    fs::hard_link(source.path().join("mixed"), source.path().join("linked"))?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let opts = RestoreOptions::default()
        .strict(true)
        .sparse(SparseRestore::ByContentRequired)
        .verify_existing(true)
        .no_ownership(true);
    for existing in [false, true] {
        let restore_dir = tempdir()?;
        if existing {
            fs::create_dir(restore_dir.path().join("test"))?;
            for (name, bytes) in &fixtures {
                fs::write(
                    restore_dir.path().join("test").join(name),
                    vec![0xa5; bytes.len()],
                )?;
            }
        }
        let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
        repo.restore(plan, &opts, ls, &dest)?;
        for (name, bytes) in &fixtures {
            let path = restore_dir.path().join("test").join(name);
            fs::File::open(&path)?.sync_all()?;
            assert_eq!(&fs::read(&path)?, bytes);
            if *name == "mixed" {
                assert!(fs::metadata(&path)?.blocks() * 512 < bytes.len() as u64 / 2);
            }
        }
        assert_eq!(
            fs::metadata(restore_dir.path().join("test/mixed"))?.ino(),
            fs::metadata(restore_dir.path().join("test/linked"))?.ino(),
        );
        // Reuse verified chunks, but repair damage even if mtime has been reset.
        let zero_path = restore_dir.path().join("test/zero");
        let timestamp = filetime::FileTime::from_last_modification_time(&fs::metadata(&zero_path)?);
        fs::write(&zero_path, vec![0xa5; 1024 * 1024])?;
        filetime::set_file_mtime(&zero_path, timestamp)?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
        assert!(plan.matched_size > 0);
        repo.restore(plan, &opts, ls, &dest)?;
        assert_eq!(fs::read(zero_path)?, vec![0; 1024 * 1024]);
    }
    Ok(())
}

#[rstest]
fn restore_write_failure_returns_error(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::write(source.path().join("file"), vec![7; 16384])?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    fs::create_dir_all(restore_dir.path().join("test/file"))?;
    assert!(repo.restore(plan, &opts, ls, &dest).is_err());
    Ok(())
}

#[rstest]
#[cfg(target_os = "linux")]
fn strict_restore_reports_metadata_failure(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::write(source.path().join("file"), [7; 8192])?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default()
            .as_path(PathBuf::from("test"))
            .strict(true),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    for strict in [false, true] {
        let restore_dir = tempdir()?;
        let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
        let opts = RestoreOptions::default().strict(strict).no_ownership(true);
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
        let modified = ls.map(|item| {
            item.map(|(path, mut node)| {
                if node.is_file() {
                    node.meta.extended_attributes = serde_json::from_value(serde_json::json!([
                        {"name": "invalid-xattr-namespace", "value": "AQ=="}
                    ]))
                    .unwrap();
                }
                (path, node)
            })
        });
        assert_eq!(repo.restore(plan, &opts, modified, &dest).is_err(), strict);
        // (a restore that isn't strict says which entries, and what failed)
        let problems = dest.restore_problems();
        assert_eq!(problems.total, u64::from(!strict));
        if let [problem] = &problems.first[..] {
            assert!(problem.path.ends_with("file"), "{problem:?}");
            assert_eq!(problem.failed.len(), 1);
            assert_eq!(problem.failed[0].0, "set extended attributes");
        }
    }
    Ok(())
}

/// A symlink or FIFO that is there already isn't a problem, whatever is restored into the folder again; one in whose place
/// something else is, is (without `delete` that stays).
#[rstest]
#[cfg(unix)]
fn restore_problems_names_special_files_that_differ(set_up_repo: Result<RepoOpen>) -> Result<()> {
    use std::os::unix::fs::symlink;
    let source = TestSource::new(tempdir()?);
    for n in 0..rustic_core::RestoreProblems::LISTED + 5 {
        symlink("target", source.path().join(format!("link{n}")))?;
    }
    nix::unistd::mkfifo(&source.path().join("fifo"), nix::sys::stat::Mode::S_IRWXU)?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest:test", |_| true)?;
    let restore_dir = tempdir()?;
    let opts = RestoreOptions::default().no_ownership(true);
    let restore = || -> Result<rustic_core::RestoreProblems> {
        let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
        // (a clone's are the destination's)
        repo.restore(plan, &opts, ls, &dest.clone())?;
        Ok(dest.restore_problems())
    };
    assert_eq!(restore()?, rustic_core::RestoreProblems::default());
    assert_eq!(restore()?, rustic_core::RestoreProblems::default());

    let link = restore_dir.path().join("link1");
    fs::remove_file(&link)?;
    symlink("elsewhere", &link)?;
    fs::remove_file(restore_dir.path().join("fifo"))?;
    fs::write(restore_dir.path().join("fifo"), "a file")?;
    let mut problems = restore()?;
    problems.first.sort_by(|a, b| a.path.cmp(&b.path));
    assert_eq!(problems.total, 2, "{problems:?}");
    assert_eq!(problems.first[0].path, PathBuf::from("fifo"));
    assert_eq!(problems.first[1].path, PathBuf::from("link1"));
    assert!(problems.first.iter().all(|p| p.failed[0].0 == "create special file"));

    // (more than are listed: all are counted)
    for n in 0..rustic_core::RestoreProblems::LISTED + 5 {
        let link = restore_dir.path().join(format!("link{n}"));
        fs::remove_file(&link)?;
        symlink("elsewhere", &link)?;
    }
    let problems = restore()?;
    assert_eq!(problems.total, u64::try_from(rustic_core::RestoreProblems::LISTED)? + 6);
    assert_eq!(problems.first.len(), rustic_core::RestoreProblems::LISTED);
    Ok(())
}

#[rstest]
#[cfg(not(windows))]
fn restore_delete_replaces_entries_of_another_type(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("empty-dir"))?;
    fs::create_dir(source.path().join("full-dir"))?;
    fs::write(source.path().join("full-dir/child"), "child")?;
    fs::write(source.path().join("file-a"), "file a")?;
    fs::write(source.path().join("file-b"), "file b")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let restore = || -> Result<()> {
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
        repo.restore(plan, &opts, ls, &dest)?;
        Ok(())
    };
    restore()?;

    // A file where each directory was, a directory where each file was.
    let target = restore_dir.path().join("test");
    fs::remove_dir(target.join("empty-dir"))?;
    fs::write(target.join("empty-dir"), "not a directory")?;
    fs::remove_dir_all(target.join("full-dir"))?;
    fs::write(target.join("full-dir"), "not a directory")?;
    fs::remove_file(target.join("file-a"))?;
    fs::create_dir(target.join("file-a"))?;
    fs::remove_file(target.join("file-b"))?;
    fs::create_dir(target.join("file-b"))?;
    fs::write(target.join("file-b/inside"), "not in the snapshot")?;
    restore()?;

    assert!(fs::symlink_metadata(target.join("empty-dir"))?.is_dir());
    assert_eq!(fs::read_dir(target.join("empty-dir"))?.count(), 0);
    assert!(fs::symlink_metadata(target.join("full-dir"))?.is_dir());
    assert_eq!(fs::read_to_string(target.join("full-dir/child"))?, "child");
    assert_eq!(fs::read_to_string(target.join("file-a"))?, "file a");
    assert_eq!(fs::read_to_string(target.join("file-b"))?, "file b");
    let mut names: Vec<_> = fs::read_dir(&target)?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<Result<_, _>>()?;
    names.sort();
    assert_eq!(names, ["empty-dir", "file-a", "file-b", "full-dir"]);
    Ok(())
}

#[rstest]
#[cfg(not(windows))]
fn restore_without_delete_fails_on_a_directory_it_cannot_create(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("empty-dir"))?;
    fs::write(source.path().join("file"), "file")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    fs::create_dir(restore_dir.path().join("test"))?;
    fs::write(restore_dir.path().join("test/empty-dir"), "not a directory")?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);

    // a dry run reports it but doesn't fail
    let ls = repo.ls(&node, &LsOptions::default())?;
    assert!(repo.prepare_restore(&opts, ls, &dest, true).is_ok());

    let ls = repo.ls(&node, &LsOptions::default())?;
    let err = repo
        .prepare_restore(&opts, ls, &dest, false)
        .expect_err("a directory that can't be created is an error");
    assert!(
        err.to_string().contains("Cannot restore the directory"),
        "{err}"
    );
    // the existing entry is left alone
    assert_eq!(
        fs::read_to_string(restore_dir.path().join("test/empty-dir"))?,
        "not a directory"
    );
    Ok(())
}

#[rstest]
#[cfg(target_os = "linux")]
fn a_trust_predicate_decides_which_matching_files_are_read(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    let source = TestSource::new(tempdir()?);
    let odd = OsStr::from_bytes(b"odd\xff");
    for name in [OsStr::new("kept"), OsStr::new("read"), odd] {
        fs::write(source.path().join(name), "AAAA")?;
    }
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;

    // Other bytes, same size and mtime, in all three: only what the predicate refuses to trust is read.
    let target = restore_dir.path().join("test");
    for name in [OsStr::new("kept"), OsStr::new("read"), odd] {
        let p = target.join(name);
        let mtime = fs::metadata(&p)?.modified()?;
        fs::write(&p, "BBBB")?;
        fs::File::options()
            .write(true)
            .open(&p)?
            .set_modified(mtime)?;
    }
    let mut seen = vec![];
    let mut trust = |path: &Path, node: &rustic_core::repofile::Node, meta: &fs::Metadata| {
        assert_eq!(meta.len(), node.meta.size);
        seen.push(path.to_path_buf());
        path.file_name() == Some(OsStr::new("kept"))
    };
    for dry_run in [true, false] {
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore_trusting(&opts, ls.clone(), &dest, dry_run, &mut trust)?;
        assert_eq!(plan.stats.files.unchanged, 1, "dry run {dry_run}");
        assert_eq!(plan.stats.files.modify, 2, "dry run {dry_run}");
        if !dry_run {
            repo.restore(plan, &opts, ls, &dest)?;
        }
    }
    // the predicate saw each name exactly, once per run, non-UTF-8 bytes included
    assert_eq!(seen.len(), 6);
    seen.sort();
    seen.dedup();
    let mut want = vec![
        PathBuf::from("test/kept"),
        PathBuf::from("test/read"),
        Path::new("test").join(odd),
    ];
    want.sort();
    assert_eq!(seen, want);
    assert_eq!(fs::read(target.join("kept"))?, b"BBBB");
    assert_eq!(fs::read(target.join("read"))?, b"AAAA");
    assert_eq!(fs::read(target.join(odd))?, b"AAAA");

    // without a predicate, size and mtime are trusted as before
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls, &dest, true)?;
    assert_eq!(plan.stats.files.unchanged, 3);
    Ok(())
}

#[rstest]
#[cfg(target_os = "linux")]
fn restore_recording_reports_each_file_and_leaves_matching_metadata_alone(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    use std::collections::BTreeMap;
    use std::os::unix::fs::MetadataExt;

    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("d"))?;
    for name in ["a", "b", "d/c"] {
        fs::write(source.path().join(name), name)?;
    }
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);
    // (whether a verified file's pre-read stat must be its stat after the restore: not when the restore set metadata
    //  on it after the read, which moves its ctime)
    let same_stat = std::cell::Cell::new(true);
    let restore = |trust_all: bool| -> Result<BTreeMap<PathBuf, FileTouch>> {
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan =
            repo.prepare_restore_trusting(&opts, ls.clone(), &dest, false, &mut |_, _, _| {
                trust_all
            })?;
        let mut seen = BTreeMap::new();
        repo.restore_recording(plan, &opts, ls, &dest, &mut |path, node, mut touch| {
            // (a verified file's stat from before its read is its stat now: nothing wrote to it; then compared as a kind)
            if let FileTouch::Verified(pre) = touch {
                let now =
                    FileStat::of(&fs::symlink_metadata(restore_dir.path().join(path)).unwrap());
                if same_stat.get() {
                    assert_eq!(
                        pre, now,
                        "a verified file's pre-read stat isn't its stat after the restore"
                    );
                } else {
                    assert_eq!(
                        (pre.ino, pre.size, pre.mtime_ns),
                        (now.ino, now.size, now.mtime_ns)
                    );
                }
                touch = FileTouch::Verified(FileStat {
                    ino: 0,
                    ctime_ns: 0,
                    mtime_ns: 0,
                    size: 0,
                });
            }
            assert!(node.is_file());
            assert!(
                seen.insert(path.to_path_buf(), touch).is_none(),
                "reported twice"
            );
        })?;
        Ok(seen)
    };
    let want = |touch: FileTouch| {
        BTreeMap::from([
            (PathBuf::from("test/a"), touch),
            (PathBuf::from("test/b"), touch),
            (PathBuf::from("test/d/c"), touch),
        ])
    };

    // a first restore writes every file
    assert_eq!(restore(true)?, want(FileTouch::Written));
    let target = restore_dir.path().join("test");
    let ctimes = |names: &[&str]| -> Result<Vec<(i64, i64)>> {
        names
            .iter()
            .map(|n| fs::metadata(target.join(n)).map(|m| (m.ctime(), m.ctime_nsec())))
            .collect::<Result<_, _>>()
            .map_err(Into::into)
    };
    let before = ctimes(&["a", "b", "d/c"])?;
    std::thread::sleep(std::time::Duration::from_millis(20));

    // trusted files whose metadata already matches: reported as untouched, and their ctime is unchanged
    assert_eq!(restore(true)?, want(FileTouch::Untouched));
    assert_eq!(ctimes(&["a", "b", "d/c"])?, before);

    // a trusted file whose permissions differ gets them set (so its ctime moves); the others don't
    fs::set_permissions(
        target.join("b"),
        std::os::unix::fs::PermissionsExt::from_mode(0o600),
    )?;
    let b_before = ctimes(&["b"])?;
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(restore(true)?, want(FileTouch::Untouched));
    assert_ne!(ctimes(&["b"])?, b_before);
    assert_eq!(ctimes(&["a"])?, before[..1]);
    assert_eq!(
        fs::metadata(target.join("b"))?.mode() & 0o777,
        fs::metadata(source.path().join("b"))?.mode() & 0o777
    );

    // files the restore had to read and found equal are reported as verified, and (their metadata matching) keep
    // their ctime: nothing was written to them
    let all = ctimes(&["a", "b", "d/c"])?;
    std::thread::sleep(std::time::Duration::from_millis(20));
    assert_eq!(
        restore(false)?,
        want(FileTouch::Verified(FileStat {
            ino: 0,
            ctime_ns: 0,
            mtime_ns: 0,
            size: 0
        }))
    );
    assert_eq!(ctimes(&["a", "b", "d/c"])?, all);

    // an extended attribute the node doesn't have (removed since, at the source) means the metadata doesn't match:
    // it is removed again, even from a verified file, and one the node does have, with its value, still matches
    if xattr::set(target.join("b"), "user.sbcloud.test", b"draft").is_ok() {
        same_stat.set(false);
        assert_eq!(
            restore(false)?,
            want(FileTouch::Verified(FileStat {
                ino: 0,
                ctime_ns: 0,
                mtime_ns: 0,
                size: 0
            }))
        );
        assert!(
            xattr::get(target.join("b"), "user.sbcloud.test")?.is_none(),
            "an extended attribute the node lacks survived a restore of a verified file"
        );
        same_stat.set(true);
        let unchanged = ctimes(&["a", "b", "d/c"])?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            restore(false)?,
            want(FileTouch::Verified(FileStat {
                ino: 0,
                ctime_ns: 0,
                mtime_ns: 0,
                size: 0
            }))
        );
        assert_eq!(
            ctimes(&["a", "b", "d/c"])?,
            unchanged,
            "matching metadata was set again"
        );
    } else {
        eprintln!("(user extended attributes unsupported here: the xattr case is skipped)");
    }

    // a file with other bytes (same size) is written
    fs::write(
        target.join("a"),
        "X".repeat(fs::metadata(target.join("a"))?.len() as usize),
    )?;
    let got = restore(false)?;
    assert_eq!(got[&PathBuf::from("test/a")], FileTouch::Written);
    assert_eq!(
        got[&PathBuf::from("test/b")],
        FileTouch::Verified(FileStat {
            ino: 0,
            ctime_ns: 0,
            mtime_ns: 0,
            size: 0
        })
    );
    Ok(())
}

#[rstest]
#[cfg(not(windows))]
fn file_matches_node_compares_the_bytes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::write(source.path().join("f"), "AAAA")?;
    fs::write(source.path().join("empty"), "")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;

    let f = repo.node_from_snapshot_path("latest:test/f", |_| true)?;
    let empty = repo.node_from_snapshot_path("latest:test/empty", |_| true)?;
    let fp = PathBuf::from("test/f");
    assert!(repo.file_matches_node(&dest, &fp, &f)?);
    assert!(repo.file_matches_node(&dest, &PathBuf::from("test/empty"), &empty)?);
    fs::write(restore_dir.path().join("test/f"), "BBBB")?; // same size
    assert!(!repo.file_matches_node(&dest, &fp, &f)?);
    fs::write(restore_dir.path().join("test/f"), "AAAAA")?; // longer
    assert!(!repo.file_matches_node(&dest, &fp, &f)?);
    fs::remove_file(restore_dir.path().join("test/f"))?;
    assert!(!repo.file_matches_node(&dest, &fp, &f)?);
    Ok(())
}

/// A snapshot of `dir`'s entries (relative path, kind, file bytes), to tell whether anything changed.
#[cfg(not(windows))]
fn tree_of(dir: &std::path::Path) -> Vec<(String, String)> {
    let mut out = vec![];
    for entry in walkdir::WalkDir::new(dir).sort_by_file_name() {
        let entry = entry.unwrap();
        let rel = entry.path().strip_prefix(dir).unwrap().display().to_string();
        let what = if entry.file_type().is_dir() {
            "dir".to_string()
        } else {
            fs::read_to_string(entry.path()).unwrap_or_default()
        };
        out.push((rel, what));
    }
    out
}

#[rstest]
#[cfg(not(windows))]
fn a_dry_plan_changes_nothing_and_its_pending_changes_then_restore_like_a_real_plan(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("empty-dir"))?;
    fs::create_dir(source.path().join("full-dir"))?;
    fs::write(source.path().join("full-dir/child"), "child")?;
    fs::create_dir_all(source.path().join("new/deep"))?;
    fs::write(source.path().join("new/deep/f"), "deep")?;
    fs::write(source.path().join("file-a"), "file a")?;
    fs::write(source.path().join("file-b"), "file b")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;

    // entries of another type where the snapshot's are, a missing subtree, and the destination's own extras
    let target = restore_dir.path().join("test");
    fs::remove_dir(target.join("empty-dir"))?;
    fs::write(target.join("empty-dir"), "not a directory")?;
    fs::remove_dir_all(target.join("full-dir"))?;
    fs::write(target.join("full-dir"), "not a directory")?;
    fs::remove_file(target.join("file-a"))?;
    fs::create_dir(target.join("file-a"))?;
    fs::write(target.join("file-a/inside"), "not in the snapshot")?;
    fs::remove_dir_all(target.join("new"))?;
    fs::write(target.join("extra"), "extra")?;
    fs::create_dir(target.join("extra-dir"))?;
    fs::write(target.join("extra-dir/x"), "x")?;

    let before = tree_of(restore_dir.path());
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, true)?;
    assert_eq!(tree_of(restore_dir.path()), before, "a dry plan changed the destination");
    assert!(plan.restore_size > 0);
    plan.apply_pending(&dest, &opts)?;
    repo.restore(plan, &opts, ls, &dest)?;

    assert!(fs::symlink_metadata(target.join("empty-dir"))?.is_dir());
    assert_eq!(fs::read_to_string(target.join("full-dir/child"))?, "child");
    assert_eq!(fs::read_to_string(target.join("new/deep/f"))?, "deep");
    assert_eq!(fs::read_to_string(target.join("file-a"))?, "file a");
    assert_eq!(fs::read_to_string(target.join("file-b"))?, "file b");
    let mut names: Vec<_> = fs::read_dir(&target)?
        .map(|entry| entry.map(|entry| entry.file_name()))
        .collect::<Result<_, _>>()?;
    names.sort();
    assert_eq!(names, ["empty-dir", "file-a", "file-b", "full-dir", "new"]);
    Ok(())
}

#[rstest]
#[cfg(not(windows))]
fn apply_pending_without_delete_refuses_a_directory_it_cannot_create(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("empty-dir"))?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    fs::create_dir(restore_dir.path().join("test"))?;
    fs::write(restore_dir.path().join("test/empty-dir"), "not a directory")?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls, &dest, true)?;
    let err = plan.apply_pending(&dest, &opts).expect_err("a directory that can't be created is an error");
    assert!(err.to_string().contains("Cannot restore the directory"), "{err}");
    assert_eq!(fs::read_to_string(restore_dir.path().join("test/empty-dir"))?, "not a directory");
    Ok(())
}

#[rstest]
#[cfg(not(windows))]
fn a_file_beneath_a_symlink_the_dry_plan_will_replace_is_restored(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("d"))?;
    fs::write(source.path().join("d/k"), "keep")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    for dry in [true, false] {
        let restore_dir = tempdir()?;
        let target = restore_dir.path().join("test");
        // d is a symlink to shared/, which holds a k equal to the snapshot's (and isn't in the snapshot)
        fs::create_dir_all(target.join("shared"))?;
        fs::write(target.join("shared/k"), "keep")?;
        std::os::unix::fs::symlink("shared", target.join("d"))?;
        let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let plan = repo.prepare_restore(&opts, ls.clone(), &dest, dry)?;
        assert!(plan.restore_size > 0, "dry={dry}: k beneath the symlink counted as already there");
        plan.apply_pending(&dest, &opts)?;
        repo.restore(plan, &opts, ls, &dest)?;
        assert!(fs::symlink_metadata(target.join("d"))?.is_dir(), "dry={dry}");
        assert_eq!(fs::read_to_string(target.join("d/k"))?, "keep", "dry={dry}");
        assert!(!target.join("shared").exists(), "dry={dry}");
    }
    Ok(())
}

/// A file of the snapshot found at an inode the dry plan removes: on a case-folding filesystem, `k` opens the extra `K`
/// (simulated here by a hard link, the same inode under both names). It must not count as already restored.
#[rstest]
#[cfg(not(windows))]
fn a_file_found_at_an_extra_the_dry_plan_removes_is_restored(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("d"))?;
    fs::write(source.path().join("d/k"), "keep")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let restore_dir = tempdir()?;
    let target = restore_dir.path().join("test");
    fs::create_dir_all(target.join("d"))?;
    fs::write(target.join("d/K"), "keep")?;
    fs::hard_link(target.join("d/K"), target.join("d/k"))?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, true)?;
    assert!(plan.restore_size > 0, "k was matched against the K the plan removes");
    plan.apply_pending(&dest, &opts)?;
    repo.restore(plan, &opts, ls, &dest)?;
    assert_eq!(fs::read_to_string(target.join("d/k"))?, "keep");
    assert!(!target.join("d/K").exists());
    Ok(())
}

/// The other name order: the snapshot's `K` is planned before the extra `k` that it opens (on a case-folding filesystem
/// they are one file; simulated by a hard link). Once the walk has scheduled `k` for removal, `K` must be restored,
/// whether it was taken as unchanged unread (default) or verified by reading (`verify_existing`).
#[rstest]
#[case(false)]
#[case(true)]
#[cfg(not(windows))]
fn a_file_matched_before_the_walk_removes_its_alias_is_restored(
    set_up_repo: Result<RepoOpen>,
    #[case] verify: bool,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("d"))?;
    fs::write(source.path().join("d/K"), "keep")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let first = RestoreOptions::default().no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&first, ls.clone(), &dest, false)?;
    repo.restore(plan, &first, ls, &dest)?;
    let target = restore_dir.path().join("test");
    fs::hard_link(target.join("d/K"), target.join("d/k"))?;

    let opts = RestoreOptions::default().delete(true).no_ownership(true).verify_existing(verify);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, true)?;
    assert!(plan.restore_size > 0, "K was taken as already there through the k the plan removes (verify={verify})");
    assert_eq!(plan.matched_size, 0, "K is still reported as matched (verify={verify})");
    plan.apply_pending(&dest, &opts)?;
    repo.restore(plan, &opts, ls, &dest)?;
    assert_eq!(fs::read_to_string(target.join("d/K"))?, "keep");
    assert!(!target.join("d/k").exists());
    Ok(())
}

/// A partial match against a file the dry plan removes: the snapshot's 9 MiB `K` matches the local file in every chunk
/// but the last, and that file is also the extra `k` the plan removes (one file on a case-folding filesystem; a hard
/// link here). No blob may be taken from it: the whole file is to be written, and the plan's size says so.
#[rstest]
#[cfg(not(windows))]
fn a_partial_match_against_a_file_the_dry_plan_removes_writes_every_blob(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("d"))?;
    let mut data = vec![0_u8; 9 << 20];
    let mut x: u32 = 1;
    for b in data.iter_mut() {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (x >> 24) as u8;
    }
    fs::write(source.path().join("d/K"), &data)?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let target = restore_dir.path().join("test");
    fs::create_dir_all(target.join("d"))?;
    let mut local = data.clone();
    *local.last_mut().unwrap() ^= 0xff;
    fs::write(target.join("d/K"), &local)?;
    fs::hard_link(target.join("d/K"), target.join("d/k"))?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, true)?;
    assert_eq!(plan.restore_size, data.len() as u64, "blobs were matched from the file the plan removes");
    plan.apply_pending(&dest, &opts)?;
    repo.restore(plan, &opts, ls, &dest)?;
    assert!(fs::read(target.join("d/K"))? == data, "K isn't the snapshot's");
    assert!(!target.join("d/k").exists());
    Ok(())
}

/// `apply_pending` re-validates each entry and its ancestors against the plan before changing it: an entry made
/// again (at whatever inode the filesystem gives it), an entry the plan didn't see beneath a directory it removes, a
/// changed entry there, and another directory in an ancestor's place are each refused, and kept.
#[rstest]
#[case("a")]
#[case("b")]
#[case("c")]
#[case("d")]
#[case("e")]
#[case("f")]
#[cfg(unix)]
fn apply_re_validates_each_entry_and_its_ancestors_before_changing_it(
    set_up_repo: Result<RepoOpen>,
    #[case] change: &str,
) -> Result<()> {
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("a"))?;
    fs::write(source.path().join("a/keep"), "keep")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let other = tempdir()?;
    let target = restore_dir.path().join("test");
    fs::create_dir_all(target.join("a"))?;
    fs::write(target.join("a/keep"), "keep")?;
    if change != "b" {
        fs::write(target.join("a/extra"), "extra")?;
    }
    fs::create_dir(target.join("a/xdir"))?;
    fs::write(target.join("a/xdir/f"), "f")?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls, &dest, true)?;
    // (past any filesystem's timestamp granularity: an entry made from here on has a later ctime than the plan saw)
    std::thread::sleep(std::time::Duration::from_millis(50));
    fs::write(other.path().join("extra"), "other")?;
    fs::create_dir(other.path().join("xdir"))?;
    fs::write(other.path().join("xdir/f"), "other")?;
    match change {
        "a" | "b" => {
            fs::rename(target.join("a"), target.join("a.moved"))?;
            std::os::unix::fs::symlink(other.path(), target.join("a"))?;
        }
        "c" => {
            fs::remove_file(target.join("a/extra"))?;
            fs::write(target.join("a/extra"), "someone else's")?;
        }
        "d" => fs::write(target.join("a/xdir/new"), "someone else's")?,
        "e" => {
            fs::remove_file(target.join("a/xdir/f"))?;
            fs::write(target.join("a/xdir/f"), "someone else's")?;
        }
        _ => {
            fs::rename(target.join("a"), target.join("a.moved"))?;
            fs::create_dir(target.join("a"))?;
            fs::write(target.join("a/extra"), "someone else's")?;
        }
    }
    let err = plan.apply_pending(&dest, &opts).expect_err("refused");
    assert!(err.to_string().contains("changed while the restore was planned"), "{err}");
    assert_eq!(fs::read_to_string(other.path().join("extra"))?, "other");
    assert_eq!(fs::read_to_string(other.path().join("xdir/f"))?, "other");
    match change {
        "c" | "f" => assert_eq!(fs::read_to_string(target.join("a/extra"))?, "someone else's"),
        "d" => assert_eq!(fs::read_to_string(target.join("a/xdir/new"))?, "someone else's"),
        "e" => assert_eq!(fs::read_to_string(target.join("a/xdir/f"))?, "someone else's"),
        _ => {}
    }
    Ok(())
}

/// A read-only directory (0555) and a read-only file (0444) keep their user extended attributes through a restore:
/// they are set before the mode makes the entry read-only.
#[rstest]
#[cfg(target_os = "linux")]
fn read_only_entries_keep_their_extended_attributes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let source = TestSource::new(tempdir()?);
    let ro = source.path().join("ro");
    fs::create_dir(&ro)?;
    fs::write(ro.join("f"), "f")?;
    if xattr::set(&ro, "user.sbcloud.tag", b"dir").is_err() {
        eprintln!("(user extended attributes unsupported here: skipped)");
        return Ok(());
    }
    xattr::set(ro.join("f"), "user.sbcloud.tag", b"file")?;
    fs::set_permissions(ro.join("f"), fs::Permissions::from_mode(0o444))?;
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o555))?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o755))?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let opts = RestoreOptions::default().strict(true).no_ownership(true);
    let restore_dir = tempdir()?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;
    let got = restore_dir.path().join("test/ro");
    let result = (|| -> Result<()> {
        assert_eq!(fs::metadata(&got)?.permissions().mode() & 0o777, 0o555);
        assert_eq!(fs::metadata(got.join("f"))?.permissions().mode() & 0o777, 0o444);
        assert_eq!(xattr::get(&got, "user.sbcloud.tag")?.as_deref(), Some(&b"dir"[..]));
        assert_eq!(xattr::get(got.join("f"), "user.sbcloud.tag")?.as_deref(), Some(&b"file"[..]));
        Ok(())
    })();
    let _ = fs::set_permissions(&got, fs::Permissions::from_mode(0o755));
    result
}

/// A restore over existing read-only entries: one the snapshot makes writable gets its new tag; a file that stays
/// read-only gets its changed tag; a directory gets the snapshot's access ACL (owning group ---, mask r-x) whatever
/// happens to a tag, so the owning group isn't left with the mask's access.
#[rstest]
#[cfg(target_os = "linux")]
fn restoring_over_read_only_entries_sets_their_tags_and_acl(set_up_repo: Result<RepoOpen>) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    const U: u32 = u32::MAX;
    let acl = |e: &[(u16, u16, u32)]| -> Vec<u8> {
        let mut b = 2u32.to_le_bytes().to_vec();
        for (t, p, i) in e {
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(&p.to_le_bytes());
            b.extend_from_slice(&i.to_le_bytes());
        }
        b
    };
    let want_acl = acl(&[(1, 7, U), (2, 5, 1234), (4, 0, U), (0x10, 5, U), (0x20, 0, U)]);
    let source = TestSource::new(tempdir()?);
    let src = source.path();
    fs::create_dir(src.join("w"))?;
    fs::write(src.join("w/f"), "f")?;
    fs::write(src.join("ro"), "ro")?;
    fs::create_dir(src.join("acl"))?;
    if xattr::set(src.join("w"), "user.sbcloud.tag", b"new").is_err()
        || xattr::set(src.join("acl"), "system.posix_acl_access", &want_acl).is_err()
    {
        eprintln!("(user extended attributes or ACLs unsupported here: skipped)");
        return Ok(());
    }
    xattr::set(src.join("w/f"), "user.sbcloud.tag", b"new")?;
    xattr::set(src.join("ro"), "user.sbcloud.tag", b"t2")?;
    xattr::set(src.join("acl"), "user.sbcloud.tag", b"a")?;
    fs::set_permissions(src.join("ro"), fs::Permissions::from_mode(0o444))?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    // (the destination as it was before: read-only, without the tags or the ACL)
    let restore_dir = tempdir()?;
    let t = restore_dir.path().join("test");
    fs::create_dir_all(t.join("w"))?;
    fs::write(t.join("w/f"), "f")?;
    fs::write(t.join("ro"), "ro")?;
    fs::create_dir(t.join("acl"))?;
    xattr::set(t.join("ro"), "user.sbcloud.tag", b"t1")?;
    for (p, m) in [("w/f", 0o444), ("w", 0o555), ("ro", 0o444), ("acl", 0o555)] {
        fs::set_permissions(t.join(p), fs::Permissions::from_mode(m))?;
    }
    let opts = RestoreOptions::default().no_ownership(true);
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;
    let mode = |p: &str| -> Result<u32> { Ok(fs::metadata(t.join(p))?.permissions().mode() & 0o777) };
    let tag = |p: &str| -> Result<Option<Vec<u8>>> { Ok(xattr::get(t.join(p), "user.sbcloud.tag")?) };
    let result = (|| -> Result<()> {
        assert_eq!((mode("w")?, tag("w")?.as_deref()), (0o755, Some(&b"new"[..])));
        assert_eq!((mode("w/f")?, tag("w/f")?.as_deref()), (0o644, Some(&b"new"[..])));
        assert_eq!((mode("ro")?, tag("ro")?.as_deref()), (0o444, Some(&b"t2"[..])));
        assert_eq!(mode("acl")?, 0o750);
        assert_eq!(xattr::get(t.join("acl"), "system.posix_acl_access")?.as_deref(), Some(&want_acl[..]));
        assert_eq!(tag("acl")?.as_deref(), Some(&b"a"[..]));
        Ok(())
    })();
    for p in ["w", "acl"] {
        let _ = fs::set_permissions(t.join(p), fs::Permissions::from_mode(0o755));
    }
    result
}

/// With `delete`, a dry plan's apply removes additional entries in a directory that is read-only in the destination
/// (`0555`), and in a read-only directory it removes as a whole, and creates a missing directory in one. Each such
/// directory is made owner-writable for the change and has its mode put back; the restore then sets the snapshot's.
#[rstest]
#[cfg(not(windows))]
fn apply_changes_read_only_directories_and_puts_their_mode_back(set_up_repo: Result<RepoOpen>) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let source = TestSource::new(tempdir()?);
    fs::create_dir_all(source.path().join("w/new"))?;
    fs::write(source.path().join("w/k"), "keep")?;
    fs::write(source.path().join("w/new/f"), "new")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let restore_dir = tempdir()?;
    let t = restore_dir.path().join("test");
    fs::create_dir_all(t.join("w/sub/deep"))?;
    fs::write(t.join("w/k"), "keep")?;
    fs::write(t.join("w/x"), "not in the snapshot")?;
    fs::write(t.join("w/sub/deep/y"), "not in the snapshot")?;
    for (p, m) in [("w/sub/deep", 0o555), ("w/sub", 0o555), ("w", 0o555)] {
        fs::set_permissions(t.join(p), fs::Permissions::from_mode(m))?;
    }
    let mode = |p: &str| -> Result<u32> { Ok(fs::metadata(t.join(p))?.permissions().mode() & 0o777) };
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let ls = repo.ls(&node, &LsOptions::default())?;
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, true)?;
    let result = (|| -> Result<()> {
        plan.apply_pending(&dest, &opts)?;
        assert!(!t.join("w/x").exists(), "the additional file in the read-only directory is still there");
        assert!(!t.join("w/sub").exists(), "the additional read-only directory is still there");
        assert!(t.join("w/new").is_dir(), "the missing directory wasn't made");
        assert_eq!(mode("w")?, 0o555, "the apply left the directory's mode changed");
        repo.restore(plan, &opts, ls, &dest)?;
        assert_eq!(fs::read_to_string(t.join("w/new/f"))?, "new");
        assert_eq!(mode("w")?, 0o755);
        Ok(())
    })();
    let _ = fs::set_permissions(t.join("w"), fs::Permissions::from_mode(0o755));
    for p in ["w/sub", "w/sub/deep"] {
        let _ = fs::set_permissions(t.join(p), fs::Permissions::from_mode(0o755));
    }
    result
}

/// With `delete`, a removal that fails fails the restore, strict or not (here a real plan's, in a directory that isn't
/// writable), and so does a destination directory the walk can't read: an additional entry in it would otherwise be
/// kept without a word.
#[rstest]
#[cfg(not(windows))]
fn with_delete_a_removal_that_fails_or_an_unreadable_directory_fails_the_restore(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let source = TestSource::new(tempdir()?);
    fs::create_dir(source.path().join("w"))?;
    fs::write(source.path().join("w/k"), "keep")?;
    let repo = set_up_repo?.to_indexed_ids()?;
    let _snapshot = repo.backup(
        &BackupOptions::default().as_path(PathBuf::from("test")),
        &source.path_list(),
        SnapshotFile::default(),
    )?;
    let repo = repo.to_indexed()?;
    let node = repo.node_from_snapshot_path("latest", |_| true)?;
    let opts = RestoreOptions::default().delete(true).no_ownership(true);
    let restore_dir = tempdir()?;
    if fs::metadata(restore_dir.path())?.uid() == 0 {
        eprintln!("(as root nothing is refused: skipped)");
        return Ok(());
    }
    let t = restore_dir.path().join("test");
    fs::create_dir_all(t.join("w"))?;
    fs::write(t.join("w/k"), "keep")?;
    fs::write(t.join("w/x"), "not in the snapshot")?;
    let dest = LocalDestination::new(restore_dir.path().to_str().unwrap(), true, false)?;
    let result = (|| -> Result<()> {
        fs::set_permissions(t.join("w"), fs::Permissions::from_mode(0o555))?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let err = repo.prepare_restore(&opts, ls, &dest, false).expect_err("a failed removal is an error");
        assert!(err.to_string().contains("remove file"), "{err}");
        assert!(t.join("w/x").exists());

        fs::set_permissions(t.join("w"), fs::Permissions::from_mode(0o000))?;
        let ls = repo.ls(&node, &LsOptions::default())?;
        let err = repo.prepare_restore(&opts, ls, &dest, true).expect_err("an unreadable directory is an error");
        assert!(err.to_string().contains("inspect the destination"), "{err}");
        // (without delete, as before: what can't be read is only logged)
        let ls = repo.ls(&node, &LsOptions::default())?;
        let _plan = repo.prepare_restore(&opts.delete(false), ls, &dest, true)?;
        Ok(())
    })();
    let _ = fs::set_permissions(t.join("w"), fs::Permissions::from_mode(0o755));
    result
}
