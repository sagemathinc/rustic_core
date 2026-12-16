use anyhow::Result;
use insta::assert_debug_snapshot;
use rstest::rstest;
use tempfile::tempdir;

use rustic_core::CheckOptions;

use crate::repo_from_fixture;

#[rstest]
#[case("repo-data-missing.tar.gz")]
#[case("repo-duplicates.tar.gz")]
// #[case("repo-index-missing-blob.tar.gz")] TODO: Activate when paths are identical for unix/windows
#[case("repo-index-missing.tar.gz")]
#[case("repo-mixed.tar.gz")]
#[case("repo-obsolete-index.tar.gz")]
#[case("repo-unreferenced-data.tar.gz")]
#[case("repo-unused-data-missing.tar.gz")]
fn test_check(#[case] repo_file: &str) -> Result<()> {
    // unpack repo
    let dir = tempdir()?;
    let repo = repo_from_fixture(&dir, repo_file)?;

    let opts = CheckOptions::default().read_data(true);
    let check_results = repo.check(opts)?;
    assert_debug_snapshot!(repo_file, check_results);

    Ok(())
}

/// Open a password repository on a local directory, with this cache directory.
fn open_local(
    repo_dir: &std::path::Path,
    cache_dir: &std::path::Path,
) -> Result<rustic_core::Repository<rustic_core::OpenStatus>> {
    use rustic_core::{Credentials, Repository, RepositoryBackends, RepositoryOptions};
    use std::sync::Arc;
    let be = rustic_backend::LocalBackend::new(repo_dir.to_str().unwrap(), None)?;
    let be = RepositoryBackends::new(Arc::new(be), None);
    let options = RepositoryOptions::default().cache_dir(cache_dir.to_path_buf());
    Ok(Repository::new(&options, &be)?.open(&Credentials::password("test"))?)
}

#[rstest]
#[case::index("index")]
#[case::snapshot("snapshots")]
fn a_corrupt_file_is_found_with_a_warm_cache(#[case] subdir: &str) -> Result<()> {
    use rustic_core::{
        BackupOptions, ConfigOptions, Credentials, KeyOptions, PathList, Repository,
        RepositoryBackends, RepositoryOptions, repofile::SnapshotFile,
    };
    use std::sync::Arc;

    let repo_dir = tempdir()?;
    let cache_dir = tempdir()?;
    let source = tempdir()?;
    std::fs::write(source.path().join("file"), vec![7; 10_000])?;

    // a repository with one snapshot (an index and a snapshot file)
    {
        let be = rustic_backend::LocalBackend::new(repo_dir.path().to_str().unwrap(), None)?;
        let be = RepositoryBackends::new(Arc::new(be), None);
        let options = RepositoryOptions::default().cache_dir(cache_dir.path().to_path_buf());
        let repo = Repository::new(&options, &be)?.init(
            &Credentials::password("test"),
            &KeyOptions::default(),
            &ConfigOptions::default(),
        )?;
        let repo = repo.to_indexed_ids()?;
        let opts = BackupOptions::default().no_scan(true);
        _ = repo.backup(
            &opts,
            &PathList::from_iter([source.path()]),
            SnapshotFile::default(),
        )?;
    }

    // a clean check, which also warms the cache with the index and snapshot files
    let opts = CheckOptions::default().read_data(true);
    open_local(repo_dir.path(), cache_dir.path())?
        .check(opts)?
        .is_ok()?;

    // flip one byte of the repository's file; the cached copy stays intact
    let dir = repo_dir.path().join(subdir);
    let file = std::fs::read_dir(&dir)?
        .map(|entry| entry.unwrap().path())
        .find(|path| path.is_file())
        .expect("a file in the repository");
    let mut bytes = std::fs::read(&file)?;
    let middle = bytes.len() / 2;
    bytes[middle] ^= 0x01;
    std::fs::write(&file, bytes)?;

    // check must compare the cache with the repository, not with itself
    let results = open_local(repo_dir.path(), cache_dir.path())?.check(opts)?;
    assert!(
        results.is_ok().is_err(),
        "check with a warm cache passed a corrupt {subdir} file: {results:?}"
    );
    Ok(())
}

/// All pack files under a local repository's `data/`.
fn pack_files(repo_dir: &std::path::Path) -> std::collections::BTreeSet<std::path::PathBuf> {
    let mut out = std::collections::BTreeSet::new();
    for sub in std::fs::read_dir(repo_dir.join("data")).unwrap() {
        for f in std::fs::read_dir(sub.unwrap().path()).unwrap() {
            _ = out.insert(f.unwrap().path());
        }
    }
    out
}

#[test]
fn verify_snapshot_checks_one_snapshot_and_only_its_packs() -> Result<()> {
    use rustic_core::{
        BackupOptions, ConfigOptions, Credentials, KeyOptions, PathList, Repository,
        RepositoryBackends, RepositoryOptions, repofile::SnapshotFile,
    };
    use std::sync::Arc;

    let repo_dir = tempdir()?;
    let source = tempdir()?;
    let open = || -> Result<Repository<rustic_core::OpenStatus>> {
        let be = rustic_backend::LocalBackend::new(repo_dir.path().to_str().unwrap(), None)?;
        let be = RepositoryBackends::new(Arc::new(be), None);
        let options = RepositoryOptions::default().no_cache(true);
        Ok(Repository::new(&options, &be)?.open(&Credentials::password("test"))?)
    };
    {
        let be = rustic_backend::LocalBackend::new(repo_dir.path().to_str().unwrap(), None)?;
        let be = RepositoryBackends::new(Arc::new(be), None);
        _ = Repository::new(&RepositoryOptions::default().no_cache(true), &be)?.init(
            &Credentials::password("test"),
            &KeyOptions::default(),
            &ConfigOptions::default(),
        )?;
    }
    let backup = || -> Result<SnapshotFile> {
        let repo = open()?.to_indexed_ids()?;
        Ok(repo.backup(
            &BackupOptions::default().no_scan(true),
            &PathList::from_iter([source.path()]),
            SnapshotFile::default(),
        )?)
    };

    std::fs::write(source.path().join("one"), vec![7; 10_000])?;
    let first = backup()?;
    let before = pack_files(repo_dir.path());
    std::fs::create_dir(source.path().join("sub"))?;
    std::fs::write(
        source.path().join("sub/two"),
        (0..30_000u32)
            .map(|i| (i * 31 % 251) as u8)
            .collect::<Vec<_>>(),
    )?;
    let second = backup()?;
    let new: Vec<_> = pack_files(repo_dir.path())
        .difference(&before)
        .cloned()
        .collect();
    assert!(!new.is_empty(), "the second backup wrote no pack");

    // (both verify, in both modes)
    for read_data in [false, true] {
        for snap in [&first, &second] {
            let v = open()?.verify_snapshot(snap.tree, read_data)?;
            assert!(v.problems.is_empty() && v.problem_count == 0, "{v:?}");
            assert!(
                v.trees >= 1 && v.packs >= 1 && v.pack_bytes > 0 && v.read_data == read_data,
                "{v:?}"
            );
        }
    }
    let v = open()?.verify_snapshot(second.tree, false)?;
    assert!(v.trees >= 2, "the subdirectory's tree was walked: {v:?}");

    // (the second backup's packs gone: it fails, naming them; the first, which doesn't use them, still verifies)
    for p in &new {
        std::fs::remove_file(p)?;
    }
    for read_data in [false, true] {
        let v = open()?.verify_snapshot(second.tree, read_data)?;
        assert!(v.problem_count > 0, "{v:?}");
        let v = open()?.verify_snapshot(first.tree, read_data)?;
        assert!(
            v.problems.is_empty(),
            "another snapshot's missing pack failed this one: {v:?}"
        );
    }

    // (a byte flipped in each of the first's packs, same size: a full verify fails)
    for p in pack_files(repo_dir.path()) {
        let mut bytes = std::fs::read(&p)?;
        let middle = bytes.len() / 2;
        bytes[middle] ^= 0x01;
        std::fs::write(&p, bytes)?;
    }
    let v = open()?.verify_snapshot(first.tree, true)?;
    assert!(
        v.problem_count > 0,
        "a corrupt pack passed a full verify: {v:?}"
    );
    Ok(())
}

/// The files directly in a local repository's `dir` (index/ is flat) or in its fan-out subdirectories (data/).
fn files_in(
    repo_dir: &std::path::Path,
    dir: &str,
) -> std::collections::BTreeSet<std::path::PathBuf> {
    let mut out = std::collections::BTreeSet::new();
    for e in std::fs::read_dir(repo_dir.join(dir)).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            for f in std::fs::read_dir(&p).unwrap() {
                _ = out.insert(f.unwrap().path());
            }
        } else {
            _ = out.insert(p);
        }
    }
    out
}

#[test]
fn an_only_add_repair_indexes_unindexed_packs_and_never_rewrites_or_deletes_an_index_file()
-> Result<()> {
    use rustic_core::{
        BackupOptions, ConfigOptions, Credentials, KeyOptions, PathList, RepairIndexOptions,
        Repository, RepositoryBackends, RepositoryOptions, repofile::SnapshotFile,
    };
    use std::sync::Arc;

    let repo_dir = tempdir()?;
    let source = tempdir()?;
    let open = || -> Result<Repository<rustic_core::OpenStatus>> {
        let be = rustic_backend::LocalBackend::new(repo_dir.path().to_str().unwrap(), None)?;
        let be = RepositoryBackends::new(Arc::new(be), None);
        Ok(
            Repository::new(&RepositoryOptions::default().no_cache(true), &be)?
                .open(&Credentials::password("test"))?,
        )
    };
    {
        let be = rustic_backend::LocalBackend::new(repo_dir.path().to_str().unwrap(), None)?;
        let be = RepositoryBackends::new(Arc::new(be), None);
        _ = Repository::new(&RepositoryOptions::default().no_cache(true), &be)?.init(
            &Credentials::password("test"),
            &KeyOptions::default(),
            &ConfigOptions::default(),
        )?;
    }
    let backup = || -> Result<SnapshotFile> {
        Ok(open()?.to_indexed_ids()?.backup(
            &BackupOptions::default().no_scan(true),
            &PathList::from_iter([source.path()]),
            SnapshotFile::default(),
        )?)
    };
    // (a first backup, kept as it is; then a second whose index file is removed, as an interrupted push leaves its
    //  packs with no index; then one of the first backup's packs is removed, so the first index names a missing pack)
    std::fs::write(source.path().join("one"), vec![7; 10_000])?;
    let _ = backup()?;
    let index1 = files_in(repo_dir.path(), "index");
    let packs1 = files_in(repo_dir.path(), "data");
    std::fs::write(
        source.path().join("two"),
        (0..30_000u32)
            .map(|i| (i * 31 % 251) as u8)
            .collect::<Vec<_>>(),
    )?;
    let second = backup()?;
    for f in files_in(repo_dir.path(), "index").difference(&index1) {
        std::fs::remove_file(f)?;
    }
    let unindexed: Vec<_> = files_in(repo_dir.path(), "data")
        .difference(&packs1)
        .cloned()
        .collect();
    assert!(!unindexed.is_empty(), "the second backup wrote no pack");
    std::fs::remove_file(packs1.iter().next().unwrap())?;
    let before: Vec<_> = index1
        .iter()
        .map(|p| (p.clone(), std::fs::read(p).unwrap()))
        .collect();

    open()?.repair_index(&RepairIndexOptions::default().only_add(true), false)?;

    // (every index file there before is still there, byte for byte: none rewritten, none deleted)
    for (p, bytes) in &before {
        assert_eq!(
            &std::fs::read(p)?,
            bytes,
            "{} was rewritten or removed",
            p.display()
        );
    }
    // (one new index file, which names the unindexed packs: the second backup's blobs are found again)
    let added: Vec<_> = files_in(repo_dir.path(), "index")
        .difference(&index1)
        .cloned()
        .collect();
    assert_eq!(added.len(), 1, "only-add wrote {} index files", added.len());
    let v = open()?.verify_snapshot(second.tree, false)?;
    assert!(
        !v.problems.iter().any(|p| p.contains("not in the index")),
        "a blob of the unindexed packs is still unindexed: {v:?}"
    );
    // (its only problem is the pack removed on purpose, still named by the untouched first index)
    assert!(v.problems.iter().all(|p| p.contains("is missing")), "{v:?}");
    Ok(())
}
