//! `sb cloud`'s tree edits: the three-way merge (`merge3_trees`), path edits (`edit_tree_paths`) and tree diffs
//! (`diff_trees`), on real backups of small directories.
//!
//! A spec lists a directory's entries: `path=content` is a file, `path=content!x` an executable one, `path=content@N`
//! one whose mtime is N seconds later than the others, and `path/` an empty directory. Each tree is a backup of such a
//! directory, as `v/`; results are read back file by file, so a node that can't be reached or a duplicate name fails.

use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
    time::{Duration, SystemTime},
};

use anyhow::{Context, Result, bail};
use pretty_assertions::assert_eq;
use rstest::rstest;
use tempfile::tempdir;

use rustic_core::{
    BackupOptions, IndexedFullStatus, IndexedIdsStatus, LsOptions, MergeConflict, ParentOptions,
    PathEdit, PathList, Repository, TreeChange,
    repofile::{Metadata, Node, NodeType, SnapshotFile},
};

use super::{RepoOpen, set_up_repo};

type Ids = Repository<IndexedIdsStatus>;
type Full = Repository<IndexedFullStatus>;
type TreeId = rustic_core::TreeId;

const T0: u64 = 1_700_000_000;

fn write(dir: &Path, spec: &[&str]) -> Result<()> {
    for e in spec {
        if let Some(d) = e.strip_suffix('/') {
            fs::create_dir_all(dir.join(d))?;
            continue;
        }
        let (p, c) = e.split_once('=').expect("path=content");
        let (c, x) = c.strip_suffix("!x").map_or((c, false), |c| (c, true));
        let (c, dt) = c
            .rsplit_once('@')
            .map_or((c, 0), |(c, n)| (c, n.parse().expect("@seconds")));
        let f = dir.join(p);
        fs::create_dir_all(f.parent().expect("a parent"))?;
        fs::write(&f, c)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(
                &f,
                fs::Permissions::from_mode(if x { 0o755 } else { 0o644 }),
            )?;
        }
        let _ = x;
        fs::File::options()
            .write(true)
            .open(&f)?
            .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(T0 + dt))?;
    }
    Ok(())
}

/// A backup of `spec` (as `v/`); returns its root tree.
fn tree(repo: &Ids, spec: &[&str]) -> Result<TreeId> {
    let dir = tempdir()?;
    write(dir.path(), spec)?;
    let opts = BackupOptions::default()
        .as_path(PathBuf::from("v"))
        .parent_opts(ParentOptions::default().force(true));
    let snap = repo.backup(
        &opts,
        &PathList::from_iter([dir.path().to_path_buf()]),
        SnapshotFile::default(),
    )?;
    Ok(snap.tree)
}

fn root(tree: TreeId) -> Node {
    let mut n = Node::new_node(OsStr::new(""), NodeType::Dir, Metadata::default());
    n.subtree = Some(tree);
    n
}

/// Every file (with its content) and empty directory below `v/`; fails on a duplicate name or a name with a `/`.
fn read(repo: &Full, tree: TreeId) -> Result<BTreeMap<String, String>> {
    let items: Vec<(PathBuf, Node)> = repo
        .ls(&root(tree), &LsOptions::default())?
        .collect::<Result<_, _>>()?;
    let mut out = BTreeMap::new();
    for (p, n) in &items {
        if n.name().to_string_lossy().contains('/') {
            bail!("a node named {} (with a /)", n.name().to_string_lossy());
        }
        let Ok(rel) = p.strip_prefix("v") else {
            bail!("a path outside v/: {}", p.display())
        };
        if rel.as_os_str().is_empty() {
            continue;
        }
        let key = slash(rel);
        let (key, val) = if n.is_dir() {
            if items.iter().any(|(q, _)| q != p && q.starts_with(p)) {
                continue;
            }
            (format!("{key}/"), String::new())
        } else {
            let mut buf = Vec::new();
            repo.dump(n, &mut buf)?;
            let mut v = String::from_utf8(buf)?;
            if n.meta.mode.is_some_and(|m| m & 0o111 != 0) {
                v.push_str("!x");
            }
            (key, v)
        };
        if out.insert(key.clone(), val).is_some() {
            bail!("{key} twice");
        }
    }
    Ok(out)
}

fn want(spec: &[&str]) -> BTreeMap<String, String> {
    spec.iter()
        .map(|e| {
            if e.ends_with('/') {
                ((*e).to_string(), String::new())
            } else {
                let (p, c) = e.split_once('=').expect("path=content");
                (p.to_string(), c.to_string())
            }
        })
        .collect()
}

/// Three backups, then the merge (also as a dry run, which must agree and save nothing).
fn merge3(
    repo: RepoOpen,
    b: &[&str],
    o: &[&str],
    t: &[&str],
) -> Result<(BTreeMap<String, String>, Vec<MergeConflict>)> {
    let ids = repo.to_indexed_ids()?;
    let (b, o, t) = (tree(&ids, b)?, tree(&ids, o)?, tree(&ids, t)?);
    let repo = ids.to_indexed()?;
    let (dry, dry_c) = repo.merge3_trees(Some(b), o, t, ".copy", true)?;
    let (id, c) = repo.merge3_trees(Some(b), o, t, ".copy", false)?;
    assert_eq!(dry, id, "the dry run computes the same tree");
    assert_eq!(
        format!("{dry_c:?}"),
        format!("{c:?}"),
        "the dry run reports the same conflicts"
    );
    let repo = repo.to_indexed()?;
    Ok((read(&repo, id)?, c))
}

fn both(c: &[MergeConflict]) -> Vec<(String, String)> {
    c.iter()
        .filter_map(|c| match c {
            MergeConflict::BothChanged { path, ours_at } => Some((s(path), s(ours_at))),
            _ => None,
        })
        .collect()
}

fn renamed(c: &[MergeConflict]) -> Vec<(String, String)> {
    c.iter()
        .filter_map(|c| match c {
            MergeConflict::Renamed { from, to, .. } => Some((s(from), s(to))),
            _ => None,
        })
        .collect()
}

fn s(p: &Path) -> String {
    slash(p.strip_prefix("v").unwrap_or(p))
}

/// A path as the tree stores it, names joined by `/` whatever the platform's separator (Windows writes `\`).
fn slash(p: &Path) -> String {
    p.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

// ---- the plain rules

#[rstest]
fn merge_changes_to_different_files(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "b=B"],
        &["a=A2", "b=B"],
        &["a=A", "b=B2", "c=C"],
    )?;
    assert_eq!(r, want(&["a=A2", "b=B2", "c=C"]));
    assert!(c.is_empty(), "{c:?}");
    Ok(())
}

#[rstest]
fn merge_both_changed_keeps_both(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(set_up_repo?, &["a=A"], &["a=O"], &["a=T"])?;
    assert_eq!(r, want(&["a=T", "a.copy=O"]));
    assert_eq!(both(&c), [("a".into(), "a.copy".into())]);
    Ok(())
}

#[rstest]
fn merge_deleted_vs_changed_keeps_the_change(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(set_up_repo?, &["a=A", "z=Z"], &["z=Z"], &["a=T", "z=Z"])?;
    assert_eq!(r, want(&["a=T", "z=Z"]));
    assert!(
        matches!(
            c.as_slice(),
            [MergeConflict::DeletedVsChanged { kept: "theirs", .. }]
        ),
        "{c:?}"
    );
    let (r, _) = merge3(
        set_up_repo_again()?,
        &["a=A", "z=Z"],
        &["a=O", "z=Z"],
        &["z=Z"],
    )?;
    assert_eq!(r, want(&["a=O", "z=Z"]));
    Ok(())
}

fn set_up_repo_again() -> Result<RepoOpen> {
    set_up_repo()
}

// ---- renames (Codex round 1, items 2, 3, 6, 7)

#[rstest]
fn merge_follows_a_rename_with_the_other_sides_edit(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "k=K"],
        &["b=A", "k=K"],
        &["a=T", "k=K"],
    )?;
    assert_eq!(r, want(&["b=T", "k=K"]));
    assert_eq!(renamed(&c), [("a".into(), "b".into())]);
    Ok(())
}

#[rstest]
fn merge_follows_a_rename_across_directories(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["d/a=A", "k=K"],
        &["e/b=A", "k=K"],
        &["d/a=T", "k=K"],
    )?;
    assert_eq!(r, want(&["e/b=T", "k=K"]));
    assert_eq!(renamed(&c), [("d/a".into(), "e/b".into())]);
    Ok(())
}

#[rstest]
fn merge_rename_onto_a_path_the_other_side_created_keeps_everything(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 2: base a=A, ours b=A, theirs a=T and b=B)
    let (r, _) = merge3(set_up_repo?, &["a=A"], &["b=A"], &["a=T", "b=B"])?;
    assert_eq!(r, want(&["a=T", "b=B", "b.copy=A"]));
    Ok(())
}

#[rstest]
fn merge_two_renames_onto_one_path_keep_both(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "b=B"],
        &["c=A", "b=B"],
        &["a=A", "c=B"],
    )?;
    assert_eq!(r, want(&["c=B", "c.copy=A"]));
    assert_eq!(both(&c), [("c".into(), "c.copy".into())]);
    Ok(())
}

#[rstest]
fn merge_a_swap_is_not_a_rename(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 3)
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "b=B"],
        &["a=B", "b=A"],
        &["a=A", "b=B"],
    )?;
    assert_eq!(r, want(&["a=B", "b=A"]));
    assert!(c.is_empty(), "{c:?}");
    Ok(())
}

#[rstest]
fn merge_a_copy_with_a_replacement_is_not_a_rename(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 3: base a=A, ours a=B and b=A)
    let (r, c) = merge3(set_up_repo?, &["a=A"], &["a=B", "b=A"], &["a=A"])?;
    assert_eq!(r, want(&["a=B", "b=A"]));
    assert!(c.is_empty(), "{c:?}");
    Ok(())
}

#[rstest]
fn merge_rename_out_of_a_removed_directory_leaves_no_empty_directory(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 6)
    let (r, _) = merge3(
        set_up_repo?,
        &["d/a=A", "k=K"],
        &["b=A", "k=K"],
        &["d/a=A", "k=K"],
    )?;
    assert_eq!(r, want(&["b=A", "k=K"]));
    Ok(())
}

#[rstest]
fn merge_rename_of_a_file_the_other_side_deleted_keeps_the_renamed_file(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 6)
    let (r, _) = merge3(set_up_repo?, &["a=A", "z=Z"], &["b=A", "z=Z"], &["z=Z"])?;
    assert_eq!(r, want(&["b=A", "z=Z"]));
    Ok(())
}

#[rstest]
fn merge_rename_with_an_unchanged_copy_loses_nothing(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 7) Uniqueness is among the files that side removed and added: `keep`, unchanged, isn't a candidate, as in
    // git's rename detection. Ours moved a to b, so theirs' edit of a follows it; every version is still in the tree.
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "keep=A"],
        &["b=A", "keep=A"],
        &["a=T", "keep=A"],
    )?;
    assert_eq!(r, want(&["b=T", "keep=A"]));
    assert_eq!(renamed(&c), [("a".into(), "b".into())]);
    Ok(())
}

#[rstest]
fn merge_ambiguous_renames_are_not_followed(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (two removed files with the same content: no rename; theirs' edit stays at its path)
    let (r, c) = merge3(set_up_repo?, &["a=A", "b=A"], &["c=A"], &["a=T", "b=A"])?;
    assert_eq!(r, want(&["a=T", "c=A"]));
    assert!(renamed(&c).is_empty(), "{c:?}");
    Ok(())
}

// ---- conflict names (item 4)

#[rstest]
fn merge_conflict_copy_names_never_collide(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "a.copy=C"],
        &["a=O", "a.copy=C"],
        &["a=T", "a.copy=C"],
    )?;
    let [(path, ours_at)] = both(&c).try_into().expect("one conflict");
    assert_eq!(path, "a");
    assert_ne!(ours_at, "a.copy");
    assert_eq!(r.get(&ours_at).map(String::as_str), Some("O"));
    assert_eq!(r.len(), 3, "{r:?}");
    assert_eq!(r["a"], "T");
    assert_eq!(r["a.copy"], "C");
    Ok(())
}

#[rstest]
fn merge_refuses_a_suffix_that_isnt_a_name(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let (b, o, t) = (
        tree(&ids, &["a=A"])?,
        tree(&ids, &["a=O"])?,
        tree(&ids, &["a=T"])?,
    );
    let repo = ids.to_indexed()?;
    for bad in ["", "/copy", "x/y", "a\0b"] {
        assert!(
            repo.merge3_trees(Some(b), o, t, bad, true).is_err(),
            "suffix {bad:?}"
        );
    }
    Ok(())
}

// ---- files and directories at one name (items 5, 8, 9)

#[rstest]
fn merge_rename_into_a_path_that_became_a_file_keeps_both(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 5: base a=A, ours d/b=A, theirs a=T and the file d=D)
    let (r, c) = merge3(set_up_repo?, &["a=A"], &["d/b=A"], &["a=T", "d=D"])?;
    assert_eq!(r, want(&["d=D", "d.copy/b=T"]));
    assert_eq!(both(&c), [("d".into(), "d.copy".into())]);
    assert_eq!(renamed(&c), [("a".into(), "d.copy/b".into())]);
    Ok(())
}

#[rstest]
fn merge_file_vs_directory_keeps_both(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (theirs keeps the name; ours' version moves to the copy)
    let (r, _) = merge3(set_up_repo?, &["k=K"], &["d=O", "k=K"], &["d/a=T", "k=K"])?;
    assert_eq!(r, want(&["d/a=T", "d.copy=O", "k=K"]));
    let (r, _) = merge3(
        set_up_repo_again()?,
        &["k=K"],
        &["d/a=O", "k=K"],
        &["d=T", "k=K"],
    )?;
    assert_eq!(r, want(&["d=T", "d.copy/a=O", "k=K"]));
    Ok(())
}

#[rstest]
fn merge_edit_under_a_directory_the_other_side_replaced_keeps_both(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let (r, _) = merge3(set_up_repo?, &["d/a=A"], &["d/a=O"], &["d=T"])?;
    assert_eq!(r, want(&["d=T", "d.copy/a=O"]));
    Ok(())
}

// (executable bits are Unix permissions: Windows records none)
#[cfg(unix)]
#[rstest]
fn merge_mode_change_is_kept_with_or_without_other_edits(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 9)
    let (r, _) = merge3(
        set_up_repo?,
        &["a=A", "b=B"],
        &["a=A!x", "b=B"],
        &["a=A", "b=B2"],
    )?;
    assert_eq!(r, want(&["a=A!x", "b=B2"]));
    let (r, _) = merge3(
        set_up_repo_again()?,
        &["a=A", "b=B"],
        &["a=A!x", "b=B"],
        &["a=A", "b=B"],
    )?;
    assert_eq!(r, want(&["a=A!x", "b=B"]));
    Ok(())
}

#[rstest]
fn merge_a_touched_file_is_not_a_change(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 9: only d/a's mtime changed on ours, while theirs replaced d with a file)
    let (r, c) = merge3(set_up_repo?, &["d/a=A"], &["d/a=A@5"], &["d=D"])?;
    assert_eq!(r, want(&["d=D"]));
    assert!(c.is_empty(), "{c:?}");
    Ok(())
}

#[rstest]
fn merge_keeps_empty_directories(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, _) = merge3(set_up_repo?, &["k=K"], &["e/", "k=K"], &["k=K", "f/"])?;
    assert_eq!(r, want(&["e/", "f/", "k=K"]));
    let (r, _) = merge3(set_up_repo_again()?, &["e/"], &["e/x=X"], &["e/"])?;
    assert_eq!(r, want(&["e/x=X"]));
    Ok(())
}

// ---- merges of edited trees (unchanged subtrees keep their ids, so the shortcuts run)

#[rstest]
fn merge_of_edited_trees_follows_renames_and_shortcuts(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["d/a=A", "same/x=X", "k=K"])?;
    let edits = tree(&ids, &["T=T"])?;
    let repo = ids.to_indexed()?;
    let a = repo.node_from_path(src, Path::new("v/d/a"))?;
    let t = repo.node_from_path(edits, Path::new("v/T"))?;
    let ours = repo.edit_tree_paths(src, &[e("v/d/a", None), e("v/b", Some(a))])?;
    let theirs = repo.edit_tree_paths(src, &[e("v/d/a", Some(t))])?;
    let repo = repo.to_indexed()?;
    let (id, c) = repo.merge3_trees(Some(src), ours, theirs, ".copy", false)?;
    let repo = repo.to_indexed()?;
    // (ours left an empty d/ behind, which stays)
    assert_eq!(read(&repo, id)?, want(&["b=T", "d/", "k=K", "same/x=X"]));
    assert_eq!(renamed(&c), [("d/a".into(), "b".into())]);
    // (one side unchanged: the merge is the other side, exactly)
    assert_eq!(
        repo.merge3_trees(Some(src), src, theirs, ".copy", true)?.0,
        theirs
    );
    assert_eq!(
        repo.merge3_trees(Some(src), ours, src, ".copy", true)?.0,
        ours
    );
    Ok(())
}

#[rstest]
fn merge_dry_run_saves_nothing(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let (b, o, t) = (
        tree(&ids, &["a=A"])?,
        tree(&ids, &["a=O"])?,
        tree(&ids, &["a=T"])?,
    );
    let repo = ids.to_indexed()?;
    let (id, _) = repo.merge3_trees(Some(b), o, t, ".copy", true)?;
    let repo = repo.to_indexed()?;
    assert!(
        read(&repo, id).is_err(),
        "a dry run's tree isn't in the repository"
    );
    let (id2, _) = repo.merge3_trees(Some(b), o, t, ".copy", false)?;
    assert_eq!(id, id2);
    let repo = repo.to_indexed()?;
    assert_eq!(read(&repo, id)?, want(&["a=T", "a.copy=O"]));
    Ok(())
}

// ---- diffs (items 3, 8)

fn diff(repo: RepoOpen, a: &[&str], b: &[&str]) -> Result<Vec<String>> {
    let ids = repo.to_indexed_ids()?;
    let (a, b) = (tree(&ids, a)?, tree(&ids, b)?);
    let repo = ids.to_indexed()?;
    Ok(repo
        .diff_trees(Some(a), b)?
        .iter()
        .map(|c| match c {
            TreeChange::Added(p) => format!("+{}", s(p)),
            TreeChange::Removed(p) => format!("-{}", s(p)),
            TreeChange::Modified(p) => format!("M{}", s(p)),
            TreeChange::Renamed { from, to } => format!("R{}>{}", s(from), s(to)),
        })
        .collect())
}

#[rstest]
fn diff_sees_both_sides_of_a_file_directory_change(set_up_repo: Result<RepoOpen>) -> Result<()> {
    assert_eq!(diff(set_up_repo?, &["d/a=A"], &["d=D"])?, ["+d", "-d/a"]);
    assert_eq!(
        diff(set_up_repo_again()?, &["d=D"], &["d/a=A"])?,
        ["-d", "+d/a"]
    );
    assert_eq!(
        diff(set_up_repo_again()?, &["d/a=A"], &["b=A", "d=D"])?,
        ["Rd/a>b", "+d"]
    );
    Ok(())
}

#[rstest]
fn diff_of_a_copy_with_a_replacement(set_up_repo: Result<RepoOpen>) -> Result<()> {
    assert_eq!(diff(set_up_repo?, &["a=A"], &["a=B", "b=A"])?, ["Ma", "+b"]);
    assert_eq!(
        diff(set_up_repo_again()?, &["a=A", "b=B"], &["a=B", "b=A"])?,
        ["Ma", "Mb"]
    );
    Ok(())
}

// ---- path edits (items 10, 11)

fn e(p: &str, node: Option<Node>) -> PathEdit {
    PathEdit {
        path: PathBuf::from(p),
        node,
    }
}

#[rstest]
fn edit_paths_add_replace_remove(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["d/a=A", "k=K"])?;
    let more = tree(&ids, &["n=N"])?;
    let repo = ids.to_indexed()?;
    let n = repo.node_from_path(more, Path::new("v/n"))?;
    let t = repo.edit_tree_paths(
        src,
        &[
            e("v/d/new", Some(n.clone())),
            e("v/k", Some(n.clone())),
            e("v/d/a", None),
        ],
    )?;
    let repo = repo.to_indexed()?;
    assert_eq!(read(&repo, t)?, want(&["d/new=N", "k=N"]));
    assert!(
        repo.edit_tree_paths(src, &[e("v/missing/x", Some(n))])
            .is_err(),
        "a parent that isn't there"
    );
    Ok(())
}

#[rstest]
fn edit_paths_refuses_overlapping_edits(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["d/a=A", "k=K"])?;
    let repo = ids.to_indexed()?;
    let k = repo.node_from_path(src, Path::new("v/k"))?;
    let d = repo.node_from_path(src, Path::new("v/d"))?;
    for edits in [
        vec![e("v/d", Some(k.clone())), e("v/d/a", Some(k.clone()))],
        vec![e("v/d", None), e("v/d/x", Some(k.clone()))],
        vec![e("v/n", Some(d)), e("v/n/x", Some(k.clone()))],
        vec![e("v/k", None), e("v/k", Some(k))],
    ] {
        assert!(
            repo.edit_tree_paths(src, &edits).is_err(),
            "{:?}",
            edits.iter().map(|e| &e.path).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[rstest]
fn edit_paths_refuses_unusable_nodes_and_absolute_paths(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["d/a=A", "k=K"])?;
    let repo = ids.to_indexed()?;
    let mut k = repo.node_from_path(src, Path::new("v/k"))?;
    assert!(
        repo.edit_tree_paths(src, &[e("/v/d/b", Some(k.clone()))])
            .is_err(),
        "an absolute path"
    );
    k.content = Some(vec![rustic_core::DataId::default()]);
    assert!(
        repo.edit_tree_paths(src, &[e("v/d/b", Some(k))]).is_err(),
        "a data blob the index doesn't have"
    );
    Ok(())
}

// ---- racy files (items 13, 14)

fn backup_racy(
    repo: &Ids,
    dir: &Path,
    parent: Option<&SnapshotFile>,
    racy: bool,
    reuse_hardlinks: bool,
) -> Result<SnapshotFile> {
    let mut parent = ParentOptions::default()
        .ignore_ctime(true)
        .parents(parent.map(|p| vec![p.id.to_string()]).unwrap_or_default());
    if racy {
        parent = parent.racy_since(Some(jiff::Timestamp::MIN));
    }
    let opts = BackupOptions::default()
        .as_path(PathBuf::from("v"))
        .parent_opts(parent)
        .reuse_hardlinks(reuse_hardlinks);
    Ok(repo.backup(
        &opts,
        &PathList::from_iter([dir.to_path_buf()]),
        SnapshotFile::default(),
    )?)
}

fn set_mtime(f: &Path, t: SystemTime) -> Result<()> {
    fs::File::options().write(true).open(f)?.set_modified(t)?;
    Ok(())
}

#[rstest]
fn hash_all_rereads_a_file_with_a_mtime_before_the_epoch(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let repo = set_up_repo?.to_indexed_ids()?;
    let dir = tempdir()?;
    let f = dir.path().join("a");
    let before_epoch = SystemTime::UNIX_EPOCH - Duration::from_secs(1);
    fs::write(&f, "AAAA")?;
    set_mtime(&f, before_epoch)?;
    let first = backup_racy(&repo, dir.path(), None, false, false)?;
    let repo = repo.drop_index().to_indexed_ids()?;
    fs::write(&f, "TTTT")?;
    set_mtime(&f, before_epoch)?;
    let snap = backup_racy(&repo, dir.path(), Some(&first), true, false)?;
    let summary = snap.summary.clone().expect("a summary");
    assert_eq!((summary.files_rehashed, summary.files_changed), (1, 1));
    let repo = repo.to_indexed()?;
    let mut buf = Vec::new();
    repo.dump(&repo.node_from_path(snap.tree, Path::new("v/a"))?, &mut buf)?;
    assert_eq!(buf, b"TTTT");
    Ok(())
}

#[cfg(unix)]
#[rstest]
fn hard_links_read_once_count_one_rehash(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?.to_indexed_ids()?;
    let dir = tempdir()?;
    let f = dir.path().join("a");
    fs::write(&f, "AAAA")?;
    fs::hard_link(&f, dir.path().join("b"))?;
    let first = backup_racy(&repo, dir.path(), None, false, true)?;
    let repo = repo.drop_index().to_indexed_ids()?;
    let snap = backup_racy(&repo, dir.path(), Some(&first), true, true)?;
    let summary = snap.summary.expect("a summary");
    assert_eq!((summary.files_rehashed, summary.files_unmodified), (1, 2));
    let snap = backup_racy(&repo, dir.path(), Some(&first), true, false)?;
    assert_eq!(
        snap.summary.expect("a summary").files_rehashed,
        2,
        "without reuse both are read"
    );
    Ok(())
}

// ---- more shapes

#[rstest]
fn merge_without_a_base_keeps_both_of_everything_that_differs(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let (o, t) = (
        tree(&ids, &["a=O", "k=K", "x=X"])?,
        tree(&ids, &["a=T", "k=K", "y=Y"])?,
    );
    let repo = ids.to_indexed()?;
    let (id, c) = repo.merge3_trees(None, o, t, ".copy", false)?;
    let repo = repo.to_indexed()?;
    assert_eq!(
        read(&repo, id)?,
        want(&["a=T", "a.copy=O", "k=K", "x=X", "y=Y"])
    );
    assert_eq!(both(&c), [("a".into(), "a.copy".into())]);
    Ok(())
}

#[rstest]
fn merge_one_file_renamed_two_ways_keeps_both(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, _) = merge3(
        set_up_repo?,
        &["a=A", "k=K"],
        &["b=A", "k=K"],
        &["c=A", "k=K"],
    )?;
    assert_eq!(r, want(&["b=A", "c=A", "k=K"]));
    Ok(())
}

#[rstest]
fn merge_theirs_rename_carries_our_edit(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let (r, c) = merge3(
        set_up_repo?,
        &["a=A", "k=K"],
        &["a=O", "k=K"],
        &["d/b=A", "k=K"],
    )?;
    assert_eq!(r, want(&["d/b=O", "k=K"]));
    assert!(
        matches!(c.as_slice(), [MergeConflict::Renamed { by: "theirs", .. }]),
        "{c:?}"
    );
    Ok(())
}

// ---- Codex round 2 (the final round's six items)

/// A backup of `dir` as it is now (as `v/`).
fn tree_of_dir(repo: &Ids, dir: &Path) -> Result<TreeId> {
    let opts = BackupOptions::default()
        .as_path(PathBuf::from("v"))
        .parent_opts(ParentOptions::default().force(true));
    Ok(repo
        .backup(
            &opts,
            &PathList::from_iter([dir.to_path_buf()]),
            SnapshotFile::default(),
        )?
        .tree)
}

/// Restore `tree` into a fresh directory; returns it (its `v/` holds the files).
fn restore(repo: &Full, tree: TreeId) -> Result<tempfile::TempDir> {
    use rustic_core::{LocalDestination, RestoreOptions};
    let target = tempdir()?;
    let ls = repo.ls(&root(tree), &LsOptions::default().recursive(true))?;
    let dest = LocalDestination::new(target.path().to_str().expect("utf-8"), true, false)?;
    let opts = RestoreOptions::default();
    let plan = repo.prepare_restore(&opts, ls.clone(), &dest, false)?;
    repo.restore(plan, &opts, ls, &dest)?;
    Ok(target)
}

#[cfg(unix)]
#[rstest]
fn merge_conflict_copies_of_hard_links_restore_as_their_own_files(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 1: one directory, its hard-linked a and b rewritten in place, so every backup records the same inode)
    let ids = set_up_repo?.to_indexed_ids()?;
    let dir = tempdir()?;
    let (a, b) = (dir.path().join("a"), dir.path().join("b"));
    fs::write(&a, "A")?;
    fs::hard_link(&a, &b)?;
    let base = tree_of_dir(&ids, dir.path())?;
    fs::write(&a, "O")?;
    let ours = tree_of_dir(&ids, dir.path())?;
    fs::write(&a, "T")?;
    let theirs = tree_of_dir(&ids, dir.path())?;
    let repo = ids.to_indexed()?;
    let (id, _) = repo.merge3_trees(Some(base), ours, theirs, ".copy", false)?;
    let repo = repo.to_indexed()?;
    assert_eq!(
        read(&repo, id)?,
        want(&["a=T", "a.copy=O", "b=T", "b.copy=O"])
    );
    let out = restore(&repo, id)?;
    let got: Vec<String> = ["a", "a.copy", "b", "b.copy"]
        .iter()
        .map(|n| fs::read_to_string(out.path().join("v").join(n)))
        .collect::<Result<_, _>>()?;
    assert_eq!(got, ["T", "O", "T", "O"]);
    Ok(())
}

#[rstest]
fn merge_followed_rename_keeps_the_renaming_sides_priority(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 2: ours renamed a to d, theirs edited a and made d a directory: theirs keeps d, the followed file moves)
    let (r, c) = merge3(set_up_repo?, &["a=A"], &["d=A"], &["a=T", "d/b=B"])?;
    assert_eq!(r, want(&["d/b=B", "d.copy=T"]));
    assert_eq!(renamed(&c), [("a".into(), "d.copy".into())]);
    // (reversed: theirs renamed a to d, ours edited a and made d a directory: the renamed file keeps d)
    let (r, c) = merge3(set_up_repo_again()?, &["a=A"], &["a=O", "d/b=B"], &["d=A"])?;
    assert_eq!(r, want(&["d=O", "d.copy/b=B"]));
    assert_eq!(renamed(&c), [("a".into(), "d".into())]);
    Ok(())
}

#[rstest]
fn merge_keeps_a_directory_both_sides_kept(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 3: each side deleted a different file of d; both kept d)
    let (r, c) = merge3(
        set_up_repo?,
        &["d/a=A", "d/b=B", "k=K"],
        &["d/b=B", "k=K"],
        &["d/a=A", "k=K"],
    )?;
    assert_eq!(r, want(&["d/", "k=K"]));
    assert!(c.is_empty(), "{c:?}");
    // (a side that deleted d itself: d goes)
    let (r, _) = merge3(
        set_up_repo_again()?,
        &["d/a=A", "k=K"],
        &["k=K"],
        &["d/a=A", "k=K"],
    )?;
    assert_eq!(r, want(&["k=K"]));
    Ok(())
}

#[cfg(unix)]
fn set_dir_mode(d: &Path, mode: u32) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(d, fs::Permissions::from_mode(mode))?;
    Ok(())
}

#[cfg(unix)]
fn dir_mode(repo: &Full, tree: TreeId, path: &str) -> Result<u32> {
    Ok(repo
        .node_from_path(tree, Path::new(path))?
        .meta
        .mode
        .unwrap_or(0)
        & 0o777)
}

#[cfg(unix)]
#[rstest]
fn merge_keeps_directory_modes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 4: ours changed d's mode, theirs edited d/a)
    let ids = set_up_repo?.to_indexed_ids()?;
    let mk = |spec: &[&str], mode: u32| -> Result<TreeId> {
        let dir = tempdir()?;
        write(dir.path(), spec)?;
        if dir.path().join("d").is_dir() {
            set_dir_mode(&dir.path().join("d"), mode)?;
        }
        tree_of_dir(&ids, dir.path())
    };
    let (b, o, t) = (
        mk(&["d/a=A"], 0o775)?,
        mk(&["d/a=A"], 0o700)?,
        mk(&["d/a=B"], 0o775)?,
    );
    // (a file/directory conflict: ours' directory d, mode 0700, moves to d.copy with its mode)
    let (b2, o2, t2) = (
        mk(&["k=K"], 0o775)?,
        mk(&["d/a=O", "k=K"], 0o700)?,
        mk(&["d=T", "k=K"], 0o775)?,
    );
    let repo = ids.to_indexed()?;
    let (id, _) = repo.merge3_trees(Some(b), o, t, ".copy", false)?;
    let (id2, _) = repo.merge3_trees(Some(b2), o2, t2, ".copy", false)?;
    let repo = repo.to_indexed()?;
    assert_eq!(read(&repo, id)?, want(&["d/a=B"]));
    assert_eq!(dir_mode(&repo, id, "v/d")?, 0o700);
    assert_eq!(read(&repo, id2)?, want(&["d=T", "d.copy/a=O", "k=K"]));
    assert_eq!(dir_mode(&repo, id2, "v/d.copy")?, 0o700);
    Ok(())
}

#[rstest]
fn edit_paths_refuses_a_nul_in_a_name(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (item 5)
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["d/a=A", "k=K"])?;
    let repo = ids.to_indexed()?;
    let k = repo.node_from_path(src, Path::new("v/k"))?;
    assert!(repo.edit_tree_paths(src, &[e("v/a\0b", Some(k))]).is_err());
    Ok(())
}

#[rstest]
fn edit_paths_refuses_a_file_whose_blobs_dont_make_its_size(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (item 6: a four-byte file replaced by a node of size four with no content)
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["k=KKKK", "s=SS"])?;
    let repo = ids.to_indexed()?;
    let k = repo.node_from_path(src, Path::new("v/k"))?;
    let s = repo.node_from_path(src, Path::new("v/s"))?;
    let mut none = k.clone();
    none.content = None;
    let mut empty = k.clone();
    empty.content = Some(Vec::new());
    let mut short = k.clone();
    short.content.clone_from(&s.content);
    for bad in [none, empty, short] {
        assert!(repo.edit_tree_paths(src, &[e("v/k", Some(bad))]).is_err());
    }
    assert!(
        repo.edit_tree_paths(src, &[e("v/k2", Some(k))]).is_ok(),
        "a consistent node"
    );
    Ok(())
}

// ---- Codex fix-check on items 1 and 4: the general cases, and property tests over random inputs

/// A small deterministic generator (no seed from the environment: every run checks the same cases).
struct Lcg(u64);
impl Lcg {
    fn idx(&mut self, n: usize) -> usize {
        usize::try_from(self.next(u64::try_from(n).expect("small"))).expect("small")
    }

    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

fn linked(n: &Node, inode: u64, links: u64) -> Node {
    let mut n = n.clone();
    n.meta.device_id = 1;
    n.meta.inode = inode;
    n.meta.links = links;
    n
}

/// Restore `tree` and check every file restores with the bytes the tree records for it.
fn restores_as_recorded(repo: &Full, tree: TreeId) -> Result<BTreeMap<String, String>> {
    let recorded = read(repo, tree)?;
    let out = restore(repo, tree)?;
    for (k, v) in &recorded {
        if k.ends_with('/') {
            continue;
        }
        let got = fs::read_to_string(out.path().join("v").join(k))?;
        assert_eq!(
            &got,
            v.trim_end_matches("!x"),
            "{k} restored with other bytes"
        );
    }
    Ok(recorded)
}

#[rstest]
fn merge_hard_link_groups_across_sides_restore_their_own_bytes(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    // (the fix-check's case: base a, b, c, z linked with A; ours rewrote b and c to O, keeping the recorded inode,
    //  while theirs kept that inode for a and z and wrote b and c to T)
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["k=K"])?;
    let pool = tree(&ids, &["A=A", "O=O", "T=T"])?;
    let repo = ids.to_indexed()?;
    let node = |c: &str| repo.node_from_path(pool, Path::new(&format!("v/{c}")));
    let (a, o, t) = (node("A")?, node("O")?, node("T")?);
    let mk = |files: &[(&str, &Node, u64, u64)]| {
        repo.edit_tree_paths(
            src,
            &files
                .iter()
                .map(|(p, n, i, l)| e(&format!("v/{p}"), Some(linked(n, *i, *l))))
                .collect::<Vec<_>>(),
        )
    };
    let base = mk(&[
        ("a", &a, 7, 4),
        ("b", &a, 7, 4),
        ("c", &a, 7, 4),
        ("z", &a, 7, 4),
    ])?;
    let ours = mk(&[
        ("a", &a, 8, 2),
        ("b", &o, 7, 2),
        ("c", &o, 7, 2),
        ("z", &a, 8, 2),
    ])?;
    let theirs = mk(&[
        ("a", &a, 7, 2),
        ("b", &t, 9, 2),
        ("c", &t, 9, 2),
        ("z", &a, 7, 2),
    ])?;
    let repo = repo.to_indexed()?;
    let (id, _) = repo.merge3_trees(Some(base), ours, theirs, ".copy", false)?;
    let repo = repo.to_indexed()?;
    let got = restores_as_recorded(&repo, id)?;
    assert_eq!(
        got,
        want(&["a=A", "b=T", "b.copy=O", "c=T", "c.copy=O", "k=K", "z=A"])
    );
    Ok(())
}

#[rstest]
fn merge_property_random_hard_link_groups(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (six files, five contents; on each side, a file shares an inode with the files of its content (a mapping that
    //  differs per side, so one inode names other bytes on another side) or has one of its own. The merge must be
    //  the three-way result, and every file must restore with its bytes.)
    const C: [&str; 5] = ["A", "B", "C", "O", "T"];
    let ids = set_up_repo?.to_indexed_ids()?;
    let src = tree(&ids, &["k=K"])?;
    let pool = tree(&ids, &["A=A", "B=B", "C=C", "O=O", "T=T"])?;
    let mut repo = ids.to_indexed()?;
    let pooled: Vec<Node> = C
        .iter()
        .map(|c| repo.node_from_path(pool, Path::new(&format!("v/{c}"))))
        .collect::<Result<_, _>>()?;
    let mut rng = Lcg(17);
    for case in 0..24 {
        let base_c: Vec<usize> = (0..6).map(|_| rng.idx(3)).collect();
        let side = |rng: &mut Lcg| -> Vec<usize> {
            base_c
                .iter()
                .map(|&c| if rng.next(2) == 0 { c } else { rng.idx(5) })
                .collect()
        };
        let (ours_c, theirs_c) = (side(&mut rng), side(&mut rng));
        let mut trees = Vec::new();
        for contents in [&base_c, &ours_c, &theirs_c] {
            let shift = rng.next(5);
            let edits: Vec<PathEdit> = contents
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let inode = if rng.next(3) == 0 {
                        10 + i as u64
                    } else {
                        (c as u64 + shift) % 5 + 1
                    };
                    e(&format!("v/f{i}"), Some(linked(&pooled[c], inode, 2)))
                })
                .collect();
            trees.push(repo.edit_tree_paths(src, &edits)?);
        }
        repo = repo.to_indexed()?;
        let (id, _) = repo.merge3_trees(Some(trees[0]), trees[1], trees[2], ".copy", false)?;
        repo = repo.to_indexed()?;
        let got = restores_as_recorded(&repo, id)?;
        let mut expect = vec!["k=K".to_string()];
        for i in 0..6 {
            let (b, o, t) = (base_c[i], ours_c[i], theirs_c[i]);
            if o == b || o == t {
                expect.push(format!("f{i}={}", C[t]));
            } else if t == b {
                expect.push(format!("f{i}={}", C[o]));
            } else {
                expect.push(format!("f{i}={}", C[t]));
                expect.push(format!("f{i}.copy={}", C[o]));
            }
        }
        assert_eq!(
            got,
            want(&expect.iter().map(String::as_str).collect::<Vec<_>>()),
            "case {case}"
        );
    }
    Ok(())
}

#[cfg(unix)]
#[rstest]
fn merge_independent_directory_modes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (the fix-check's case: ours changed d/p to 0700, theirs changed d/q to 0750)
    let ids = set_up_repo?.to_indexed_ids()?;
    let mk = |p: u32, q: u32| -> Result<TreeId> {
        let dir = tempdir()?;
        write(dir.path(), &["d/p/x=X", "d/q/y=Y"])?;
        set_dir_mode(&dir.path().join("d/p"), p)?;
        set_dir_mode(&dir.path().join("d/q"), q)?;
        tree_of_dir(&ids, dir.path())
    };
    let (b, o, t) = (mk(0o775, 0o775)?, mk(0o700, 0o775)?, mk(0o775, 0o750)?);
    let repo = ids.to_indexed()?;
    let (id, _) = repo.merge3_trees(Some(b), o, t, ".copy", false)?;
    let repo = repo.to_indexed()?;
    assert_eq!(
        (dir_mode(&repo, id, "v/d/p")?, dir_mode(&repo, id, "v/d/q")?),
        (0o700, 0o750)
    );
    assert_eq!(read(&repo, id)?, want(&["d/p/x=X", "d/q/y=Y"]));
    Ok(())
}

#[cfg(unix)]
#[rstest]
fn merge_property_random_directory_modes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (d and d/p0..d/p2, each with a random mode per side, sometimes with an edit inside: every directory's mode is
    //  the three-way result for that directory alone)
    const M: [u32; 4] = [0o700, 0o750, 0o755, 0o775];
    const DIRS: [&str; 4] = ["d", "d/p0", "d/p1", "d/p2"];
    let mut rng = Lcg(29);
    let mut repo_open = Some(set_up_repo?);
    for case in 0..10 {
        let ids = repo_open.take().expect("a repository").to_indexed_ids()?;
        let base_m: Vec<u32> = DIRS.iter().map(|_| M[rng.idx(4)]).collect();
        let side = |rng: &mut Lcg| -> Vec<u32> {
            base_m
                .iter()
                .map(|&m| if rng.next(2) == 0 { m } else { M[rng.idx(4)] })
                .collect()
        };
        let (ours_m, theirs_m) = (side(&mut rng), side(&mut rng));
        let edit = rng.idx(4);
        let mut trees = Vec::new();
        for (k, modes) in [&base_m, &ours_m, &theirs_m].into_iter().enumerate() {
            let dir = tempdir()?;
            let x = if k == 2 && edit < 3 {
                format!("d/p{edit}/x=EDIT")
            } else {
                "d/p0/x=X".to_string()
            };
            let mut spec = vec!["d/p0/x=X", "d/p1/x=X", "d/p2/x=X"];
            if k == 2 && edit < 3 {
                spec[edit] = &x;
            }
            write(dir.path(), &spec)?;
            for (d, m) in DIRS.iter().zip(modes.iter()).rev() {
                set_dir_mode(&dir.path().join(d), *m)?;
            }
            trees.push(tree_of_dir(&ids, dir.path())?);
            for d in DIRS {
                set_dir_mode(&dir.path().join(d), 0o755)?;
            }
        }
        let repo = ids.to_indexed()?;
        let (id, _) = repo.merge3_trees(Some(trees[0]), trees[1], trees[2], ".copy", false)?;
        let repo = repo.to_indexed()?;
        for (i, d) in DIRS.iter().enumerate() {
            let (b, o, t) = (base_m[i], ours_m[i], theirs_m[i]);
            let want_mode = if o == b {
                t
            } else if t == b {
                o
            } else {
                t
            };
            assert_eq!(
                dir_mode(&repo, id, &format!("v/{d}"))?,
                want_mode,
                "case {case}: {d} (base {b:o}, ours {o:o}, theirs {t:o})"
            );
        }
        repo_open = Some(repo.drop_index());
    }
    Ok(())
}

// ---- item 4, the ruling: a directory's mode is decided whatever happened to its contents

fn mode_conflicts(c: &[MergeConflict]) -> Vec<String> {
    c.iter()
        .filter_map(|c| match c {
            MergeConflict::ModeBothChanged { path } => Some(s(path)),
            _ => None,
        })
        .collect()
}

#[cfg(unix)]
#[rstest]
fn merge_directory_mode_survives_the_other_side_emptying_it(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let ids = set_up_repo?.to_indexed_ids()?;
    let mk = |spec: &[&str], mode: u32| -> Result<TreeId> {
        let dir = tempdir()?;
        write(dir.path(), spec)?;
        set_dir_mode(&dir.path().join("d"), mode)?;
        tree_of_dir(&ids, dir.path())
    };
    let b = mk(&["d/a=A", "k=K"], 0o775)?;
    // (ours changed d's mode; theirs emptied d)
    let (o1, t1) = (mk(&["d/a=A", "k=K"], 0o700)?, mk(&["d/", "k=K"], 0o775)?);
    // (both changed d's mode, differently; theirs also emptied it)
    let (o2, t2) = (mk(&["d/a=A", "k=K"], 0o700)?, mk(&["d/", "k=K"], 0o750)?);
    // (ours emptied d and changed its mode; theirs left d alone)
    let (o3, t3) = (mk(&["d/", "k=K"], 0o700)?, mk(&["d/a=A", "k=K"], 0o775)?);
    let repo = ids.to_indexed()?;
    let (id1, c1) = repo.merge3_trees(Some(b), o1, t1, ".copy", false)?;
    let (id2, c2) = repo.merge3_trees(Some(b), o2, t2, ".copy", false)?;
    let (id3, c3) = repo.merge3_trees(Some(b), o3, t3, ".copy", false)?;
    let repo = repo.to_indexed()?;
    assert_eq!(read(&repo, id1)?, want(&["d/", "k=K"]));
    assert_eq!(dir_mode(&repo, id1, "v/d")?, 0o700);
    assert!(c1.is_empty(), "{c1:?}");
    assert_eq!(read(&repo, id2)?, want(&["d/", "k=K"]));
    assert_eq!(dir_mode(&repo, id2, "v/d")?, 0o750, "both changed: theirs");
    assert_eq!(mode_conflicts(&c2), ["d"]);
    assert_eq!(read(&repo, id3)?, want(&["d/", "k=K"]));
    assert_eq!(dir_mode(&repo, id3, "v/d")?, 0o700);
    assert!(c3.is_empty(), "{c3:?}");
    Ok(())
}

#[cfg(unix)]
#[rstest]
fn merge_property_directory_modes_with_child_changes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (d and d/p0..d/p2: per side, each directory gets a random mode and a random change to its contents: kept,
    //  emptied, or a file added. No side deletes a directory, so each is in the result, with the three-way mode for
    //  that directory alone, and a reported conflict exactly when both sides changed it differently.)
    const M: [u32; 4] = [0o700, 0o750, 0o755, 0o775];
    const DIRS: [&str; 4] = ["d", "d/p0", "d/p1", "d/p2"];
    let mut rng = Lcg(43);
    let mut repo_open = Some(set_up_repo?);
    for case in 0..16 {
        let ids = repo_open.take().expect("a repository").to_indexed_ids()?;
        let base_m: Vec<u32> = DIRS.iter().map(|_| M[rng.idx(4)]).collect();
        let side_m = |rng: &mut Lcg| -> Vec<u32> {
            base_m
                .iter()
                .map(|&m| if rng.next(2) == 0 { m } else { M[rng.idx(4)] })
                .collect()
        };
        let (ours_m, theirs_m) = (side_m(&mut rng), side_m(&mut rng));
        let mut trees = Vec::new();
        for (k, modes) in [&base_m, &ours_m, &theirs_m].into_iter().enumerate() {
            let mut spec: Vec<String> = Vec::new();
            for i in 0..3 {
                // (0: keep x; 1: empty the directory; 2: keep x and add a file of this side)
                match if k == 0 { 0 } else { rng.next(3) } {
                    0 => spec.push(format!("d/p{i}/x=X")),
                    1 => spec.push(format!("d/p{i}/")),
                    _ => {
                        spec.push(format!("d/p{i}/x=X"));
                        spec.push(format!("d/p{i}/new{k}=N{k}"));
                    }
                }
            }
            let dir = tempdir()?;
            write(
                dir.path(),
                &spec.iter().map(String::as_str).collect::<Vec<_>>(),
            )?;
            for (d, m) in DIRS.iter().zip(modes.iter()).rev() {
                set_dir_mode(&dir.path().join(d), *m)?;
            }
            trees.push(tree_of_dir(&ids, dir.path())?);
            for d in DIRS {
                set_dir_mode(&dir.path().join(d), 0o755)?;
            }
        }
        let repo = ids.to_indexed()?;
        let (id, c) = repo.merge3_trees(Some(trees[0]), trees[1], trees[2], ".copy", false)?;
        let repo = repo.to_indexed()?;
        let mut want_conflicts = Vec::new();
        for (i, d) in DIRS.iter().enumerate() {
            let (b, o, t) = (base_m[i], ours_m[i], theirs_m[i]);
            let want_mode = if o == b {
                t
            } else if t == b {
                o
            } else {
                t
            };
            if o != b && t != b && o != t {
                want_conflicts.push((*d).to_string());
            }
            assert_eq!(
                dir_mode(&repo, id, &format!("v/{d}"))?,
                want_mode,
                "case {case}: {d} (base {b:o}, ours {o:o}, theirs {t:o})"
            );
        }
        let mut got = mode_conflicts(&c);
        got.sort();
        assert_eq!(got, want_conflicts, "case {case}");
        repo_open = Some(repo.drop_index());
    }
    Ok(())
}

#[rstest]
fn index_levels_open_from_exact_ids_and_answer_tree_questions_alike() -> Result<()> {
    use rustic_core::{
        ConfigOptions, Credentials, KeyOptions, RepositoryBackends, RepositoryOptions,
        repofile::MasterKey,
    };
    // (one in-memory repository, opened afresh at each level with the same key)
    let be = RepositoryBackends::new(
        std::sync::Arc::new(rustic_testing::backend::in_memory_backend::InMemoryBackend::new()),
        None,
    );
    let key = MasterKey::new();
    let open = || -> Result<_> {
        Ok(Repository::new(&RepositoryOptions::default(), &be)?
            .open(&Credentials::Masterkey(key.clone()))?)
    };
    let repo = Repository::new(&RepositoryOptions::default(), &be)?
        .init(
            &Credentials::Masterkey(key.clone()),
            &KeyOptions::default(),
            &ConfigOptions::default(),
        )?
        .to_indexed_ids()?;
    let a = tree(&repo, &["x=1", "d/y=2", "d/z=3"])?;
    let b = tree(&repo, &["x=1", "d/y=22", "w=4"])?;
    let ids = repo.list_index_ids()?;
    assert_ne!(ids.len(), 0);

    // (each level from exactly the index files: the diff, a tree question, is the same as with the full index)
    let full = open()?.to_indexed_from_ids(&ids).context("full")?;
    let paths = |c: Vec<TreeChange>| c.into_iter().map(|c| format!("{c:?}")).collect::<Vec<_>>();
    let want = paths(full.diff_trees(Some(a), b).context("full diff")?);
    assert_ne!(want.len(), 0);
    let trees = open()?.to_indexed_trees_from_ids(&ids).context("trees")?;
    assert_eq!(
        paths(trees.diff_trees(Some(a), b).context("trees diff")?),
        want
    );
    let listed = open()?.to_indexed_trees().context("listed")?;
    assert_eq!(
        paths(listed.diff_trees(Some(a), b).context("listed diff")?),
        want
    );
    let idsonly = open()?.to_indexed_ids_from_ids(&ids).context("ids")?;
    assert_eq!(paths(idsonly.diff_trees(Some(a), b)?), want);

    // (the ids level can back up: the same files again give a tree with the same contents)
    let again = tree(&idsonly, &["x=1", "d/y=2", "d/z=3"]).context("backup at the ids level")?;
    // (a repository's index doesn't take in what its own backup wrote: reopen to see the new tree)
    let reopened = open()?.to_indexed_trees()?;
    assert_eq!(
        paths(reopened.diff_trees(Some(a), again)?),
        Vec::<String>::new()
    );

    // (an id that names no index file is an error, not an empty index)
    let missing = "0".repeat(64);
    assert!(
        open()?
            .to_indexed_trees_from_ids(std::slice::from_ref(&missing))
            .is_err()
    );
    assert!(open()?.to_indexed_ids_from_ids(&[missing]).is_err());
    assert!(
        open()?
            .to_indexed_trees_from_ids(&["not hex".into()])
            .is_err()
    );
    Ok(())
}

#[rstest]
fn extension_objects_seal_and_open_with_their_own_key_only(
    set_up_repo: Result<RepoOpen>,
) -> Result<()> {
    let repo = set_up_repo?;
    let plain = br#"{"v":1,"packs":[],"blobs":[]}"#.repeat(50);
    let sealed = repo.seal_extension("locator", &plain)?;
    assert_ne!(&sealed[..], &plain[..]);
    assert_eq!(repo.open_extension("locator", &sealed, 1 << 20)?, plain);
    // (a flipped byte fails the MAC: an error, never other bytes)
    let mut bad = sealed.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 1;
    assert!(repo.open_extension("locator", &bad, 1 << 20).is_err());
    // (another context, or another repository's key, can't open it)
    assert!(repo.open_extension("other", &sealed, 1 << 20).is_err());
    let other = super::set_up_repo()?;
    assert!(other.open_extension("locator", &sealed, 1 << 20).is_err());
    // (a bound smaller than its contents is an error, not an allocation)
    assert!(repo.open_extension("locator", &sealed, 10).is_err());
    Ok(())
}

#[rstest]
fn extension_names_are_keyed_hashes(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    let id = [7u8; 32];
    let a = repo.extension_mac("locator", &id);
    // (deterministic for a repository and context)
    assert_eq!(a, repo.extension_mac("locator", &id));
    // (another context, another id, another repository's key: other names)
    assert_ne!(a, repo.extension_mac("other", &id));
    assert_ne!(a, repo.extension_mac("locator", &[8u8; 32]));
    let other = super::set_up_repo()?;
    assert_ne!(a, other.extension_mac("locator", &id));
    // (and not the id itself, nor its plain SHA-256)
    assert_ne!(&a[..], &id[..]);
    assert_ne!(&a[..], &<sha2::Sha256 as sha2::Digest>::digest(id)[..]);
    Ok(())
}

// ---- The seal_extension contract (the search index's phase-2 gate) ----
//
// A writer holding the key can seal any bytes with a valid MAC, so the MAC proves who wrote an object, not that it is
// safe to decompress: the decoder's own limits (a capped window, exactly one frame, output cut at the bound) are what
// protect a reader. `seal_extension_raw` seals arbitrary zstd bytes as such a writer could.

/// One zstd frame of `data` at `level`, with an explicit window log if given.
#[cfg(feature = "test-hooks")]
fn zstd_frame(data: &[u8], level: i32, window_log: Option<u32>) -> Vec<u8> {
    use std::io::Write as _;
    let mut e = zstd::stream::write::Encoder::new(Vec::new(), level).unwrap();
    if let Some(w) = window_log {
        e.window_log(w).unwrap();
    }
    e.write_all(data).unwrap();
    e.finish().unwrap()
}

/// A skippable frame of `n` zero bytes.
#[cfg(feature = "test-hooks")]
fn skippable_frame(n: usize) -> Vec<u8> {
    [&[0x50, 0x2A, 0x4D, 0x18][..], &(n as u32).to_le_bytes(), &vec![0; n]].concat()
}

/// Deterministic, poorly compressible bytes.
fn noise(n: usize, mut x: u64) -> Vec<u8> {
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

#[cfg(feature = "test-hooks")]
#[rstest]
fn seal_contract_1_mac_first(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (a 1 GiB bomb with one flipped bit: refused by the MAC, before any decompression)
    let repo = set_up_repo?;
    let bomb = {
        use std::io::Write as _;
        let mut e = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
        let zeros = vec![0u8; 64 << 20];
        for _ in 0..16 {
            e.write_all(&zeros).unwrap();
        }
        e.finish().unwrap()
    };
    let mut sealed = repo.seal_extension_raw("part", &bomb)?;
    let mid = sealed.len() / 2;
    sealed[mid] ^= 1;
    let t = std::time::Instant::now();
    let err = repo.open_extension("part", &sealed, 1 << 30).unwrap_err().to_string();
    assert!(!err.contains("Decompressing"), "{err}");
    assert!(t.elapsed() < Duration::from_secs(2));
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[rstest]
fn seal_contract_2_output_is_cut_at_the_bound(set_up_repo: Result<RepoOpen>) -> Result<()> {
    // (an authentic 1 GiB bomb opened with a 1 MiB bound: refused after about 1 MiB of output, quickly)
    let repo = set_up_repo?;
    let bomb = {
        use std::io::Write as _;
        let mut e = zstd::stream::write::Encoder::new(Vec::new(), 3).unwrap();
        let zeros = vec![0u8; 64 << 20];
        for _ in 0..16 {
            e.write_all(&zeros).unwrap();
        }
        e.finish().unwrap()
    };
    let sealed = repo.seal_extension_raw("part", &bomb)?;
    let t = std::time::Instant::now();
    assert!(repo.open_extension("part", &sealed, 1 << 20).is_err());
    assert!(t.elapsed() < Duration::from_secs(2), "{:?}", t.elapsed());
    // (and exactly at the bound is fine)
    let sealed = repo.seal_extension_raw("part", &zstd_frame(&vec![7u8; 1 << 20], 3, None))?;
    assert_eq!(repo.open_extension("part", &sealed, 1 << 20)?.len(), 1 << 20);
    assert!(repo.open_extension("part", &sealed, (1 << 20) - 1).is_err());
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[rstest]
fn seal_contract_3_window_is_capped(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    // (a frame that declares a 128 MiB window: refused, whatever it holds)
    let big = zstd_frame(&noise(4096, 3), 3, Some(27));
    // (check the frame really declares it: no single-segment flag, window descriptor exponent 27)
    assert_eq!(big[4] & 0x20, 0, "single-segment frames carry no window descriptor");
    assert_eq!(10 + u32::from(big[5] >> 3), 27);
    let sealed = repo.seal_extension_raw("part", &big)?;
    assert!(repo.open_extension("part", &sealed, 1 << 20).is_err(), "a 2^27 window");
    // (at the cap it opens)
    let ok = zstd_frame(&noise(4096, 3), 3, Some(rustic_core::EXTENSION_WINDOW_LOG_MAX));
    let sealed = repo.seal_extension_raw("part", &ok)?;
    assert_eq!(repo.open_extension("part", &sealed, 1 << 20)?, noise(4096, 3));
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[rstest]
fn seal_contract_4_exactly_one_frame(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    let frame = zstd_frame(b"the one frame", 3, None);
    let open = |z: &[u8]| repo.open_extension("part", &repo.seal_extension_raw("part", z).unwrap(), 1 << 20);
    assert_eq!(open(&frame)?, b"the one frame");
    let refused: &[(&str, Vec<u8>)] = &[
        ("two frames", [frame.clone(), zstd_frame(b"another", 3, None)].concat()),
        ("a leading skippable frame", [skippable_frame(8), frame.clone()].concat()),
        ("a trailing skippable frame", [frame.clone(), skippable_frame(8)].concat()),
        ("trailing garbage", [frame.clone(), b"not a frame".to_vec()].concat()),
        ("one trailing byte", [frame.clone(), vec![0]].concat()),
        ("a truncated frame", frame[..frame.len() - 1].to_vec()),
        ("no frame", Vec::new()),
        ("only a skippable frame", skippable_frame(8)),
    ];
    for (what, z) in refused {
        assert!(open(z).is_err(), "{what}");
    }
    // (a frame that needs a dictionary: none is ever loaded)
    let samples: Vec<String> = (0..2000)
        .map(|i| format!("record {i}: the quick brown fox jumps over the lazy dog {}", i * 7919 % 1000))
        .collect();
    let dict = zstd::dict::from_samples(&samples, 4096).unwrap();
    let mut c = zstd::bulk::Compressor::with_dictionary(3, &dict).unwrap();
    let with_dict = c.compress(b"record 12: the quick brown fox jumps over the lazy dog 33").unwrap();
    assert_ne!(with_dict[4] & 0x03, 0, "the frame names its dictionary (Dictionary_ID_flag)");
    assert!(open(&with_dict).is_err(), "a dictionary frame");
    Ok(())
}

#[rstest]
fn seal_contract_kinds_and_tamper_fuzz(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    // (an object of one kind never opens as another)
    let part = repo.seal_extension("search-part", b"a segment part")?;
    assert!(repo.open_extension("search-manifest", &part, 1 << 20).is_err());
    assert_eq!(repo.open_extension("search-part", &part, 1 << 20)?, b"a segment part");
    // (byte flips and truncations of an authentic object: an error, or the original bytes, never a panic)
    let plain = noise(5000, 9).repeat(4);
    let sealed = repo.seal_extension("search-part", &plain)?;
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    for _ in 0..2000 {
        let mut s = sealed.clone();
        match next(3) {
            0 => {
                let i = next(s.len());
                s[i] ^= 1 << next(8);
            }
            1 => s.truncate(next(s.len())),
            _ => s.push(next(256) as u8),
        }
        if let Ok(p) = repo.open_extension("search-part", &s, 1 << 20) {
            assert_eq!(p, plain);
        }
    }
    Ok(())
}

#[rstest]
fn seal_contract_round_trip_at_the_largest_object(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    // (and what seal_extension writes always opens: the largest search object, a 16 MiB manifest, of noise)
    let plain = noise(16 << 20, 5);
    let sealed = repo.seal_extension("manifest", &plain)?;
    assert_eq!(repo.open_extension("manifest", &sealed, 16 << 20)?, plain);
    Ok(())
}

#[cfg(feature = "test-hooks")]
#[rstest]
fn seal_contract_key_holder_fuzz(set_up_repo: Result<RepoOpen>) -> Result<()> {
    let repo = set_up_repo?;
    let plain = noise(5000, 9).repeat(4);
    let mut x = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    // (a writer with the key: mutated frames sealed authentically: bounded output, never a panic)
    let frame = zstd_frame(&plain, 3, None);
    for _ in 0..2000 {
        let mut z = frame.clone();
        for _ in 0..1 + next(4) {
            let i = next(z.len());
            z[i] = next(256) as u8;
        }
        let s = repo.seal_extension_raw("search-part", &z)?;
        if let Ok(p) = repo.open_extension("search-part", &s, 64 << 10) {
            assert!(p.len() <= 64 << 10);
        }
    }
    Ok(())
}

/// A repository under a fixed master key (for objects pinned as fixtures).
fn fixed_key_repo() -> Result<RepoOpen> {
    use rustic_core::{
        ConfigOptions, Credentials, KeyOptions, RepositoryBackends, RepositoryOptions,
        repofile::MasterKey,
    };
    let mk: MasterKey = serde_json::from_str(
        r#"{"mac":{"k":"EREREREREREREREREREREQ==","r":"IiIiIiIiIiIiIiIiIiIiIg=="},"encrypt":"MzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzMzM="}"#,
    )?;
    let be = RepositoryBackends::new(
        std::sync::Arc::new(rustic_testing::backend::in_memory_backend::InMemoryBackend::new()),
        None,
    );
    Ok(Repository::new(&RepositoryOptions::default(), &be)?.init(
        &Credentials::Masterkey(mk),
        &KeyOptions::default(),
        &ConfigOptions::default(),
    )?)
}

/// The plaintexts of the pinned v1 fixtures (the same generator that made them).
fn v1_fixture_plain(big: bool) -> Vec<u8> {
    if big {
        (0..4_000u64)
            .flat_map(|i| {
                format!(
                    "blob {:016x} pack {:08x} offset {} len {}\n",
                    i * 0x9e37_79b9,
                    (i * 2_654_435_761) % 0xffff_ffff,
                    i * 4096,
                    4096 + i % 977
                )
                .into_bytes()
            })
            .collect()
    } else {
        br#"{"v":1,"packs":["0f1e2d3c"],"blobs":[[0,0,4096]]}"#.repeat(40)
    }
}

#[test]
fn seal_contract_objects_sealed_before_it_still_open() -> Result<()> {
    // Objects sealed by seal_extension BEFORE the contract (cocalc/extension-seal@7d818a9, zstd level 3 through
    // copy_encode), pinned as fixtures under a fixed key, open with the contract's opener.
    let repo = fixed_key_repo()?;
    for (name, big) in [("v1-small", false), ("v1-big", true)] {
        let sealed = fs::read(format!("tests/fixtures/sbcloud-extension/{name}.sealed"))?;
        assert_eq!(repo.open_extension("loc", &sealed, 16 << 20)?, v1_fixture_plain(big), "{name}");
    }
    // What that sealer wrote, shown on its own code path (zstd level 3, streamed, size unknown): one frame whose
    // window is at most 2^21 (level 3's), under the contract's 2^23, for a small object and a 16 MiB one.
    for plain in [v1_fixture_plain(false), noise(16 << 20, 11)] {
        let mut z = Vec::new();
        zstd::stream::copy_encode(&plain[..], &mut z, 3)?;
        assert_eq!(&z[..4], &[0x28, 0xB5, 0x2F, 0xFD]);
        let fhd = z[4];
        assert_eq!(fhd & 0x03, 0, "no dictionary id");
        let window_log = if fhd & 0x20 != 0 {
            // (single segment: the window is the content size, given in the header)
            let fcs = match fhd >> 6 {
                0 => u64::from(z[5]),
                1 => u64::from(u16::from_le_bytes([z[5], z[6]])) + 256,
                2 => u64::from(u32::from_le_bytes(z[5..9].try_into()?)),
                _ => u64::from_le_bytes(z[5..13].try_into()?),
            };
            64 - fcs.max(1).leading_zeros()
        } else {
            let wd = z[5];
            let exp = 10 + u32::from(wd >> 3);
            exp + u32::from(wd & 7 != 0)
        };
        assert!(window_log <= 21, "window 2^{window_log} for {} bytes", plain.len());
    }
    Ok(())
}
