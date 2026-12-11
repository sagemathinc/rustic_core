//! Tree edits for `sb cloud` (BUILD-PLAN.md step 2): new trees that reuse every existing blob, with no file data read.
//!
//! - [`edit_paths`]: remove, replace or add nodes at given paths (`rm` to Trash, `restore` from an older snapshot).
//! - [`merge3`]: a three-way merge of trees against their common base (`push --keep-both`).
//!
//! Only the trees on the paths that change are loaded and written: O(depth) per edit, O(changed directories) for a
//! merge, never O(volume).

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::{Component, Path, PathBuf},
};

use crate::{
    ErrorKind, Repository, RusticError, RusticResult,
    backend::{decrypt::DecryptFullBackend, node::Node},
    blob::tree::{Tree, TreeId, modify::TreeModifier},
    index::ReadGlobalIndex,
    repository::IndexedTree,
};

/// One edit: the node at `path` (relative to the root tree) becomes `node` (renamed to the path's last component),
/// or is removed when `node` is `None`.  A new node's parent directory must exist in the result.
#[derive(Debug, Clone)]
pub struct PathEdit {
    pub path: PathBuf,
    pub node: Option<Node>,
}

fn components(p: &Path) -> RusticResult<Vec<OsString>> {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(Ok(s.to_os_string())),
            Component::RootDir | Component::CurDir => None,
            _ => Some(Err(RusticError::new(ErrorKind::InvalidInput, "path `{path}` has `..` or a prefix")
                .attach_context("path", p.display().to_string()))),
        })
        .collect()
}

fn renamed(node: &Node, name: &OsStr) -> Node {
    let mut n = Node::new_node(name, node.node_type.clone(), node.meta.clone());
    n.content.clone_from(&node.content);
    n.subtree = node.subtree;
    n
}

fn sorted(mut nodes: Vec<Node>) -> Tree {
    nodes.sort_by(|a, b| a.name().cmp(&b.name()));
    let mut t = Tree::new();
    for n in nodes {
        t.add(n);
    }
    t
}

/// Apply `edits` to the tree `root`; returns the new root.
pub(crate) fn edit_paths<S: IndexedTree>(repo: &Repository<S>, root: TreeId, edits: &[PathEdit]) -> RusticResult<TreeId> {
    let m = TreeModifier::new(repo.dbe(), repo.index(), repo.config(), false)?;
    let mut parsed = Vec::with_capacity(edits.len());
    for e in edits {
        let c = components(&e.path)?;
        if c.is_empty() {
            return Err(RusticError::new(ErrorKind::InvalidInput, "an edit needs a path below the root"));
        }
        parsed.push((c, e.node.clone()));
    }
    let new = edit_tree(repo.dbe(), repo.index(), &m, root, &parsed, Path::new(""))?;
    m.finalize()?;
    Ok(new)
}

fn edit_tree<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    m: &TreeModifier<'_, BE, I>,
    id: TreeId,
    edits: &[(Vec<OsString>, Option<Node>)],
    at: &Path,
) -> RusticResult<TreeId> {
    let tree = Tree::from_backend(be, index, id)?;
    // (edits grouped by this level's name: the leaf ones set or remove the node, the deeper ones recurse)
    let mut leaf: BTreeMap<OsString, Option<Node>> = BTreeMap::new();
    let mut deeper: BTreeMap<OsString, Vec<(Vec<OsString>, Option<Node>)>> = BTreeMap::new();
    for (c, n) in edits {
        if c.len() == 1 {
            let _ = leaf.insert(c[0].clone(), n.clone());
        } else {
            deeper.entry(c[0].clone()).or_default().push((c[1..].to_vec(), n.clone()));
        }
    }
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for node in tree.nodes {
        let name = node.name().to_os_string();
        let _ = seen.insert(name.clone());
        if let Some(edit) = leaf.get(&name) {
            if let Some(n) = edit {
                out.push(renamed(n, &name));
            }
            continue;
        }
        if let Some(sub) = deeper.get(&name) {
            let (true, Some(subtree)) = (node.is_dir(), node.subtree) else {
                return Err(RusticError::new(ErrorKind::InvalidInput, "`{path}` is not a directory")
                    .attach_context("path", at.join(&name).display().to_string()));
            };
            let mut n = node.clone();
            n.subtree = Some(edit_tree(be, index, m, subtree, sub, &at.join(&name))?);
            out.push(n);
            continue;
        }
        out.push(node);
    }
    for (name, edit) in leaf {
        if !seen.contains(&name) {
            if let Some(n) = edit {
                out.push(renamed(&n, &name));
            }
        }
    }
    if let Some(name) = deeper.keys().find(|n| !seen.contains(*n)) {
        return Err(RusticError::new(ErrorKind::InvalidInput, "no directory `{path}` to edit below")
            .attach_context("path", at.join(name).display().to_string()));
    }
    m.save_tree(&sorted(out))
}

/// Whether two nodes hold the same thing: type (with a symlink's target), file content or subtree.  Metadata such as
/// times and owner doesn't count: a file touched but not changed is the same file.
fn same(a: &Node, b: &Node) -> bool {
    a.node_type == b.node_type && a.content == b.content && a.subtree == b.subtree
}

fn same_opt(a: Option<&Node>, b: Option<&Node>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(a, b),
        _ => false,
    }
}

/// What a three-way merge did with one path that both sides changed.
#[derive(Debug, Clone)]
pub enum MergeConflict {
    /// Both changed it: theirs kept at the path, ours at `ours_at`.
    BothChanged { path: PathBuf, ours_at: PathBuf },
    /// One side deleted it and the other changed it: the changed version is kept.
    DeletedVsChanged { path: PathBuf, kept: &'static str },
}

/// Merge `ours` and `theirs` against their common `base` (None: no common base).  A path changed on one side only
/// takes that side (a deletion included); one changed the same way on both is taken once; one changed differently
/// on both keeps theirs at its name and ours at `<name><suffix>`; a directory changed on both is merged inside.
pub(crate) fn merge3<S: IndexedTree>(
    repo: &Repository<S>,
    base: Option<TreeId>,
    ours: TreeId,
    theirs: TreeId,
    suffix: &str,
    dry_run: bool,
) -> RusticResult<(TreeId, Vec<MergeConflict>)> {
    // (dry_run: compute the merge and its conflicts, save nothing)
    let m = TreeModifier::new(repo.dbe(), repo.index(), repo.config(), dry_run)?;
    let mut conflicts = Vec::new();
    let id = merge_tree(repo.dbe(), repo.index(), &m, base, ours, theirs, suffix, Path::new(""), &mut conflicts)?;
    m.finalize()?;
    Ok((id, conflicts))
}

#[allow(clippy::too_many_arguments)]
fn merge_tree<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    m: &TreeModifier<'_, BE, I>,
    base: Option<TreeId>,
    ours: TreeId,
    theirs: TreeId,
    suffix: &str,
    at: &Path,
    conflicts: &mut Vec<MergeConflict>,
) -> RusticResult<TreeId> {
    if ours == theirs || base == Some(ours) {
        return Ok(theirs);
    }
    if base == Some(theirs) {
        return Ok(ours);
    }
    let load = |id: Option<TreeId>| -> RusticResult<BTreeMap<OsString, Node>> {
        Ok(match id {
            Some(id) => Tree::from_backend(be, index, id)?
                .nodes
                .into_iter()
                .map(|n| (n.name().to_os_string(), n))
                .collect(),
            None => BTreeMap::new(),
        })
    };
    let (b, o, t) = (load(base)?, load(Some(ours))?, load(Some(theirs))?);
    let mut names: Vec<&OsString> = b.keys().chain(o.keys()).chain(t.keys()).collect();
    names.sort();
    names.dedup();
    let mut out = Vec::new();
    for name in names {
        let (bn, on, tn) = (b.get(name), o.get(name), t.get(name));
        let path = at.join(name);
        if same_opt(on, tn) {
            out.extend(tn.or(on).cloned());
        } else if same_opt(bn, on) {
            out.extend(tn.cloned()); // (only theirs changed it, maybe deleting it)
        } else if same_opt(bn, tn) {
            out.extend(on.cloned()); // (only ours changed it, maybe deleting it)
        } else {
            match (on, tn) {
                (Some(o), Some(t)) if o.is_dir() && t.is_dir() => {
                    let bsub = bn.filter(|n| n.is_dir()).and_then(|n| n.subtree);
                    let mut n = t.clone();
                    let (Some(osub), Some(tsub)) = (o.subtree, t.subtree) else {
                        return Err(RusticError::new(ErrorKind::Internal, "directory `{path}` has no subtree")
                            .attach_context("path", path.display().to_string()));
                    };
                    n.subtree = Some(merge_tree(be, index, m, bsub, osub, tsub, suffix, &path, conflicts)?);
                    out.push(n);
                }
                (Some(o), Some(t)) => {
                    let mut alt = name.clone();
                    alt.push(suffix);
                    out.push(t.clone());
                    out.push(renamed(o, &alt));
                    conflicts.push(MergeConflict::BothChanged { path: path.clone(), ours_at: at.join(&alt) });
                }
                (Some(o), None) => {
                    out.push(o.clone());
                    conflicts.push(MergeConflict::DeletedVsChanged { path, kept: "ours" });
                }
                (None, Some(t)) => {
                    out.push(t.clone());
                    conflicts.push(MergeConflict::DeletedVsChanged { path, kept: "theirs" });
                }
                (None, None) => {}
            }
        }
    }
    m.save_tree(&sorted(out))
}
