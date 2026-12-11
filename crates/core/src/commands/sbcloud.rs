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
    /// A side renamed `from` to `to` (identical content): the other side's version followed it.
    Renamed { from: PathBuf, to: PathBuf, by: &'static str },
}

/// Exact renames on one side: files removed from `base` and added on `side` with identical content (the same blob
/// ids, nonempty, unique on both sides).  Only directories whose subtree ids differ are walked.
fn renames<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    base: Option<TreeId>,
    side: TreeId,
) -> RusticResult<Vec<(PathBuf, PathBuf)>> {
    let (mut removed, mut added) = (Vec::new(), Vec::new());
    changed_files(be, index, base, Some(side), Path::new(""), &mut removed, &mut added)?;
    let key = |n: &Node| n.content.clone().unwrap_or_default();
    let mut out = Vec::new();
    for (rp, rn) in &removed {
        let k = key(rn);
        if k.is_empty() || removed.iter().filter(|(_, n)| key(n) == k).count() != 1 {
            continue;
        }
        let hits: Vec<&PathBuf> = added.iter().filter(|(_, n)| key(n) == k).map(|(p, _)| p).collect();
        if hits.len() == 1 && hits[0] != rp {
            out.push((rp.clone(), hits[0].clone()));
        }
    }
    Ok(out)
}

fn changed_files<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    a: Option<TreeId>,
    b: Option<TreeId>,
    at: &Path,
    removed: &mut Vec<(PathBuf, Node)>,
    added: &mut Vec<(PathBuf, Node)>,
) -> RusticResult<()> {
    if a == b {
        return Ok(());
    }
    let load = |id: Option<TreeId>| -> RusticResult<BTreeMap<OsString, Node>> {
        Ok(match id {
            Some(id) => Tree::from_backend(be, index, id)?.nodes.into_iter().map(|n| (n.name().to_os_string(), n)).collect(),
            None => BTreeMap::new(),
        })
    };
    let (ta, tb) = (load(a)?, load(b)?);
    let mut names: Vec<&OsString> = ta.keys().chain(tb.keys()).collect();
    names.sort();
    names.dedup();
    for name in names {
        let (na, nb) = (ta.get(name), tb.get(name));
        let path = at.join(name);
        let dir = |n: Option<&Node>| n.filter(|n| n.is_dir()).and_then(|n| n.subtree);
        if na.is_some_and(Node::is_dir) || nb.is_some_and(Node::is_dir) {
            if na.map(Node::is_dir) == nb.map(Node::is_dir) || na.is_none() || nb.is_none() {
                changed_files(be, index, dir(na), dir(nb), &path, removed, added)?;
                continue;
            }
        }
        if same_opt(na, nb) {
            continue;
        }
        if let Some(n) = na.filter(|n| n.is_file()) {
            removed.push((path.clone(), n.clone()));
        }
        if let Some(n) = nb.filter(|n| n.is_file()) {
            added.push((path, n.clone()));
        }
    }
    Ok(())
}

/// The node at `path` below the tree `root` (loading only the trees on the way), if any.
fn node_at<BE: DecryptFullBackend, I: ReadGlobalIndex>(be: &BE, index: &I, root: Option<TreeId>, path: &Path) -> RusticResult<Option<Node>> {
    let Some(mut id) = root else { return Ok(None) };
    let comps: Vec<_> = path.components().collect();
    for (i, c) in comps.iter().enumerate() {
        let tree = Tree::from_backend(be, index, id)?;
        let Some(n) = tree.nodes.into_iter().find(|n| n.name() == c.as_os_str()) else { return Ok(None) };
        if i + 1 == comps.len() {
            return Ok(Some(n));
        }
        match (n.is_dir(), n.subtree) {
            (true, Some(s)) => id = s,
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// Merge `ours` and `theirs` against their common `base` (None: no common base).  A path changed on one side only
/// takes that side (a deletion included); one changed the same way on both is taken once; one changed differently
/// on both keeps theirs at its name and ours at `<name><suffix>`; a directory changed on both is merged inside.
/// Exact renames (identical content moved, on one side) are followed: the other side's version of the file, edited
/// or not, ends up at the new path.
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
    let (be, index) = (repo.dbe(), repo.index());
    let mut ro = if base.is_some() { renames(be, index, base, ours)? } else { Vec::new() };
    let mut rt = if base.is_some() { renames(be, index, base, theirs)? } else { Vec::new() };
    // (a source renamed by both sides is left to the plain rules)
    let both: Vec<PathBuf> = ro.iter().filter(|(f, _)| rt.iter().any(|(g, _)| g == f)).map(|(f, _)| f.clone()).collect();
    ro.retain(|(f, _)| !both.contains(f));
    rt.retain(|(f, _)| !both.contains(f));
    let ctx = Ctx { base, ours, theirs, ro, rt, suffix: suffix.to_string() };
    let mut conflicts = Vec::new();
    for (f, t) in &ctx.ro {
        conflicts.push(MergeConflict::Renamed { from: f.clone(), to: t.clone(), by: "ours" });
    }
    for (f, t) in &ctx.rt {
        conflicts.push(MergeConflict::Renamed { from: f.clone(), to: t.clone(), by: "theirs" });
    }
    let id = merge_tree(be, index, &m, &ctx, base, Some(ours), Some(theirs), Path::new(""), &mut conflicts)?;
    m.finalize()?;
    Ok((id, conflicts))
}

struct Ctx {
    base: Option<TreeId>,
    ours: TreeId,
    theirs: TreeId,
    /// Exact renames (from, to) by ours and by theirs.
    ro: Vec<(PathBuf, PathBuf)>,
    rt: Vec<(PathBuf, PathBuf)>,
    suffix: String,
}

impl Ctx {
    fn touches(&self, at: &Path) -> bool {
        self.ro.iter().chain(self.rt.iter()).any(|(f, t)| f.starts_with(at) || t.starts_with(at))
    }
}

#[allow(clippy::too_many_arguments)]
fn merge_tree<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    m: &TreeModifier<'_, BE, I>,
    ctx: &Ctx,
    base: Option<TreeId>,
    ours: Option<TreeId>,
    theirs: Option<TreeId>,
    at: &Path,
    conflicts: &mut Vec<MergeConflict>,
) -> RusticResult<TreeId> {
    // (shortcuts only where no rename starts or ends: a rename needs the other side's file from elsewhere)
    if let (false, Some(o), Some(t)) = (ctx.touches(at), ours, theirs) {
        if o == t || base == Some(o) {
            return Ok(t);
        }
        if base == Some(t) {
            return Ok(o);
        }
    }
    let load = |id: Option<TreeId>| -> RusticResult<BTreeMap<OsString, Node>> {
        Ok(match id {
            Some(id) => Tree::from_backend(be, index, id)?.nodes.into_iter().map(|n| (n.name().to_os_string(), n)).collect(),
            None => BTreeMap::new(),
        })
    };
    let (b, o, t) = (load(base)?, load(ours)?, load(theirs)?);
    let mut names: Vec<&OsString> = b.keys().chain(o.keys()).chain(t.keys()).collect();
    names.sort();
    names.dedup();
    let mut out = Vec::new();
    for name in names {
        let path = at.join(name);
        // (a rename's source: its content moved; the destination below carries the merged version)
        if ctx.ro.iter().chain(ctx.rt.iter()).any(|(f, _)| *f == path) {
            continue;
        }
        let (mut bn, mut on, mut tn) = (b.get(name).cloned(), o.get(name).cloned(), t.get(name).cloned());
        if let Some((from, _)) = ctx.ro.iter().find(|(_, to)| *to == path) {
            bn = node_at(be, index, ctx.base, from)?;
            tn = node_at(be, index, Some(ctx.theirs), from)?;
        } else if let Some((from, _)) = ctx.rt.iter().find(|(_, to)| *to == path) {
            bn = node_at(be, index, ctx.base, from)?;
            on = node_at(be, index, Some(ctx.ours), from)?;
        }
        let (bn, on, tn) = (bn.map(|n| renamed(&n, name)), on.map(|n| renamed(&n, name)), tn.map(|n| renamed(&n, name)));
        let (bn, on, tn) = (bn.as_ref(), on.as_ref(), tn.as_ref());
        let dir = |n: Option<&Node>| n.filter(|n| n.is_dir()).and_then(|n| n.subtree);
        // (a directory a rename starts or ends in: merge inside, whatever the shortcuts would say)
        if ctx.touches(&path) && [bn, on, tn].iter().any(|n| n.is_some_and(Node::is_dir))
            && ![on, tn].iter().any(|n| n.is_some_and(|n| !n.is_dir()))
        {
            let template = tn.or(on).or(bn).cloned().unwrap();
            let sub = merge_tree(be, index, m, ctx, dir(bn), dir(on), dir(tn), &path, conflicts)?;
            let mut n = template;
            n.subtree = Some(sub);
            if on.is_some() || tn.is_some() {
                out.push(n);
            }
            continue;
        }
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
                    n.subtree = Some(merge_tree(be, index, m, ctx, bsub, Some(osub), Some(tsub), &path, conflicts)?);
                    out.push(n);
                }
                (Some(o), Some(t)) => {
                    let mut alt = name.clone();
                    alt.push(&ctx.suffix);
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


/// One path's change between two trees.
#[derive(Debug, Clone)]
pub enum TreeChange {
    Added(PathBuf),
    Removed(PathBuf),
    Modified(PathBuf),
    Renamed { from: PathBuf, to: PathBuf },
}

/// The file-level changes from tree `a` to tree `b`, walking only directories whose subtree ids differ; exact
/// renames (identical nonempty content, unique) are reported as such.
pub(crate) fn diff_trees<S: IndexedTree>(repo: &Repository<S>, a: Option<TreeId>, b: TreeId) -> RusticResult<Vec<TreeChange>> {
    let (be, index) = (repo.dbe(), repo.index());
    let (mut removed, mut added) = (Vec::new(), Vec::new());
    changed_files(be, index, a, Some(b), Path::new(""), &mut removed, &mut added)?;
    let ren = renames(be, index, a, b)?;
    let mut out = Vec::new();
    for (f, t) in &ren {
        out.push(TreeChange::Renamed { from: f.clone(), to: t.clone() });
    }
    for (p, _) in &removed {
        if ren.iter().any(|(f, _)| f == p) { continue; }
        if added.iter().any(|(q, _)| q == p) { out.push(TreeChange::Modified(p.clone())); } else { out.push(TreeChange::Removed(p.clone())); }
    }
    for (p, _) in &added {
        if ren.iter().any(|(_, t)| t == p) || removed.iter().any(|(q, _)| q == p) { continue; }
        out.push(TreeChange::Added(p.clone()));
    }
    out.sort_by(|x, y| {
        let k = |c: &TreeChange| match c { TreeChange::Added(p) | TreeChange::Removed(p) | TreeChange::Modified(p) => p.clone(), TreeChange::Renamed { to, .. } => to.clone() };
        k(x).cmp(&k(y))
    });
    Ok(out)
}
