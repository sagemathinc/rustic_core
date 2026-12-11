//! Tree edits for `sb cloud` (BUILD-PLAN.md step 2): new trees that reuse every existing blob, with no file data read.
//!
//! - [`edit_paths`]: remove, replace or add nodes at given paths (`rm` to Trash, `restore` from an older snapshot).
//! - [`merge3`]: a three-way merge of trees against their common base (`push --keep-both`, `sync`).
//! - [`diff_trees`]: the changes between two trees.
//!
//! All three work on *leaves*: every node that isn't a directory, and every empty directory. A tree is its set of
//! leaves (with the metadata of the directories above them), so a change of a file into a directory is the removal
//! of one leaf and the addition of others, never a change hidden inside a directory node. Only directories whose
//! subtree ids differ are read: O(changed directories), never O(volume).
//!
//! The merge, per leaf: a change on one side only wins (a deletion included); the same change on both sides is taken
//! once; different changes on both keep theirs at the path and ours under a new, unused name. Then, where a file and
//! a directory claim one name, theirs keeps the name and ours moves to a new one. Before anything is saved, every
//! version either side changed must be in the result, or the merge refuses.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ffi::{OsStr, OsString},
    ops::Bound,
    path::{Component, Path, PathBuf},
};

use crate::{
    ErrorKind, Repository, RusticError, RusticResult,
    backend::{decrypt::DecryptFullBackend, node::Node},
    blob::{
        DataId,
        tree::{Tree, TreeId, modify::TreeModifier},
    },
    index::{ReadGlobalIndex, ReadIndex},
    repository::IndexedTree,
};

/// One edit: the node at `path` (relative to the root tree) becomes `node` (renamed to the path's last component),
/// or is removed when `node` is `None`.  A new node's parent directory must exist in the result.
#[derive(Debug, Clone)]
pub struct PathEdit {
    /// Where, relative to the root tree.
    pub path: PathBuf,
    /// The node to put there (renamed to the path's last component), or `None` to remove what is there.
    pub node: Option<Node>,
}

/// A parsed path edit: the path's names, and the node (None: remove).
type Edit = (Vec<OsString>, Option<Node>);

fn invalid(msg: &'static str, path: &Path) -> Box<RusticError> {
    RusticError::new(ErrorKind::InvalidInput, msg)
        .attach_context("path", path.display().to_string())
}

/// A relative path's names: no root, no `..`, no prefix (`.` is skipped), no NUL in a name (no filesystem can
/// restore one).
fn components(p: &Path) -> RusticResult<Vec<OsString>> {
    p.components()
        .filter_map(|c| match c {
            Component::Normal(s) if s.as_encoded_bytes().contains(&0) => {
                Some(Err(invalid("path `{path}` has a NUL in a name", p)))
            }
            Component::Normal(s) => Some(Ok(s.to_os_string())),
            Component::CurDir => None,
            _ => Some(Err(invalid(
                "path `{path}` isn't relative (a root, `..` or a prefix)",
                p,
            ))),
        })
        .collect()
}

fn renamed(node: &Node, name: &OsStr) -> Node {
    if node.name() == name {
        return node.clone();
    }
    let mut n = Node::new_node(name, node.node_type.clone(), node.meta.clone());
    n.content.clone_from(&node.content);
    n.subtree = node.subtree;
    n
}

/// A tree of `nodes`, sorted by name; two nodes with one name is an internal error, never a saved tree.
fn sorted(mut nodes: Vec<Node>, at: &Path) -> RusticResult<Tree> {
    nodes.sort_by(|a, b| a.name().cmp(&b.name()));
    if let Some(w) = nodes.windows(2).find(|w| w[0].name() == w[1].name()) {
        return Err(
            RusticError::new(ErrorKind::Internal, "two nodes named `{path}`")
                .attach_context("path", at.join(w[0].name()).display().to_string()),
        );
    }
    let mut t = Tree::new();
    for n in nodes {
        t.add(n);
    }
    Ok(t)
}

fn load<BE: DecryptFullBackend, I: ReadGlobalIndex>(
    be: &BE,
    index: &I,
    id: Option<TreeId>,
) -> RusticResult<BTreeMap<OsString, Node>> {
    Ok(match id {
        Some(id) => Tree::from_backend(be, index, id)?
            .nodes
            .into_iter()
            .map(|n| (n.name().to_os_string(), n))
            .collect(),
        None => BTreeMap::new(),
    })
}

/// The id of the empty tree (as every writer serializes it).
fn empty_tree() -> RusticResult<TreeId> {
    Tree::new().serialize().map(|(_, id)| id).map_err(|err| {
        RusticError::with_source(
            ErrorKind::Internal,
            "Failed to serialize the empty tree.",
            err,
        )
    })
}

// ---- path edits

/// Apply `edits` to the tree `root`; returns the new root.  Refuses, before writing anything: a path that isn't
/// relative or is the root; two edits of one path, or of a path and one below it (they'd silently override each
/// other); an inserted file whose data blobs, or directory whose tree, the index doesn't have.
pub(crate) fn edit_paths<S: IndexedTree>(
    repo: &Repository<S>,
    root: TreeId,
    edits: &[PathEdit],
) -> RusticResult<TreeId> {
    let (be, index) = (repo.dbe(), repo.index());
    let mut parsed = Vec::with_capacity(edits.len());
    for e in edits {
        let c = components(&e.path)?;
        if c.is_empty() {
            return Err(invalid(
                "an edit needs a path below the root, not `{path}`",
                &e.path,
            ));
        }
        if let Some(n) = &e.node {
            let usable = if n.is_dir() {
                n.subtree.is_some_and(|s| index.has_tree(&s))
            } else if n.is_file() {
                // (a file's blobs, all in the index, add up to its recorded size: a node without content, or with
                //  other content, would restore as other bytes)
                n.content.as_ref().is_some_and(|c| {
                    let mut total = 0_u64;
                    c.iter().all(|id| {
                        index
                            .get_data(id)
                            .map(|ie| total += u64::from(ie.data_length()))
                            .is_some()
                    }) && total == n.meta.size
                })
            } else {
                n.content.iter().flatten().all(|id| index.has_data(id))
            };
            if !usable {
                return Err(invalid(
                    "the node for `{path}` isn't a usable node in this repository (missing blobs, or content that doesn't make its size)",
                    &e.path,
                ));
            }
        }
        parsed.push((c, e.node.clone()));
    }
    let mut paths: Vec<&Vec<OsString>> = parsed.iter().map(|(c, _)| c).collect();
    paths.sort();
    for w in paths.windows(2) {
        if w[1].starts_with(w[0]) {
            return Err(invalid(
                "two edits overlap at `{path}`",
                &w[0].iter().collect::<PathBuf>(),
            ));
        }
    }
    let m = TreeModifier::new(be, index, repo.config(), false)?;
    let new = edit_tree(be, index, &m, root, &parsed, Path::new(""))?;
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
    // (edits grouped by this level's name: the leaf ones set or remove the node, the deeper ones recurse; no two
    //  overlap, so a name is in at most one of the two)
    let mut leaf: BTreeMap<OsString, Option<Node>> = BTreeMap::new();
    let mut deeper: BTreeMap<OsString, Vec<Edit>> = BTreeMap::new();
    for (c, n) in edits {
        if c.len() == 1 {
            let _ = leaf.insert(c[0].clone(), n.clone());
        } else {
            deeper
                .entry(c[0].clone())
                .or_default()
                .push((c[1..].to_vec(), n.clone()));
        }
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for node in tree.nodes {
        let name = node.name().to_os_string();
        let _ = seen.insert(name.clone());
        if let Some(edit) = leaf.get(&name) {
            out.extend(edit.as_ref().map(|n| renamed(n, &name)));
            continue;
        }
        if let Some(sub) = deeper.get(&name) {
            let (true, Some(subtree)) = (node.is_dir(), node.subtree) else {
                return Err(invalid("`{path}` is not a directory", &at.join(&name)));
            };
            let mut n = node;
            n.subtree = Some(edit_tree(be, index, m, subtree, sub, &at.join(&name))?);
            out.push(n);
            continue;
        }
        out.push(node);
    }
    for (name, edit) in leaf {
        if !seen.contains(&name) {
            out.extend(edit.map(|n| renamed(&n, &name)));
        }
    }
    if let Some(name) = deeper.keys().find(|n| !seen.contains(*n)) {
        return Err(invalid(
            "no directory `{path}` to edit below",
            &at.join(name),
        ));
    }
    m.save_tree(&sorted(out, at)?)
}

// ---- leaves

/// Whether two leaves hold the same thing: type (with a symlink's target or a device's id), file content, subtree,
/// and a file's permission bits.  Times, owner and inode don't count: a file touched but not changed is the same file.
fn same(a: &Node, b: &Node) -> bool {
    // (a directory's mode is merged on its own, see `merge3`: an empty directory is the same leaf whatever its mode)
    a.node_type == b.node_type
        && a.content == b.content
        && a.subtree == b.subtree
        && (a.meta.mode == b.meta.mode || a.is_dir())
}

fn same_opt(a: Option<&Node>, b: Option<&Node>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => same(a, b),
        _ => false,
    }
}

/// Whether two leaves hold the same data (the loss check: a copy may differ in name and metadata).
fn same_data(a: &Node, b: &Node) -> bool {
    a.node_type == b.node_type && a.content == b.content && a.subtree == b.subtree
}

/// The leaves that differ (by [`same`]) between trees `a` and `b`, below `at`: path -> (in a, in b).
type Changes = BTreeMap<PathBuf, (Option<Node>, Option<Node>)>;

struct Walk<'a, BE, I> {
    be: &'a BE,
    index: &'a I,
    empty: TreeId,
}

impl<BE: DecryptFullBackend, I: ReadGlobalIndex> Walk<'_, BE, I> {
    /// A node as a leaf: anything but a directory, or an empty directory.
    fn leaf<'n>(&self, n: Option<&'n Node>) -> Option<&'n Node> {
        n.filter(|n| !n.is_dir() || n.subtree.is_none_or(|s| s == self.empty))
    }

    /// A node's subtree, if it is a directory with something in it.
    fn sub(&self, n: Option<&Node>) -> Option<TreeId> {
        n.filter(|n| n.is_dir())
            .and_then(|n| n.subtree)
            .filter(|s| *s != self.empty)
    }

    /// The node at `path` below the tree `root`, if any (loading only the trees on the way).
    fn node_at(&self, root: Option<TreeId>, path: &Path) -> RusticResult<Option<Node>> {
        let comps: Vec<_> = path.components().collect();
        let mut id = root;
        for (i, c) in comps.iter().enumerate() {
            let Some(cur) = id else { return Ok(None) };
            let n = load(self.be, self.index, Some(cur))?.remove(c.as_os_str());
            if i + 1 == comps.len() {
                return Ok(n);
            }
            id = n.filter(Node::is_dir).and_then(|n| n.subtree);
        }
        Ok(None)
    }

    /// The leaves that differ between `a` and `b` into `out`, and the directories (a directory on both sides, empty
    /// or not) whose mode differs into `dirs`.
    fn changes(
        &self,
        a: Option<TreeId>,
        b: Option<TreeId>,
        at: &Path,
        out: &mut Changes,
        dirs: &mut Changes,
    ) -> RusticResult<()> {
        if a == b {
            return Ok(());
        }
        let (ta, tb) = (load(self.be, self.index, a)?, load(self.be, self.index, b)?);
        let names: BTreeSet<&OsString> = ta.keys().chain(tb.keys()).collect();
        for name in names {
            let (na, nb) = (ta.get(name), tb.get(name));
            let path = at.join(name);
            let (la, lb) = (self.leaf(na), self.leaf(nb));
            if !same_opt(la, lb) {
                let _ = out.insert(path.clone(), (la.cloned(), lb.cloned()));
            }
            let (sa, sb) = (self.sub(na), self.sub(nb));
            if let (Some(x), Some(y)) = (na.filter(|n| n.is_dir()), nb.filter(|n| n.is_dir()))
                && x.meta.mode != y.meta.mode
            {
                let _ = dirs.insert(path.clone(), (Some(x.clone()), Some(y.clone())));
            }
            self.changes(sa, sb, &path, out, dirs)?;
        }
        Ok(())
    }
}

/// Exact renames in `changes`: a file removed (nothing left at its path) and one added (nothing there before) with
/// identical, nonempty content, that content removed once and added once among these changes.  Files left unchanged
/// aren't candidates (as in git's rename detection), so an unchanged copy doesn't stop a move from being followed.
fn renames(changes: &Changes) -> Vec<(PathBuf, PathBuf)> {
    let key = |n: &Node| -> Option<Vec<DataId>> {
        n.content.clone().filter(|c| n.is_file() && !c.is_empty())
    };
    let (mut removed, mut added): (HashMap<_, Vec<&PathBuf>>, HashMap<_, Vec<&PathBuf>>) =
        (HashMap::new(), HashMap::new());
    for (p, (a, b)) in changes {
        match (a, b) {
            (Some(a), None) => removed.entry(key(a)).or_default().push(p),
            (None, Some(b)) => added.entry(key(b)).or_default().push(p),
            _ => {}
        }
    }
    let mut out: Vec<(PathBuf, PathBuf)> = removed
        .iter()
        .filter_map(|(k, from)| {
            let to = added.get(k)?;
            (k.is_some() && from.len() == 1 && to.len() == 1)
                .then(|| (from[0].clone(), to[0].clone()))
        })
        .collect();
    out.sort();
    out
}

// ---- the merge

/// What a three-way merge did with one path that both sides changed.
#[derive(Debug, Clone)]
pub enum MergeConflict {
    /// Both changed it (or a file and a directory claim the name): theirs kept at the path, ours at `ours_at`.
    BothChanged {
        /// The path both changed.
        path: PathBuf,
        /// Where ours' version is now.
        ours_at: PathBuf,
    },
    /// One side deleted it and the other changed it: the changed version is kept.
    DeletedVsChanged {
        /// The path.
        path: PathBuf,
        /// The side whose change is kept: "ours" or "theirs".
        kept: &'static str,
    },
    /// A side renamed `from` to `to` (identical content), and the other side's edit of `from` followed it to `to`.
    Renamed {
        /// The path before the rename.
        from: PathBuf,
        /// Where the file is in the merge.
        to: PathBuf,
        /// The side that renamed it: "ours" or "theirs".
        by: &'static str,
    },
    /// Both sides renamed `from` (identical content), to different paths: both copies are kept, at `ours_to` and
    /// `theirs_to`.
    RenamedBothWays {
        /// The path in the base.
        from: PathBuf,
        /// Where ours put it (in the merge).
        ours_to: PathBuf,
        /// Where theirs put it (in the merge).
        theirs_to: PathBuf,
    },
    /// Both changed the directory's mode, differently: theirs is kept.
    ModeBothChanged {
        /// The directory.
        path: PathBuf,
    },
}

/// A node the merge takes from ours.  The merged tree is theirs' everywhere else (untouched nodes are theirs'), and a
/// restore links every file recorded with one device and inode, which two snapshots can share for different files:
/// so a file of ours keeps no hard link (it restores as a file of its own, with its own bytes).
fn from_ours(n: &Node) -> Node {
    let mut n = n.clone();
    if n.meta.links > 1 {
        n.meta.links = 1;
    }
    n
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Ours,
    Theirs,
}

/// Merge `ours` and `theirs` against their common `base` (None: no common base, so everything both have differently
/// is a conflict).  See the module docs for the rules.  `suffix` names conflict copies: `<name><suffix>`, or
/// `<name><suffix>-2` and so on when that is taken; it must be nonempty, without `/` or NUL.  `dry_run`: compute the
/// merge and its conflicts, save nothing.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(crate) fn merge3<S: IndexedTree>(
    repo: &Repository<S>,
    base: Option<TreeId>,
    ours: TreeId,
    theirs: TreeId,
    suffix: &str,
    dry_run: bool,
) -> RusticResult<(TreeId, Vec<MergeConflict>)> {
    if suffix.is_empty() || suffix.contains('/') || suffix.contains('\0') {
        return Err(RusticError::new(
            ErrorKind::InvalidInput,
            "a conflict suffix `{suffix}` is nonempty, without `/` or NUL",
        )
        .attach_context("suffix", suffix.to_string()));
    }
    let (be, index) = (repo.dbe(), repo.index());
    let w = Walk {
        be,
        index,
        empty: empty_tree()?,
    };
    // (one side unchanged: the merge is the other side, exactly)
    if base == Some(theirs) {
        return Ok((ours, Vec::new()));
    }
    if base == Some(ours) || ours == theirs {
        return Ok((theirs, Vec::new()));
    }
    let (mut d_o, mut d_t, mut m_o, mut m_t) = (
        Changes::new(),
        Changes::new(),
        Changes::new(),
        Changes::new(),
    );
    w.changes(base, Some(ours), Path::new(""), &mut d_o, &mut m_o)?;
    w.changes(base, Some(theirs), Path::new(""), &mut d_t, &mut m_t)?;
    // (directory modes, three-way per directory, whatever happened to its contents: a change on one side wins; two
    //  different changes are a conflict, decided for theirs and reported, as for a file)
    let mode = |n: &Option<Node>| n.as_ref().and_then(|n| n.meta.mode);
    let mut modes: BTreeMap<PathBuf, Option<u32>> = BTreeMap::new();
    let mut mode_conflicts = Vec::new();
    for p in m_o.keys().chain(m_t.keys()) {
        if modes.contains_key(p) {
            continue;
        }
        let b = m_o.get(p).or_else(|| m_t.get(p)).and_then(|(b, _)| mode(b));
        let o = m_o.get(p).map_or(b, |(_, o)| mode(o));
        let t = m_t.get(p).map_or(b, |(_, t)| mode(t));
        if o != b && t != b && o != t {
            mode_conflicts.push(MergeConflict::ModeBothChanged { path: p.clone() });
        }
        let _ = modes.insert(
            p.clone(),
            if o == b {
                t
            } else if t == b {
                o
            } else {
                t
            },
        );
    }

    // (every changed leaf as [base, ours, theirs]; a side that didn't change it has the base's)
    let mut tri: BTreeMap<PathBuf, [Option<Node>; 3]> = BTreeMap::new();
    for p in d_o.keys().chain(d_t.keys()) {
        let b = d_o
            .get(p)
            .or_else(|| d_t.get(p))
            .and_then(|(b, _)| b.clone());
        let o = d_o.get(p).map_or_else(|| b.clone(), |(_, o)| o.clone());
        let t = d_t.get(p).map_or_else(|| b.clone(), |(_, t)| t.clone());
        let _ = tri.insert(p.clone(), [b, o, t]);
    }

    // (renames followed: one side moved `from` to `to`, the other edited `from` (not deleted it) and has nothing of
    //  its own at `to`; then the edit is applied at `to`, and `from` is gone)
    let mut followed: Vec<(PathBuf, PathBuf, Side)> = Vec::new();
    let mut claimed: BTreeSet<PathBuf> = BTreeSet::new();
    if base.is_some() {
        for (side, mine, other) in [(Side::Ours, &d_o, &d_t), (Side::Theirs, &d_t, &d_o)] {
            for (from, to) in renames(mine) {
                let Some((Some(b), Some(edit))) = other.get(&from) else {
                    continue;
                };
                if same(b, edit)
                    || other.contains_key(&to)
                    || claimed.contains(&from)
                    || claimed.contains(&to)
                {
                    continue;
                }
                let _ = claimed.insert(from.clone());
                let _ = claimed.insert(to.clone());
                let moved = tri[&to][if side == Side::Ours { 1 } else { 2 }].clone();
                let name = to.file_name().unwrap_or_default();
                let edit = Some(renamed(edit, name));
                let _ = tri.insert(
                    to.clone(),
                    if side == Side::Ours {
                        [moved.clone(), moved, edit]
                    } else {
                        [moved.clone(), edit, moved]
                    },
                );
                let _ = tri.insert(from.clone(), [Some(b.clone()), None, None]);
                followed.push((from, to, side));
            }
        }
    }

    // (one file renamed by both sides to different paths: both copies are kept, as the plain rules give, and it is a
    //  conflict, as in git: the two sides disagree about where the file lives)
    let mut both_ways: Vec<(PathBuf, PathBuf, PathBuf)> = Vec::new();
    if base.is_some() {
        let rt: BTreeMap<PathBuf, PathBuf> = renames(&d_t).into_iter().collect();
        for (from, ours_to) in renames(&d_o) {
            if let Some(theirs_to) = rt.get(&from).filter(|t| **t != ours_to) {
                both_ways.push((from, ours_to, theirs_to.clone()));
            }
        }
    }
    let renamer: BTreeMap<&PathBuf, Side> =
        followed.iter().map(|(_, to, side)| (to, *side)).collect();
    // (each leaf decided; `result` holds what is at each changed path afterwards, None: nothing)
    let mut conflicts = mode_conflicts;
    let mut result: BTreeMap<PathBuf, (Option<Node>, Side)> = BTreeMap::new();
    let mut copies: Vec<(PathBuf, Node)> = Vec::new();
    for (p, [b, o, t]) in &tri {
        let (b, o, t) = (b.as_ref(), o.as_ref(), t.as_ref());
        let mut r = if same_opt(o, t) {
            // (the same on both: theirs' node)
            (t.cloned(), Side::Theirs)
        } else if same_opt(b, o) {
            (t.cloned(), Side::Theirs)
        } else if same_opt(b, t) {
            (o.map(from_ours), Side::Ours)
        } else {
            match (o, t) {
                (Some(o), Some(t)) => {
                    copies.push((p.clone(), from_ours(o)));
                    (Some(t.clone()), Side::Theirs)
                }
                (Some(o), None) => {
                    conflicts.push(MergeConflict::DeletedVsChanged {
                        path: p.clone(),
                        kept: "ours",
                    });
                    (Some(from_ours(o)), Side::Ours)
                }
                (None, Some(t)) => {
                    conflicts.push(MergeConflict::DeletedVsChanged {
                        path: p.clone(),
                        kept: "theirs",
                    });
                    (Some(t.clone()), Side::Theirs)
                }
                (None, None) => (None, Side::Theirs),
            }
        };
        // (a followed rename's destination is the renaming side's path, whoever's edit it holds: that side's claim
        //  decides a file/directory clash there)
        if let Some(side) = renamer.get(p) {
            r.1 = *side;
        }
        let _ = result.insert(p.clone(), r);
    }
    let names = Names {
        w: &w,
        trees: [base, Some(ours), Some(theirs)],
    };
    for (p, o) in copies {
        let alt = names.free(&result, &p, suffix)?;
        conflicts.push(MergeConflict::BothChanged {
            path: p,
            ours_at: alt.clone(),
        });
        let _ = result.insert(
            alt.clone(),
            (
                Some(renamed(&o, alt.file_name().unwrap_or_default())),
                Side::Ours,
            ),
        );
    }

    // (a file and a directory at one name: theirs keeps it, ours moves; an empty directory with leaves below simply
    //  becomes their directory)
    let mut dir_meta: BTreeMap<PathBuf, Node> = BTreeMap::new();
    // (each clash: the name, its copy, and whether the file itself moved (else what was below it))
    let mut moved: Vec<(PathBuf, PathBuf, bool)> = Vec::new();
    // (directories of ours moved to a copy name: (copy, source), for their metadata)
    let mut relocated: Vec<(PathBuf, PathBuf)> = Vec::new();
    loop {
        let clash = result.iter().find_map(|(p, (n, side))| {
            let n = n.as_ref()?;
            let below = result
                .range::<PathBuf, _>((Bound::Excluded(p), Bound::Unbounded))
                .take_while(|(q, _)| q.starts_with(p))
                .any(|(_, (m, _))| m.is_some());
            below.then(|| (p.clone(), n.clone(), *side))
        });
        let Some((p, n, side)) = clash else { break };
        if n.is_dir() {
            let _ = result.remove(&p);
            let _ = dir_meta.insert(p, n);
            continue;
        }
        let alt = names.free(&result, &p, suffix)?;
        if side == Side::Ours {
            let _ = result.insert(p.clone(), (None, Side::Ours));
            let _ = result.insert(
                alt.clone(),
                (
                    Some(renamed(&n, alt.file_name().unwrap_or_default())),
                    Side::Ours,
                ),
            );
        } else {
            let under: Vec<PathBuf> = result
                .range::<PathBuf, _>((Bound::Excluded(&p), Bound::Unbounded))
                .take_while(|(q, _)| q.starts_with(&p))
                .filter(|(_, (m, _))| m.is_some())
                .map(|(q, _)| q.clone())
                .collect();
            for q in under {
                let (m, s) = result
                    .insert(q.clone(), (None, Side::Ours))
                    .expect("listed");
                let _ = result.insert(alt.join(q.strip_prefix(&p).expect("below")), (m, s));
            }
            relocated.push((alt.clone(), p.clone()));
        }
        conflicts.push(MergeConflict::BothChanged {
            path: p.clone(),
            ours_at: alt.clone(),
        });
        moved.push((p, alt, side == Side::Ours));
    }
    // (where a path is after the file/directory clashes moved things to copy names)
    let relocate = |to: &Path| -> PathBuf {
        let mut to = to.to_path_buf();
        for (p, alt, file_moved) in &moved {
            if let Ok(rest) = to.strip_prefix(p) {
                if rest.as_os_str().is_empty() {
                    if *file_moved {
                        to.clone_from(alt);
                    }
                } else if !file_moved {
                    to = alt.join(rest);
                }
            }
        }
        to
    };
    let mut renames_done = Vec::with_capacity(followed.len() + conflicts.len());
    for (from, to, side) in &followed {
        let to = relocate(to);
        let by = if *side == Side::Ours {
            "ours"
        } else {
            "theirs"
        };
        renames_done.push(MergeConflict::Renamed {
            from: from.clone(),
            to,
            by,
        });
    }
    // (ours' copy of a path both sides changed is at its conflict copy's name: the BothChanged entries say where)
    let copy_of = |p: &Path| -> Option<PathBuf> {
        conflicts.iter().find_map(|c| match c {
            MergeConflict::BothChanged { path, ours_at } if path == p => Some(ours_at.clone()),
            _ => None,
        })
    };
    for (from, ours_to, theirs_to) in &both_ways {
        renames_done.push(MergeConflict::RenamedBothWays {
            from: from.clone(),
            ours_to: copy_of(ours_to).unwrap_or_else(|| relocate(ours_to)),
            theirs_to: relocate(theirs_to),
        });
    }
    renames_done.append(&mut conflicts);
    let conflicts = renames_done;

    // (the loss check: every version a side changed is in the result, by its data)
    let kept: Vec<&Node> = result.values().filter_map(|(n, _)| n.as_ref()).collect();
    if let Some((p, side)) = first_lost(&tri, &kept) {
        return Err(RusticError::new(
            ErrorKind::Internal,
            "the merge would drop {side}'s version of `{path}`; nothing was saved",
        )
        .attach_context("side", side)
        .attach_context("path", p.display().to_string())
        .ask_report());
    }

    let m = TreeModifier::new(be, index, repo.config(), dry_run)?;
    let b = Build {
        w: &w,
        m: &m,
        result: &result,
        dir_meta: &dir_meta,
        relocated: &relocated,
        ours,
        modes: &modes,
    };
    let (id, _) = b.tree(Path::new(""), [base, Some(ours), Some(theirs)])?;
    m.finalize()?;
    Ok((id, conflicts))
}

/// The loss check: every version a side changed (a leaf other than its base's, directories aside) is among `kept`,
/// by its data (a copy may differ in name and metadata). Returns the first one missing, as (path, side).
fn first_lost<'t>(
    tri: &'t BTreeMap<PathBuf, [Option<Node>; 3]>,
    kept: &[&Node],
) -> Option<(&'t PathBuf, &'static str)> {
    let mut by_content: HashMap<&Option<Vec<DataId>>, Vec<&Node>> = HashMap::new();
    for n in kept {
        by_content.entry(&n.content).or_default().push(n);
    }
    for (p, [b, o, t]) in tri {
        for (v, side) in [(o, "ours"), (t, "theirs")] {
            let Some(v) = v
                .as_ref()
                .filter(|v| !v.is_dir() && !same_opt(b.as_ref(), Some(v)))
            else {
                continue;
            };
            if !by_content
                .get(&v.content)
                .is_some_and(|ns| ns.iter().any(|n| same_data(n, v)))
            {
                return Some((p, side));
            }
        }
    }
    None
}

/// Free names for conflict copies.
struct Names<'a, BE, I> {
    w: &'a Walk<'a, BE, I>,
    trees: [Option<TreeId>; 3],
}

impl<BE: DecryptFullBackend, I: ReadGlobalIndex> Names<'_, BE, I> {
    /// `<name><suffix>`, then `<name><suffix>-2`, ...: the first that no tree has in that directory and nothing in
    /// the merge uses.
    fn free(
        &self,
        result: &BTreeMap<PathBuf, (Option<Node>, Side)>,
        p: &Path,
        suffix: &str,
    ) -> RusticResult<PathBuf> {
        let parent = p.parent().unwrap_or_else(|| Path::new(""));
        let mut taken = BTreeSet::new();
        for t in self.trees {
            if let Some(dir) = self.dir_at(t, parent)? {
                taken.extend(load(self.w.be, self.w.index, Some(dir))?.into_keys());
            }
        }
        for q in result.keys() {
            if let Ok(rest) = q.strip_prefix(parent)
                && let Some(Component::Normal(n)) = rest.components().next()
            {
                let _ = taken.insert(n.to_os_string());
            }
        }
        let name = p.file_name().unwrap_or_default();
        for i in 1.. {
            let mut alt = name.to_os_string();
            alt.push(suffix);
            if i > 1 {
                alt.push(format!("-{i}"));
            }
            if !taken.contains(&alt) {
                return Ok(parent.join(alt));
            }
        }
        unreachable!()
    }

    /// The directory at `path` below `root`, if there is one.
    fn dir_at(&self, root: Option<TreeId>, path: &Path) -> RusticResult<Option<TreeId>> {
        let mut id = root;
        for c in path.components() {
            let Some(cur) = id else { return Ok(None) };
            id = load(self.w.be, self.w.index, Some(cur))?
                .remove(c.as_os_str())
                .filter(Node::is_dir)
                .and_then(|n| n.subtree);
        }
        Ok(id)
    }
}

struct Build<'a, BE: DecryptFullBackend, I: ReadGlobalIndex> {
    w: &'a Walk<'a, BE, I>,
    m: &'a TreeModifier<'a, BE, I>,
    result: &'a BTreeMap<PathBuf, (Option<Node>, Side)>,
    dir_meta: &'a BTreeMap<PathBuf, Node>,
    relocated: &'a [(PathBuf, PathBuf)],
    ours: TreeId,
    modes: &'a BTreeMap<PathBuf, Option<u32>>,
}

impl<BE: DecryptFullBackend, I: ReadGlobalIndex> Build<'_, BE, I> {
    fn decided_below(&self, at: &Path) -> bool {
        self.result
            .range::<PathBuf, _>((Bound::Excluded(at.to_path_buf()), Bound::Unbounded))
            .next()
            .is_some_and(|(q, _)| q.starts_with(at) && q != at)
    }

    /// A directory mode decided at `at` or below it.
    fn mode_below(&self, at: &Path) -> bool {
        self.modes
            .range::<PathBuf, _>((Bound::Included(at.to_path_buf()), Bound::Unbounded))
            .next()
            .is_some_and(|(q, _)| q.starts_with(at))
    }

    /// Of three versions of a directory whose contents are merged: by its mode, three-way (theirs, unless only ours
    /// changed it).
    fn pick_dir<'n>(
        b: Option<&'n Node>,
        o: Option<&'n Node>,
        t: Option<&'n Node>,
    ) -> Option<&'n Node> {
        let mode = |n: Option<&Node>| n.map(|n| n.meta.mode);
        if o.is_some() && mode(o) != mode(b) && (t.is_none() || mode(t) == mode(b)) {
            o
        } else {
            t.or(o).or(b)
        }
    }

    /// The directory node ours had where a moved copy now is (`q` at or below a copy name).
    fn moved_from(&self, q: &Path) -> RusticResult<Option<Node>> {
        for (alt, src) in self.relocated {
            if let Ok(rest) = q.strip_prefix(alt) {
                let from = if rest.as_os_str().is_empty() {
                    src.clone()
                } else {
                    src.join(rest)
                };
                return Ok(self.w.node_at(Some(self.ours), &from)?.filter(Node::is_dir));
            }
        }
        Ok(None)
    }

    /// The merged directory at `at` from its three versions; returns its id and whether it has anything in it.
    #[allow(clippy::many_single_char_names)]
    fn tree(&self, at: &Path, [b, o, t]: [Option<TreeId>; 3]) -> RusticResult<(TreeId, bool)> {
        let decided = |p: &Path| self.result.get(p);
        let (tb, to, tt) = (
            load(self.w.be, self.w.index, b)?,
            load(self.w.be, self.w.index, o)?,
            load(self.w.be, self.w.index, t)?,
        );
        let mut names: BTreeSet<OsString> = tb
            .keys()
            .chain(to.keys())
            .chain(tt.keys())
            .cloned()
            .collect();
        for q in self.result.keys() {
            if let Ok(rest) = q.strip_prefix(at)
                && let Some(Component::Normal(n)) = rest.components().next()
            {
                let _ = names.insert(n.to_os_string());
            }
        }
        let mut out = Vec::new();
        for name in names {
            let q = at.join(&name);
            let (nb, no, nt) = (tb.get(&name), to.get(&name), tt.get(&name));
            if let Some((Some(n), _)) = decided(&q) {
                let mut n = renamed(n, &name);
                if n.is_dir()
                    && let Some(m) = self.modes.get(&q)
                {
                    n.meta.mode = *m;
                }
                out.push(n);
                continue;
            }
            if self.decided_below(&q) || self.mode_below(&q) {
                let dir = |n: Option<&Node>| n.filter(|n| n.is_dir()).and_then(|n| n.subtree);
                let (sub, any) = self.tree(&q, [dir(nb), dir(no), dir(nt)])?;
                let (db, d_o, dt) = (
                    nb.filter(|n| n.is_dir()),
                    no.filter(|n| n.is_dir()),
                    nt.filter(|n| n.is_dir()),
                );
                // (kept even when empty if both sides still have it: each deleted only some of its contents)
                if any || (d_o.is_some() && dt.is_some()) {
                    let moved = self.moved_from(&q)?;
                    let template = Self::pick_dir(db, d_o, dt)
                        .or(moved.as_ref())
                        .or_else(|| self.dir_meta.get(&q))
                        .map_or_else(
                            || {
                                Node::new_node(
                                    &name,
                                    crate::backend::node::NodeType::Dir,
                                    crate::backend::node::Metadata::default(),
                                )
                            },
                            |n| renamed(n, &name),
                        );
                    let mut n = template;
                    n.subtree = Some(sub);
                    if let Some(m) = self.modes.get(&q) {
                        n.meta.mode = *m;
                    }
                    out.push(n);
                }
                continue;
            }
            if decided(&q).is_some() {
                continue; // (decided: nothing here)
            }
            // (untouched: no leaf below it changed and no directory mode: theirs' node, so that every node from ours
            //  in the merged tree is one the merge decided, see `from_ours`)
            out.extend(nt.or(no).cloned());
        }
        let any = !out.is_empty();
        Ok((self.m.save_tree(&sorted(out, at)?)?, any))
    }
}

// ---- diffs

/// One path's change between two trees.
#[derive(Debug, Clone)]
pub enum TreeChange {
    /// A leaf only `b` has.
    Added(PathBuf),
    /// A leaf only `a` has.
    Removed(PathBuf),
    /// A leaf both have, different.
    Modified(PathBuf),
    /// An exact rename.
    Renamed {
        /// The path in `a`.
        from: PathBuf,
        /// The path in `b`.
        to: PathBuf,
    },
}

/// The changes from tree `a` to tree `b`, leaf by leaf (files, symlinks and the like, and empty directories), walking
/// only directories whose subtree ids differ; exact renames ([`renames`]) are reported as such.
#[allow(clippy::many_single_char_names)]
pub(crate) fn diff_trees<S: IndexedTree>(
    repo: &Repository<S>,
    a: Option<TreeId>,
    b: TreeId,
) -> RusticResult<Vec<TreeChange>> {
    let w = Walk {
        be: repo.dbe(),
        index: repo.index(),
        empty: empty_tree()?,
    };
    let mut d = Changes::new();
    w.changes(a, Some(b), Path::new(""), &mut d, &mut Changes::new())?;
    let ren = renames(&d);
    let moved: BTreeSet<&PathBuf> = ren.iter().flat_map(|(f, t)| [f, t]).collect();
    let mut out: Vec<TreeChange> = ren
        .iter()
        .map(|(f, t)| TreeChange::Renamed {
            from: f.clone(),
            to: t.clone(),
        })
        .collect();
    for (p, (x, y)) in &d {
        if moved.contains(p) {
            continue;
        }
        out.push(match (x, y) {
            (Some(_), Some(_)) => TreeChange::Modified(p.clone()),
            (Some(_), None) => TreeChange::Removed(p.clone()),
            _ => TreeChange::Added(p.clone()),
        });
    }
    let key = |c: &TreeChange| match c {
        TreeChange::Added(p) | TreeChange::Removed(p) | TreeChange::Modified(p) => p.clone(),
        TreeChange::Renamed { to, .. } => to.clone(),
    };
    out.sort_by_key(key);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, ffi::OsStr, path::PathBuf};

    use super::first_lost;
    use crate::{
        Id,
        backend::node::{Metadata, Node, NodeType},
        blob::DataId,
    };

    fn file(name: &str, blob: DataId) -> Node {
        let mut n = Node::new_node(OsStr::new(name), NodeType::File, Metadata::default());
        n.content = Some(vec![blob]);
        n
    }

    #[test]
    fn the_loss_check_finds_a_dropped_version() {
        let (a, o, t) = (
            DataId::from(Id::random()),
            DataId::from(Id::random()),
            DataId::from(Id::random()),
        );
        let p = PathBuf::from("v/x");
        let tri = BTreeMap::from([(
            p.clone(),
            [Some(file("x", a)), Some(file("x", o)), Some(file("x", t))],
        )]);
        // (both versions kept: nothing lost, even with ours under a copy's name)
        let (kt, ko) = (file("x", t), file("x.copy", o));
        assert_eq!(first_lost(&tri, &[&kt, &ko]), None);
        // (ours dropped, or theirs dropped)
        assert_eq!(first_lost(&tri, &[&kt]), Some((&p, "ours")));
        assert_eq!(first_lost(&tri, &[&ko]), Some((&p, "theirs")));
        // (the base's version isn't a change: an empty result loses only the two changed versions)
        let kb = file("x", a);
        assert_eq!(first_lost(&tri, &[&kb]), Some((&p, "ours")));
    }

    #[test]
    fn the_loss_check_ignores_unchanged_and_deleted_sides() {
        let (a, t) = (DataId::from(Id::random()), DataId::from(Id::random()));
        let p = PathBuf::from("v/x");
        // (ours deleted x, theirs left it: the merge may drop it)
        let deleted = BTreeMap::from([(p.clone(), [Some(file("x", a)), None, Some(file("x", a))])]);
        assert_eq!(first_lost(&deleted, &[]), None);
        // (ours deleted x, theirs changed it: theirs must be kept)
        let changed = BTreeMap::from([(p.clone(), [Some(file("x", a)), None, Some(file("x", t))])]);
        assert_eq!(first_lost(&changed, &[]), Some((&p, "theirs")));
        let kt = file("x", t);
        assert_eq!(first_lost(&changed, &[&kt]), None);
        // (a version kept with other data under the same name doesn't count)
        let other = file("x", a);
        assert_eq!(first_lost(&changed, &[&other]), Some((&p, "theirs")));
    }

    #[test]
    fn the_loss_check_compares_type_not_just_content() {
        // (a symlink has no content blobs, like a directory: a kept directory mustn't count as the dropped symlink)
        let link = |name: &str, target: &str| {
            Node::new_node(
                OsStr::new(name),
                NodeType::from_link(std::path::Path::new(target)),
                Metadata::default(),
            )
        };
        let p = PathBuf::from("v/l");
        let tri = BTreeMap::from([(
            p.clone(),
            [
                Some(link("l", "one")),
                Some(link("l", "two")),
                Some(link("l", "one")),
            ],
        )]);
        let dir = Node::new_node(OsStr::new("d"), NodeType::Dir, Metadata::default());
        assert_eq!(first_lost(&tri, &[&dir]), Some((&p, "ours")));
        let other = link("l", "three");
        assert_eq!(first_lost(&tri, &[&other]), Some((&p, "ours")));
        let kept = link("l", "two");
        assert_eq!(first_lost(&tri, &[&kept]), None);
    }
}
