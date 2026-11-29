use crate::{
    closed::{ClosedSubtree, ClosedSubtreeChanges, InClosedSubtree},
    experimental::{UiChildren, UiRootNodes},
    ui_transform::UiGlobalTransform,
    CalculatedClip, ComputedNode, Display, FixedNode, Node, OverrideClip,
};
use bevy_ecs::{
    entity::{Entity, EntityHashMap, EntityHashSet},
    hierarchy::ChildOf,
    lifecycle::RemovedComponents,
    prelude::Resource,
    query::{Added, Changed, Has, Or, With, Without},
    system::{Commands, Local, ParamSet, Query, Res, ResMut, SystemParam},
};

/// A debug check of [`update_clipping_system`], which walks only the
/// subtrees in which something it reads changed. Insert it to count the
/// nodes it walks, and set [`check`](Self::check) to have every frame
/// compared with a walk of everything.
#[derive(Debug, Resource, Default)]
pub struct UiClipAudit {
    /// Every frame, work out every node's clip from the roots down, and panic
    /// if the system leaves a node with another: something it reads is
    /// missing from [`ClipChanges`].
    pub check: bool,
    /// How many nodes the system walked in its last run.
    pub walked: u32,
    /// How many of its runs walked everything, from the roots.
    pub full_walks: u32,
}

/// What [`update_clipping_system`] reads of a node, and the clip it writes.
type ClippedNode = (
    &'static Node,
    &'static ComputedNode,
    &'static UiGlobalTransform,
    Option<&'static mut CalculatedClip>,
    Has<OverrideClip>,
    Has<FixedNode>,
    Has<ClosedSubtree>,
);

/// A change of something [`update_clipping_system`] reads on a node: the
/// half of [`ClipChanges`] that a scan finds.
type ClippedChanged = (
    With<Node>,
    // What sleeps beneath a closed node (closed.rs) is not clipped until it
    // wakes, when the node that opened is walked.
    Without<InClosedSubtree>,
    Or<(
        // `display`, `overflow` and its margin; a new node.
        Changed<Node>,
        // The box a node clips its children to, and where it is.
        Changed<ComputedNode>,
        Changed<UiGlobalTransform>,
        // Where a node is in the tree, and so what it inherits.
        Changed<ChildOf>,
        // What makes a node drop what it inherits.
        Added<OverrideClip>,
        Added<FixedNode>,
    )>,
);

/// The clip the system writes, written or added by another: the rest of
/// the half of [`ClipChanges`] that a scan finds, found apart (see
/// [`ClipScratch::rewritten`]).
type ClipWritten = (
    With<Node>,
    Without<InClosedSubtree>,
    Changed<CalculatedClip>,
);

/// The nodes on which something [`update_clipping_system`] reads has
/// changed since its last run. A node's clip is made of what its ancestors
/// and it hold, so with none of them changed it is the clip it has.
///
/// THE LIST: whatever the system comes to read of a node has its changes
/// named here, in [`ClippedChanged`] and [`ClipWritten`] for a component
/// written or added and below for one removed, or clips go stale.
/// [`UiClipAudit::check`] finds a read that is missing.
#[derive(SystemParam)]
pub struct ClipChanges<'w, 's> {
    removed_child_of: RemovedComponents<'w, 's, ChildOf>,
    removed_override: RemovedComponents<'w, 's, OverrideClip>,
    removed_fixed: RemovedComponents<'w, 's, FixedNode>,
    removed_clip: RemovedComponents<'w, 's, CalculatedClip>,
    /// A closed node is walked beneath the frame it closes and the frame it
    /// opens, and in no other.
    closed_changes: Option<Res<'w, ClosedSubtreeChanges>>,
}

impl ClipChanges<'_, '_> {
    /// Adds the nodes of the list to `changed`, the scan of
    /// [`ClippedChanged`] apart. Every reader is read to its end.
    fn collect(&mut self, changed: &mut EntityHashSet) {
        changed.extend(self.removed_child_of.read());
        changed.extend(self.removed_override.read());
        changed.extend(self.removed_fixed.read());
        changed.extend(self.removed_clip.read());
        if let Some(closed_changes) = &self.closed_changes {
            changed.extend(closed_changes.walked_beneath());
        }
    }
}

/// Buffers [`update_clipping_system`] keeps between runs.
#[derive(Default)]
pub struct ClipScratch {
    changed: EntityHashSet,
    /// The nodes whose clip was written since the last run.
    written: EntityHashSet,
    /// The nodes found with another clip than the one this system gave them
    /// with nothing of theirs changed: another system writes its own clip
    /// over this one's every frame. They are walked every frame, as every
    /// node used to be, until one is found as it was left: the other may
    /// write the clip a node had before without the write counting as a
    /// change (it gives the component back its tick), and nothing then says
    /// that the clip is not this system's.
    rewritten: EntityHashSet,
    /// The clips the last run gave, for the audit.
    given: EntityHashMap<Option<CalculatedClip>>,
}

/// More changed nodes than this, and everything is walked from the roots:
/// finding where each changed node hangs costs more than the walk.
const MOST_CHANGED_NODES_WALKED_ONE_BY_ONE: usize = 64;

/// Updates clipping for all nodes.
///
/// A node's clip is made of its ancestors' boxes and its own: only the
/// subtrees beneath a node on which something of that changed
/// ([`ClipChanges`]) are walked.
pub fn update_clipping_system(
    mut commands: Commands,
    root_nodes: UiRootNodes,
    mut nodes: ParamSet<(
        Query<Entity, ClippedChanged>,
        Query<Entity, ClipWritten>,
        Query<ClippedNode>,
    )>,
    ui_children: UiChildren,
    mut changes: ClipChanges,
    mut scratch: Local<ClipScratch>,
    mut audit: Option<ResMut<UiClipAudit>>,
) {
    let ClipScratch {
        changed,
        written,
        rewritten,
        given,
    } = &mut *scratch;
    changed.clear();
    changes.collect(changed);
    written.clear();
    written.extend(nodes.p1().iter());
    changed.extend(written.iter());
    changed.extend(rewritten.iter());
    // No further than it takes to know that everything is to be walked.
    for entity in nodes.p0().iter() {
        if changed.len() > MOST_CHANGED_NODES_WALKED_ONE_BY_ONE {
            break;
        }
        changed.insert(entity);
    }
    let closed_changes = changes.closed_changes.as_deref();
    let mut node_query = nodes.p2();
    let checked = audit.as_ref().is_some_and(|audit| audit.check);
    given.clear();
    let mut walk = Walk {
        commands: &mut commands,
        ui_children: &ui_children,
        closed_changes,
        walked: 0,
        written,
        rewritten,
        given: checked.then_some(given),
    };

    // With ghost nodes a node's place in the tree changes without anything
    // of its own changing: everything is walked.
    let everything =
        cfg!(feature = "ghost_nodes") || changed.len() > MOST_CHANGED_NODES_WALKED_ONE_BY_ONE;
    if everything {
        for root_node in root_nodes.iter() {
            walk.update_clipping(&mut node_query, root_node, None);
        }
    } else {
        for &entity in changed.iter() {
            // Walked from the topmost changed node above it, if there is
            // one; and not at all beneath a closed node, or beneath an
            // entity that is no node, where no walk from a root comes.
            let mut parent = ui_children.get_parent(entity);
            let mut reached = true;
            while let Some(at) = parent {
                let Ok((.., closed)) = node_query.get(at) else {
                    reached = false;
                    break;
                };
                if changed.contains(&at)
                    || closed_changes.is_some_and(|changes| changes.skips_below(at, closed))
                {
                    reached = false;
                    break;
                }
                parent = ui_children.get_parent(at);
            }
            if !reached {
                continue;
            }
            // What its parent passes down is what a walk from the root would
            // bring: nothing above the node changed.
            let inherited = ui_children.get_parent(entity).and_then(|parent| {
                let (node, computed_node, transform, clip, ..) = node_query.get(parent).ok()?;
                children_clip(node, computed_node, transform, clip.cloned())
            });
            walk.update_clipping(&mut node_query, entity, inherited);
        }
    }

    let walked = walk.walked;
    if let Some(audit) = &mut audit {
        audit.walked = walked;
        audit.full_walks += u32::from(everything);
        if audit.check {
            for root_node in root_nodes.iter() {
                check_clipping(
                    &ui_children,
                    &node_query,
                    closed_changes,
                    given,
                    root_node,
                    None,
                );
            }
        }
    }
}

/// The clip a node passes to its children, given the one it has itself.
#[inline]
fn children_clip(
    node: &Node,
    computed_node: &ComputedNode,
    transform: &UiGlobalTransform,
    own_clip: Option<CalculatedClip>,
) -> Option<CalculatedClip> {
    if own_clip
        .as_ref()
        .is_some_and(CalculatedClip::is_fully_clipped)
        || node.overflow.is_visible()
    {
        // The current node doesn't clip, propagate the optional inherited clipping rect to any children
        own_clip
    } else if let Some(clip_from_world) = transform.try_inverse() {
        let mut clip = own_clip.unwrap_or_default();
        clip.push_rect(
            computed_node.resolve_clip_rect(node.overflow, node.overflow_clip_margin),
            clip_from_world,
        );
        Some(clip)
    } else {
        Some(CalculatedClip::FullyClipped)
    }
}

/// Makes of the clip a node's parent passes to it the clip the node has
/// itself.
#[inline]
fn own_clip(
    node: &Node,
    has_override_clip: bool,
    has_fixed_node: bool,
    maybe_inherited_clip: &mut Option<CalculatedClip>,
) {
    // If the UI node entity has an `OverrideClip` or `FixedNode` component, discard any inherited clip rect
    if has_override_clip || has_fixed_node {
        *maybe_inherited_clip = None;
    }

    // If `display` is None, clip the entire node and all its descendants.
    if node.display == Display::None {
        *maybe_inherited_clip = Some(CalculatedClip::FullyClipped);
    }
}

/// One run's walks.
struct Walk<'a, 'cw, 'cs, 'uw, 'us> {
    commands: &'a mut Commands<'cw, 'cs>,
    ui_children: &'a UiChildren<'uw, 'us>,
    closed_changes: Option<&'a ClosedSubtreeChanges>,
    walked: u32,
    written: &'a EntityHashSet,
    rewritten: &'a mut EntityHashSet,
    /// The clip each walked node is left with, when the audit checks.
    given: Option<&'a mut EntityHashMap<Option<CalculatedClip>>>,
}

impl Walk<'_, '_, '_, '_, '_> {
    fn update_clipping(
        &mut self,
        node_query: &mut Query<ClippedNode>,
        entity: Entity,
        mut maybe_inherited_clip: Option<CalculatedClip>,
    ) {
        let Ok((
            node,
            computed_node,
            transform,
            maybe_calculated_clip,
            has_override_clip,
            has_fixed_node,
            closed,
        )) = node_query.get_mut(entity)
        else {
            // Gone, or no node any more.
            if !self.rewritten.is_empty() {
                self.rewritten.remove(&entity);
            }
            return;
        };
        self.walked += 1;

        own_clip(
            node,
            has_override_clip,
            has_fixed_node,
            &mut maybe_inherited_clip,
        );
        if let Some(given) = &mut self.given {
            given.insert(entity, maybe_inherited_clip.clone());
        }

        // Update this node's CalculatedClip component
        if let Some(mut calculated_clip) = maybe_calculated_clip {
            // Found with another clip than the one it is given, written
            // since the last run or found so before: another system's.
            let is_another = maybe_inherited_clip.as_ref() != Some(&*calculated_clip);
            if is_another && (self.written.contains(&entity) || self.rewritten.contains(&entity)) {
                self.rewritten.insert(entity);
            } else if !self.rewritten.is_empty() {
                self.rewritten.remove(&entity);
            }
            if let Some(inherited_clip) = maybe_inherited_clip.as_ref() {
                // Replace the previous calculated clip with the inherited clipping rect
                if *calculated_clip != *inherited_clip {
                    *calculated_clip = inherited_clip.clone();
                }
            } else {
                // No inherited clipping rect, remove the component
                self.commands.entity(entity).remove::<CalculatedClip>();
            }
        } else {
            // The other system puts its clip back after this one in every
            // frame: a node found without one is no longer written over.
            if !self.rewritten.is_empty() {
                self.rewritten.remove(&entity);
            }
            if let Some(inherited_clip) = maybe_inherited_clip.as_ref() {
                // No previous calculated clip, add a new CalculatedClip component with the inherited clipping rect
                self.commands
                    .entity(entity)
                    .try_insert(inherited_clip.clone());
            }
        }

        // Calculate new clip rectangle for children nodes
        let children_clip = children_clip(node, computed_node, transform, maybe_inherited_clip);

        // Beneath a closed node (closed.rs) nothing is drawn: its clips stay as
        // they were when it closed.
        if self
            .closed_changes
            .is_some_and(|changes| changes.skips_below(entity, closed))
        {
            return;
        }

        for child in self.ui_children.iter_ui_children(entity) {
            self.update_clipping(node_query, child, children_clip.clone());
        }
    }
}

/// The audit's walk of everything: every node reached from `entity` is
/// left with the clip made of what is above it.
fn check_clipping(
    ui_children: &UiChildren,
    node_query: &Query<ClippedNode>,
    closed_changes: Option<&ClosedSubtreeChanges>,
    given: &EntityHashMap<Option<CalculatedClip>>,
    entity: Entity,
    mut expected: Option<CalculatedClip>,
) {
    let Ok((
        node,
        computed_node,
        transform,
        maybe_calculated_clip,
        has_override_clip,
        has_fixed_node,
        closed,
    )) = node_query.get(entity)
    else {
        return;
    };
    own_clip(node, has_override_clip, has_fixed_node, &mut expected);
    // What this run gave the node, or else what it had.
    let left_with = match given.get(&entity) {
        Some(given) => given.as_ref(),
        None => maybe_calculated_clip,
    };
    assert!(
        left_with == expected.as_ref(),
        "{entity} was left with the clip {left_with:?} where a walk of everything gives \
        {expected:?}: something update_clipping_system reads is not in ClipChanges"
    );
    let children_clip = children_clip(node, computed_node, transform, expected);
    if closed_changes.is_some_and(|changes| changes.skips_below(entity, closed)) {
        return;
    }
    for child in ui_children.iter_ui_children(entity) {
        check_clipping(
            ui_children,
            node_query,
            closed_changes,
            given,
            child,
            children_clip.clone(),
        );
    }
}
