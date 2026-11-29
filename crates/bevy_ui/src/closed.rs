//! UI subtrees that nothing can see, which the per-frame UI passes skip.
//!
//! A node is *closed* when nothing beneath it can be displayed or reach the
//! layout of anything displayed:
//! - its [`Node::display`] is [`Display::None`], or
//! - it is a UI root (no UI parent) whose [`Visibility`] is
//!   [`Visibility::Hidden`], and no node beneath it overrides that with
//!   [`Visibility::Visible`].
//!
//! [`update_closed_subtrees`] keeps [`ClosedSubtree`] on closed nodes. The
//! layout's geometry pass, its taffy child sync, clipping and the
//! [`UiStack`](crate::UiStack) then stop at a closed node: its descendants
//! keep the layout, clip and stack index they had, and are left out of the
//! stack, so neither picking nor focus visits them. The closed node itself is
//! still laid out, clipped and stacked.
//!
//! The frame a node closes, everything beneath it is still walked once, so
//! what it leaves behind is what `bevy_ui` would have written for it closed
//! (zero sizes and full clips beneath a [`Display::None`]). The frame it
//! opens, its subtree is synced, laid out, clipped and stacked in full before
//! anything draws it. A node moved under a closed one makes it walk once
//! more for the same reason.
//!
//! # What is beneath a closed node sleeps
//!
//! Those passes walk the hierarchy; the others scan: a query over every UI
//! node for what changed. A scan cannot stop at a closed node, so everything
//! beneath one carries [`InClosedSubtree`] and the scans are filtered
//! `Without` it: what sleeps is in archetypes the scans do not visit at all.
//!
//! The mark goes on the frame *after* the subtree was walked closed: every
//! scan, the renderer's extraction included, has then seen it once as it is
//! left. It comes off the frame the subtree opens (or the entity is moved out
//! of it), and [`ClosedSubtreeChanges::woken`] names the entities woken this
//! frame, each with the number of the sleep it was in. A scan whose work is
//! dear (shaping a text) keeps the tick of its own last look at each sleep
//! ([`SleepLooks`]) and finds what it missed by comparing change ticks with
//! it ([`Slept`]); one whose work is cheap takes a woken entity as changed.
//! Opening therefore leaves the world as if nothing had been skipped, and
//! does nothing again for what did not change meanwhile.
//!
//! The mark is on UI entities only (nodes, text spans, ghost nodes), each
//! reached from the closed node through UI entities only.
//!
//! # A closed subtree that does not sleep
//!
//! [`KeepSubtreeAwake`] on a node keeps the mark off it and off everything
//! beneath it: the scans go on visiting them whatever closes, while a closed
//! node goes on stopping the walks. See its own documentation.
//!
//! Closing is settled in [`UiSystems::Prepare`](crate::UiSystems::Prepare):
//! show or hide UI before it, as with any layout input.

#[cfg(feature = "ghost_nodes")]
use crate::experimental::GhostNode;
use crate::{Display, Node};
use bevy_app::{Inherited, Propagate, PropagateOver, PropagateStop};
use bevy_camera::visibility::Visibility;
use bevy_ecs::{
    change_detection::DetectChanges,
    entity::{Entity, EntityHashMap, EntityHashSet},
    hierarchy::{ChildOf, Children},
    lifecycle::{Insert, RemovedComponents},
    observer::On,
    prelude::{Component, ReflectComponent, ReflectResource, Resource},
    query::{Added, Changed, Has, Or, With, Without},
    system::{Commands, Local, Query, Res, ResMut, SystemParam},
    world::Ref,
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_text::{InlineBox, TextFont, TextRewatch, TextSpan, TextUnwatched};
pub use bevy_text::{SleepLooks, Sleeps, Slept};

/// On a UI node nothing beneath which can be displayed (see the
/// [module docs](self)). Kept by [`update_closed_subtrees`]: read it, do not
/// insert it.
#[derive(Component, Debug, Default, Clone, Copy, PartialEq, Eq, Reflect)]
#[component(storage = "SparseSet")]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct ClosedSubtree;

/// On every UI entity beneath a closed node, from the frame after the
/// subtree was walked closed until the frame it opens (see the
/// [module docs](self)). Kept by [`update_closed_subtrees`]: read it, do not
/// insert it.
///
/// A query that scans UI nodes for changes filters `Without<InClosedSubtree>`
/// and, in the frame an entity wakes, finds it in
/// [`ClosedSubtreeChanges::woken`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Reflect)]
#[component(storage = "SparseSet")]
#[reflect(Component, Debug, Clone, PartialEq)]
pub struct InClosedSubtree {
    /// The number of the sleep the entity is in: the marks of one run of
    /// [`update_closed_subtrees`] are one sleep.
    sleep: u32,
}

impl InClosedSubtree {
    /// The number of the sleep the entity is in, which a system's
    /// [`SleepLooks`] knows its last look at.
    pub fn sleep(&self) -> u32 {
        self.sleep
    }
}

/// On a node that does not sleep, and nothing beneath which does: neither
/// it nor anything beneath it is given [`InClosedSubtree`], whatever closes
/// at it, above it or beneath it.
///
/// For a subtree that is closed and is still to be kept up as it changes: a
/// hidden screen whose texts are to be measured, whose images are to be
/// sized and which is to hold its target's scale the frame something of it
/// changes, so that it can be laid out (by whoever lays it out) before it is
/// shown. A closed node still stops the layout's walk, clipping and the
/// stack beneath it; only the scans (see the [module docs](self)) are kept.
///
/// - Put on at run time, what sleeps beneath the node wakes that frame, and
///   is caught up as an opening catches it up. Taken off, what is beneath a
///   closed node sleeps from the next frame, as after a closing.
/// - A node that carries it beneath nodes that sleep keeps them awake too,
///   each node above it up to its root: what is propagated to a node (its
///   target camera, the target's size and scale) comes down through those
///   above it, and would be as stale as they are. Their other children sleep.
/// - With [`SkipClosedSubtrees`] off nothing sleeps, and it changes nothing.
///
/// The name says what it does and to what: it is the subtree that is kept,
/// and "awake" is the word of this module for what the scans visit.
#[derive(Component, Debug, Default, Clone, Copy, PartialEq, Eq, Reflect)]
#[component(storage = "SparseSet")]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct KeepSubtreeAwake;

/// How many sleeps begin between two counts of those that are not over.
const SLEEPS_BETWEEN_COUNTS: u32 = 1024;

/// The mark and its text half: `bevy_text`'s scan knows only its own.
type Asleep = (InClosedSubtree, TextUnwatched);

/// A UI entity: what [`InClosedSubtree`] goes on and is reached through.
#[cfg(not(feature = "ghost_nodes"))]
type UiEntity = Or<(With<Node>, With<TextSpan>, With<InlineBox>)>;
#[cfg(feature = "ghost_nodes")]
type UiEntity = Or<(With<Node>, With<TextSpan>, With<InlineBox>, With<GhostNode>)>;

/// Whether the UI passes skip closed subtrees. On by default.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Reflect)]
#[reflect(Resource, Default, Debug, Clone, PartialEq)]
pub struct SkipClosedSubtrees(pub bool);

impl Default for SkipClosedSubtrees {
    fn default() -> Self {
        Self(true)
    }
}

/// This frame's closings, openings and wakings, for the passes after
/// [`UiSystems::Prepare`](crate::UiSystems::Prepare).
#[derive(Resource, Debug, Default)]
pub struct ClosedSubtreeChanges {
    /// Closed nodes whose subtrees are walked in full this frame: closed this
    /// frame, or given a node from elsewhere.
    settling: EntityHashSet,
    /// Nodes opened this frame: their subtrees are synced to taffy afresh.
    opened: EntityHashSet,
    /// Entities whose [`InClosedSubtree`] came off this frame, each with
    /// the number of the sleep it was in.
    woken: EntityHashMap<u32>,
    /// The same entities, each after the ones above it.
    woken_from_the_top: Vec<Entity>,
    /// The sleeps begun: one for each run that marked something.
    sleeps: Sleeps,
    /// What is marked on the next run: the closed nodes walked this frame
    /// (everything beneath them) and the entities that arrived beneath a
    /// closed node.
    pending: Vec<Entity>,
    /// Marked entities given a new parent since the last run.
    reparented: Vec<Entity>,
    /// The entities above one that carries [`KeepSubtreeAwake`], each up to
    /// its root: they are kept awake with it.
    above_kept: EntityHashSet,
}

impl ClosedSubtreeChanges {
    /// Whether the passes stop beneath `entity` this frame, given whether it
    /// carries [`ClosedSubtree`].
    pub fn skips_below(&self, entity: Entity, closed: bool) -> bool {
        closed && !self.settling.contains(&entity) && !self.opened.contains(&entity)
    }

    /// Whether `entity`'s descendants are left out of the
    /// [`UiStack`](crate::UiStack) this frame: it is closed, even if it closed
    /// only this frame.
    pub fn unstacks_below(&self, entity: Entity, closed: bool) -> bool {
        closed && !self.opened.contains(&entity)
    }

    /// Whether `entity` opened this frame.
    pub fn opened(&self, entity: Entity) -> bool {
        self.opened.contains(&entity)
    }

    /// The entities woken this frame (their [`InClosedSubtree`] came off),
    /// each with the number of the sleep it was in.
    pub fn woken(&self) -> impl Iterator<Item = (Entity, u32)> + '_ {
        self.woken.iter().map(|(&entity, &sleep)| (entity, sleep))
    }

    /// The number of the sleep `entity` was in, if it woke this frame.
    pub fn woke(&self, entity: Entity) -> Option<u32> {
        self.woken.get(&entity).copied()
    }

    /// The sleeps begun so far: what a system gives its [`SleepLooks`] on
    /// every run.
    pub fn sleeps(&self) -> &Sleeps {
        &self.sleeps
    }

    /// Whether nothing woke this frame.
    pub fn none_woke(&self) -> bool {
        self.woken.is_empty()
    }

    /// The closed nodes walked beneath this frame, and the nodes that opened.
    pub fn walked_beneath(&self) -> impl Iterator<Item = Entity> + '_ {
        self.settling.iter().chain(&self.opened).copied()
    }

    /// Whether anything closed, opened, was walked closed again or woke this
    /// frame.
    pub fn any(&self) -> bool {
        !(self.settling.is_empty() && self.opened.is_empty() && self.woken.is_empty())
    }
}

/// What [`update_closed_subtrees`] reads.
#[derive(SystemParam)]
pub struct ClosedSubtreeInputs<'w, 's> {
    nodes: Query<
        'w,
        's,
        (
            &'static Node,
            Option<&'static Visibility>,
            Has<ClosedSubtree>,
        ),
    >,
    parents: Query<'w, 's, &'static ChildOf>,
    hierarchy: Query<'w, 's, &'static Children>,
    // The two scans that what sleeps is left out of: a node restyled or
    // moved while it sleeps is looked at when it wakes.
    restyled:
        Query<'w, 's, (Entity, Ref<'static, Node>), (Changed<Node>, Without<InClosedSubtree>)>,
    moved:
        Query<'w, 's, (Entity, Has<Node>), (Changed<ChildOf>, UiEntity, Without<InClosedSubtree>)>,
    // This one is not: a `Visibility::Visible` beneath a closed hidden root
    // opens the root at once, and only a scan finds a component written
    // through.
    reshown: Query<'w, 's, (Entity, &'static Visibility), (With<Node>, Changed<Visibility>)>,
    unparented: RemovedComponents<'w, 's, ChildOf>,
    unnoded: RemovedComponents<'w, 's, Node>,
    all: Query<'w, 's, Entity, With<Node>>,
    closed: Query<'w, 's, Entity, With<ClosedSubtree>>,
    asleep: Query<'w, 's, (Entity, &'static InClosedSubtree)>,
    ui_entities: Query<'w, 's, (), UiEntity>,
    texts: Query<'w, 's, (), Or<(With<TextFont>, With<TextSpan>, With<InlineBox>)>>,
    kept: Query<'w, 's, Entity, With<KeepSubtreeAwake>>,
    newly_kept: Query<'w, 's, Entity, Added<KeepSubtreeAwake>>,
    no_longer_kept: RemovedComponents<'w, 's, KeepSubtreeAwake>,
    settings: Res<'w, SkipClosedSubtrees>,
}

impl ClosedSubtreeInputs<'_, '_> {
    fn parent(&self, entity: Entity) -> Option<Entity> {
        self.parents.get(entity).ok().map(ChildOf::parent)
    }

    /// No UI node above it (ghost nodes and plain entities do not count).
    fn is_ui_root(&self, entity: Entity) -> bool {
        !core::iter::successors(self.parent(entity), |&at| self.parent(at))
            .any(|at| self.nodes.contains(at))
    }

    fn children(&self, entity: Entity) -> impl Iterator<Item = Entity> + '_ {
        self.hierarchy
            .get(entity)
            .ok()
            .into_iter()
            .flat_map(|children| children.iter().copied())
    }

    /// Whether a node beneath the hidden root `root` is drawn anyway.
    fn shows_through(&self, root: Entity) -> bool {
        let mut stack: Vec<Entity> = self.children(root).collect();
        while let Some(entity) = stack.pop() {
            if let Ok((node, visibility, _)) = self.nodes.get(entity) {
                if node.display == Display::None {
                    continue;
                }
                if visibility == Some(&Visibility::Visible) {
                    return true;
                }
            }
            stack.extend(self.children(entity));
        }
        false
    }

    /// Whether `entity` closes its subtree. A hidden root that is closed
    /// already is not looked beneath again unless `rescan`.
    fn closes(&self, entity: Entity, rescan: bool) -> bool {
        let Ok((node, visibility, closed)) = self.nodes.get(entity) else {
            return false;
        };
        if node.display == Display::None {
            return true;
        }
        if visibility != Some(&Visibility::Hidden) || !self.is_ui_root(entity) {
            return false;
        }
        (closed && !rescan) || !self.shows_through(entity)
    }

    /// The closed nodes above `entity`.
    fn closed_ancestors(&self, entity: Entity) -> impl Iterator<Item = Entity> + '_ {
        core::iter::successors(self.parent(entity), |&at| self.parent(at))
            .filter(|&at| self.closed.contains(at))
    }

    /// The number of the sleep `entity` is in, if it sleeps.
    fn sleep_of(&self, entity: Entity) -> Option<u32> {
        self.asleep.get(entity).ok().map(|(_, mark)| mark.sleep)
    }

    /// Whether `entity` or something above it carries [`KeepSubtreeAwake`].
    fn is_kept_awake(&self, entity: Entity) -> bool {
        !self.kept.is_empty()
            && core::iter::successors(Some(entity), |&at| self.parent(at))
                .any(|at| self.kept.contains(at))
    }

    /// The entities above one that carries [`KeepSubtreeAwake`].
    fn above_kept(&self) -> EntityHashSet {
        let mut above = EntityHashSet::default();
        for kept in &self.kept {
            for at in core::iter::successors(self.parent(kept), |&at| self.parent(at)) {
                if !above.insert(at) {
                    break;
                }
            }
        }
        above
    }
}

/// One run of [`update_closed_subtrees`]: what it has decided so far.
struct Run<'a, 'w, 's> {
    changes: &'a mut ClosedSubtreeChanges,
    commands: Commands<'w, 's>,
    rewatch: Option<ResMut<'w, TextRewatch>>,
    /// The number of the sleep the entities marked on this run are in.
    sleep: u32,
    /// Nodes whose closing was settled by a walk of this run.
    settled: EntityHashSet,
    /// Entities that arrived beneath a closed node this frame: the scans see
    /// them once before they are marked.
    arrived: EntityHashSet,
    /// Entities marked on this run.
    marked: EntityHashSet,
}

impl Run<'_, '_, '_> {
    /// Returns whether `entity` had not been woken yet.
    fn wake(&mut self, inputs: &ClosedSubtreeInputs, entity: Entity, sleep: u32) -> bool {
        if self.changes.woken.insert(entity, sleep).is_some() {
            return false;
        }
        self.changes.woken_from_the_top.push(entity);
        self.commands.entity(entity).try_remove::<Asleep>();
        // `detect_text_needs_rerender` looks again at what is text.
        if let Some(rewatch) = &mut self.rewatch
            && inputs.texts.contains(entity)
        {
            rewatch.woken.push((entity, sleep));
        }
        true
    }

    /// Whether `entity` is closed once this run's commands are applied.
    fn closed_now(&self, inputs: &ClosedSubtreeInputs, entity: Entity) -> bool {
        (inputs.closed.contains(entity) || self.changes.settling.contains(&entity))
            && !self.changes.opened.contains(&entity)
    }

    /// Whether `entity` is beneath a closed node, with UI entities only in
    /// between.
    fn beneath_closed(&self, inputs: &ClosedSubtreeInputs, entity: Entity) -> bool {
        for at in core::iter::successors(inputs.parent(entity), |&at| inputs.parent(at)) {
            if self.closed_now(inputs, at) {
                return true;
            }
            if !inputs.ui_entities.contains(at) {
                return false;
            }
        }
        false
    }

    /// Puts `ClosedSubtree` on or takes it off `entity` as its state says, and
    /// returns whether it closes its subtree.
    fn settle(&mut self, inputs: &ClosedSubtreeInputs, entity: Entity, rescan: bool) -> bool {
        let Ok((_, _, closed)) = inputs.nodes.get(entity) else {
            return false;
        };
        let closes = inputs.closes(entity, rescan);
        if closes && !closed {
            self.commands.entity(entity).insert(ClosedSubtree);
            self.changes.settling.insert(entity);
        } else if !closes && closed {
            self.commands.entity(entity).remove::<ClosedSubtree>();
            self.changes.opened.insert(entity);
        }
        closes
    }

    /// Wakes what sleeps from `from` down (or beneath it only), and settles
    /// each node on the way: a node restyled in its sleep was not looked at.
    /// Nothing wakes beneath a node that still closes, unless `from` is kept
    /// awake: then nothing beneath it sleeps at all.
    ///
    /// With `walk_closed`, the closed nodes found are walked beneath once
    /// more this frame: what woke is somewhere it was not, or beneath a node
    /// that opened. Not when all that happened is that it is kept awake.
    fn wake_from(
        &mut self,
        inputs: &ClosedSubtreeInputs,
        from: Entity,
        inclusive: bool,
        walk_closed: bool,
    ) {
        let kept_awake = inputs.is_kept_awake(from);
        let mut stack: Vec<Entity> = if inclusive {
            vec![from]
        } else {
            inputs.children(from).collect()
        };
        while let Some(at) = stack.pop() {
            if !inputs.ui_entities.contains(at) {
                continue;
            }
            // Each entity once: a sleeper by being woken, another by being
            // settled.
            let first = match inputs.sleep_of(at) {
                Some(sleep) => self.wake(inputs, at, sleep),
                None => self.settled.insert(at),
            };
            if !first {
                continue;
            }
            if self.settle(inputs, at, true) {
                // A closed node beneath what woke may never have been walked
                // closed (it closed while the other hid it): it and the
                // closed nodes beneath it are walked once now.
                if walk_closed {
                    self.changes.settling.insert(at);
                    let mut beneath: Vec<Entity> = inputs.children(at).collect();
                    while let Some(at) = beneath.pop() {
                        if inputs.closed.contains(at) {
                            self.changes.settling.insert(at);
                        }
                        beneath.extend(inputs.children(at));
                    }
                }
                if kept_awake {
                    stack.extend(inputs.children(at));
                }
            } else {
                stack.extend(inputs.children(at));
            }
        }
    }

    /// Marks what is beneath `from` and is not marked yet. What sleeps
    /// already is not looked beneath: whatever arrives there is marked on
    /// its own. Nothing is marked beneath a node that is kept awake.
    fn mark_below(&mut self, inputs: &ClosedSubtreeInputs, from: Entity) {
        if inputs.is_kept_awake(from) {
            return;
        }
        let mut stack: Vec<Entity> = inputs.children(from).collect();
        while let Some(at) = stack.pop() {
            if self.mark(inputs, at) != Marking::Refused {
                stack.extend(inputs.children(at));
            }
        }
    }

    /// Marks `entity`, unless it sleeps already, woke or arrived this frame
    /// (the scans look at those first), is no UI entity, or is kept awake.
    /// The caller knows that nothing above `entity` keeps it awake.
    fn mark(&mut self, inputs: &ClosedSubtreeInputs, entity: Entity) -> Marking {
        if !inputs.ui_entities.contains(entity)
            || inputs.asleep.contains(entity)
            || self.changes.woken.contains_key(&entity)
            || self.arrived.contains(&entity)
            || inputs.kept.contains(entity)
        {
            return Marking::Refused;
        }
        // Something beneath it is kept awake, and it with that: not what
        // else is beneath it.
        if self.changes.above_kept.contains(&entity) {
            return Marking::Passed;
        }
        if !self.marked.insert(entity) {
            return Marking::Refused;
        }
        self.commands
            .entity(entity)
            .try_insert((InClosedSubtree { sleep: self.sleep }, TextUnwatched));
        Marking::Marked
    }
}

/// What [`Run::mark`] did with an entity.
#[derive(PartialEq, Eq)]
enum Marking {
    /// Marked: what is beneath it is to be marked too.
    Marked,
    /// Not marked, but what is beneath it is to be looked at.
    Passed,
    /// Not marked, nor anything beneath it.
    Refused,
}

/// Keeps [`ClosedSubtree`] on the nodes that close their subtrees and
/// [`InClosedSubtree`] on what is beneath them, and records this frame's
/// closings, openings and wakings in [`ClosedSubtreeChanges`].
pub fn update_closed_subtrees(
    mut inputs: ClosedSubtreeInputs,
    mut changes: ResMut<ClosedSubtreeChanges>,
    commands: Commands,
    rewatch: Option<ResMut<TextRewatch>>,
) {
    let changes = &mut *changes;
    changes.settling.clear();
    changes.opened.clear();
    changes.woken.clear();
    changes.woken_from_the_top.clear();
    let reparented = core::mem::take(&mut changes.reparented);
    let pending = core::mem::take(&mut changes.pending);
    let unparented: Vec<Entity> = inputs.unparented.read().collect();
    let unnoded: Vec<Entity> = inputs.unnoded.read().collect();
    let no_longer_kept: Vec<Entity> = inputs.no_longer_kept.read().collect();
    let inputs = &inputs;
    let mut run = Run {
        sleep: changes.sleeps.begun,
        changes,
        commands,
        rewatch,
        settled: EntityHashSet::default(),
        arrived: EntityHashSet::default(),
        marked: EntityHashSet::default(),
    };

    if !inputs.settings.0 {
        for entity in &inputs.closed {
            run.commands.entity(entity).remove::<ClosedSubtree>();
            run.changes.opened.insert(entity);
        }
        // From the top down, as `woken_from_the_top` promises.
        let depth = |entity: Entity| {
            core::iter::successors(inputs.parent(entity), |&at| inputs.parent(at)).count()
        };
        let mut asleep: Vec<(usize, Entity, u32)> = inputs
            .asleep
            .iter()
            .map(|(entity, mark)| (depth(entity), entity, mark.sleep))
            .collect();
        asleep.sort_unstable();
        for (_, entity, sleep) in asleep {
            run.wake(inputs, entity, sleep);
        }
        return;
    }

    let mut candidates: EntityHashSet = EntityHashSet::default();
    // Entities that came to where they are since the last run, and those of
    // them that are nodes given a new parent.
    let mut arrivals: Vec<Entity> = Vec::new();
    let mut moved_nodes: Vec<Entity> = Vec::new();

    // Each walk wakes from the top down, but a sleeper moved this frame may
    // be woken before what is now above it.
    let mut woken_out_of_order = false;

    // A sleeper given a new parent, made a root, or left with something
    // that is no node above it, is no longer where it fell asleep: it wakes,
    // with what sleeps beneath it. If it is beneath a closed node still, it
    // is marked again once the scans have looked at it.
    for entity in reparented {
        if inputs.asleep.contains(entity) {
            woken_out_of_order = true;
            run.wake_from(inputs, entity, true, true);
            arrivals.push(entity);
            if inputs.nodes.contains(entity) {
                moved_nodes.push(entity);
            }
        }
    }
    for &entity in &unparented {
        if inputs.asleep.contains(entity) {
            woken_out_of_order = true;
            run.wake_from(inputs, entity, true, true);
        }
    }
    for entity in unnoded {
        if let Some(sleep) = inputs.sleep_of(entity) {
            run.wake(inputs, entity, sleep);
        }
        for child in inputs.children(entity) {
            if inputs.asleep.contains(child) {
                woken_out_of_order = true;
                run.wake_from(inputs, child, true, true);
            }
        }
    }

    for (entity, node) in &inputs.restyled {
        candidates.insert(entity);
        if node.is_added() {
            arrivals.push(entity);
        }
    }
    for (entity, is_node) in &inputs.moved {
        if is_node {
            candidates.insert(entity);
            moved_nodes.push(entity);
        }
        arrivals.push(entity);
    }
    // What is kept awake ([`KeepSubtreeAwake`]). The nodes above one that
    // carries it are kept awake with it: worked out again when one is put on
    // or taken off, something has another parent, or skipping is turned on
    // (nothing was worked out while it was off).
    let mut pending_next: Vec<Entity> = Vec::new();
    let kept_changed = !no_longer_kept.is_empty() || !inputs.newly_kept.is_empty();
    if kept_changed
        || ((!inputs.kept.is_empty() || !run.changes.above_kept.is_empty())
            && !(arrivals.is_empty() && unparented.is_empty() && !inputs.settings.is_changed()))
    {
        let above_kept = inputs.above_kept();
        for &entity in &above_kept {
            if !run.changes.above_kept.contains(&entity)
                && let Some(sleep) = inputs.sleep_of(entity)
            {
                woken_out_of_order = true;
                run.wake(inputs, entity, sleep);
                run.settle(inputs, entity, true);
            }
        }
        // No longer above one: they sleep from the next run, if they are
        // beneath a closed node.
        pending_next.extend(
            run.changes
                .above_kept
                .iter()
                .filter(|entity| !above_kept.contains(*entity)),
        );
        run.changes.above_kept = above_kept;
    }
    // A node that came beneath a kept one brings what sleeps beneath it:
    // it wakes.
    for &entity in &arrivals {
        if inputs.is_kept_awake(entity) {
            woken_out_of_order = true;
            run.wake_from(inputs, entity, false, false);
        }
    }
    // Put on: what sleeps beneath it wakes, whatever closes beneath it.
    for entity in &inputs.newly_kept {
        woken_out_of_order = true;
        run.wake_from(inputs, entity, true, false);
    }
    // Taken off: it and what is beneath it sleep from the next run, if a
    // closed node is above them; and so does what is beneath each closed
    // node beneath it.
    for entity in no_longer_kept {
        if !inputs.ui_entities.contains(entity) || inputs.kept.contains(entity) {
            continue;
        }
        pending_next.push(entity);
        let mut beneath: Vec<Entity> = inputs.children(entity).collect();
        while let Some(at) = beneath.pop() {
            if inputs.closed.contains(at) {
                pending_next.push(at);
            }
            beneath.extend(inputs.children(at));
        }
    }

    candidates.extend(unparented);
    if inputs.settings.is_changed() {
        candidates.extend(inputs.all.iter());
    }
    // A node shown with `Visibility::Visible` beneath a closed hidden root
    // opens it.
    let mut rescan = EntityHashSet::default();
    for (entity, visibility) in &inputs.reshown {
        candidates.insert(entity);
        if *visibility == Visibility::Visible {
            let root = core::iter::successors(Some(entity), |&at| inputs.parent(at))
                .last()
                .unwrap_or(entity);
            rescan.insert(root);
            candidates.insert(root);
        }
    }

    for entity in candidates {
        if !run.settled.contains(&entity) && !run.changes.woken.contains_key(&entity) {
            run.settle(inputs, entity, rescan.contains(&entity));
        }
    }

    // What sleeps beneath a node that opened wakes. A closed node beneath
    // one that opened may never have been walked closed (it closed while the
    // other hid it): `wake_from` has it walked once now.
    let opened: Vec<Entity> = run.changes.opened.iter().copied().collect();
    for entity in opened {
        run.wake_from(inputs, entity, false, true);
    }

    if woken_out_of_order {
        run.changes
            .woken_from_the_top
            .sort_by_cached_key(|&entity| {
                core::iter::successors(inputs.parent(entity), |&at| inputs.parent(at)).count()
            });
    }

    // A node moved beneath a closed one still holds the geometry, clip and
    // stack index it had where it was: walk those closed nodes once more.
    for entity in moved_nodes {
        let closed: Vec<Entity> = inputs.closed_ancestors(entity).collect();
        run.changes.settling.extend(closed);
    }
    // And what arrived beneath a closed node sleeps from the next run on,
    // when every scan has looked at it where it is (unless it is kept awake,
    // which that run finds).
    for entity in arrivals {
        if run.beneath_closed(inputs, entity) {
            run.arrived.insert(entity);
            pending_next.push(entity);
        }
    }

    // What was walked closed a frame ago, or arrived beneath a closed node
    // then, has been seen by every scan since: it sleeps now.
    for entity in pending {
        if run.closed_now(inputs, entity) {
            run.mark_below(inputs, entity);
        }
        if run.beneath_closed(inputs, entity)
            && !inputs.is_kept_awake(entity)
            && run.mark(inputs, entity) != Marking::Refused
        {
            run.mark_below(inputs, entity);
        }
    }

    pending_next.extend(run.changes.settling.iter().copied());
    run.changes.pending = pending_next;
    // The marks of this run are one sleep: every scan's last look at them
    // was its last run.
    let sleeps = &mut run.changes.sleeps;
    if !run.marked.is_empty() {
        sleeps.begun += 1;
    }
    // Now and then, which of the sleeps are not over: a scan keeps a tick
    // for each, and forgets the others.
    if sleeps.begun - sleeps.counted_at >= SLEEPS_BETWEEN_COUNTS {
        sleeps.live.clear();
        sleeps
            .live
            .extend(inputs.asleep.iter().map(|(_, mark)| mark.sleep));
        // The marks of this run are not on yet.
        if !run.marked.is_empty() {
            sleeps.live.push(run.sleep);
        }
        sleeps.live.sort_unstable();
        sleeps.live.dedup();
        sleeps.counted_at = sleeps.begun;
    }
    if let Some(rewatch) = &mut run.rewatch
        && rewatch.sleeps != *sleeps
    {
        rewatch.sleeps.clone_from(sleeps);
    }
}

/// Notes a sleeper given a new parent: nothing scans what sleeps for a
/// changed [`ChildOf`], and [`update_closed_subtrees`] wakes it.
pub(crate) fn note_reparented_sleeper(
    event: On<Insert<ChildOf>>,
    asleep: Query<(), With<InClosedSubtree>>,
    mut changes: ResMut<ClosedSubtreeChanges>,
) {
    if asleep.contains(event.entity) {
        changes.reparented.push(event.entity);
    }
}

/// Brings what woke this frame back in line with what
/// [`HierarchyPropagatePlugin`](bevy_app::HierarchyPropagatePlugin) propagates:
/// the plugin is filtered `Without<InClosedSubtree>`, so a value that changed
/// above a sleeper, or a sleeper given another parent, left it with what it
/// had.
///
/// Each woken entity is compared with its parent and only a difference is
/// written; the plugin's own systems, which run after this one, then see the
/// entity as they see any other.
pub fn repropagate_woken<C: Component + Clone + PartialEq>(
    changes: Res<ClosedSubtreeChanges>,
    state: Query<(
        Option<&Inherited<C>>,
        Option<&C>,
        Has<Propagate<C>>,
        Has<PropagateStop<C>>,
        Has<PropagateOver<C>>,
        Option<&ChildOf>,
    )>,
    mut commands: Commands,
    mut rewritten: Local<EntityHashMap<Option<C>>>,
) {
    // What this run gives an entity in place of what it holds: looked up for
    // a parent, which comes before its children.
    rewritten.clear();
    // The last parent looked at, with what its children inherit from it:
    // siblings come one after another.
    let mut last_parent: Option<(Entity, Option<&C>)> = None;
    for &entity in &changes.woken_from_the_top {
        let Ok((inherited, output, is_source, _, is_passed_over, child_of)) = state.get(entity)
        else {
            continue;
        };
        let current = inherited.map(|inherited| &inherited.0);
        // What a parent passes to its children, as it holds it now.
        let passes = |parent: Entity| {
            let (inherited, _, _, stops, ..) = state.get(parent).ok()?;
            if stops {
                None
            } else {
                inherited.map(|inherited| &inherited.0)
            }
        };
        let want = if is_source {
            // `update_source` is not filtered: a source holds its own value.
            current
        } else if let Some(parent) = child_of.map(ChildOf::parent) {
            if rewritten.is_empty() {
                match last_parent {
                    Some((last, passed)) if last == parent => passed,
                    _ => {
                        let passed = passes(parent);
                        last_parent = Some((parent, passed));
                        passed
                    }
                }
            } else {
                match rewritten.get(&parent) {
                    Some(_) if state.get(parent).is_ok_and(|parent| parent.3) => None,
                    Some(rewritten) => rewritten.as_ref(),
                    None => passes(parent),
                }
            }
        } else {
            None
        };
        match want {
            // An insert of the value it holds still marks it changed, which
            // is how the output is written again where only that is stale.
            Some(value) if want != current || (!is_passed_over && output != Some(value)) => {
                commands.entity(entity).try_insert(Inherited(value.clone()));
            }
            None if current.is_some() => {
                commands.entity(entity).try_remove::<Inherited<C>>();
            }
            _ => {}
        }
        if want != current {
            let want = want.cloned();
            rewritten.insert(entity, want);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ClosedSubtree, SkipClosedSubtrees};
    use crate::{
        layout::{clipping::update_clipping_system, ui_surface::UiSurface},
        prelude::*,
        stack::ui_stack_system,
        sync_font_size_to_em_size, ui_layout_system,
        update::propagate_ui_target_cameras,
        CalculatedClip, ClosedSubtreeChanges, UiStack,
    };
    use bevy_app::{App, HierarchyPropagatePlugin, PostUpdate, PropagateSet, TaskPoolPlugin};
    use bevy_camera::{
        visibility::Visibility, Camera, Camera2d, ComputedCameraValues, RenderTargetInfo, Viewport,
    };
    use bevy_ecs::prelude::*;
    use bevy_math::{UVec2, Vec2};
    use bevy_text::RemSize;
    use bevy_utils::prelude::default;

    fn app(skip: bool) -> App {
        let mut app = App::new();
        app.add_plugins(TaskPoolPlugin::default());
        app.add_plugins(HierarchyPropagatePlugin::<ComputedUiTargetCamera>::new(
            PostUpdate,
        ));
        app.add_plugins(HierarchyPropagatePlugin::<ComputedUiRenderTargetInfo>::new(
            PostUpdate,
        ));
        app.init_resource::<UiScale>();
        app.init_resource::<UiSurface>();
        app.init_resource::<UiStack>();
        app.init_resource::<bevy_text::TextPipeline>();
        app.init_resource::<bevy_text::FontCx>();
        app.init_resource::<RemSize>();
        app.init_resource::<bevy_text::ScaleCx>();
        app.init_resource::<ClosedSubtreeChanges>();
        app.insert_resource(SkipClosedSubtrees(skip));
        app.add_systems(
            PostUpdate,
            (
                ApplyDeferred,
                super::update_closed_subtrees,
                ApplyDeferred,
                propagate_ui_target_cameras,
                sync_font_size_to_em_size,
                ui_layout_system,
                ui_stack_system,
                update_clipping_system,
                ApplyDeferred,
            )
                .chain(),
        );
        for set in [
            PropagateSet::<ComputedUiTargetCamera>::default().intern(),
            PropagateSet::<ComputedUiRenderTargetInfo>::default().intern(),
        ] {
            app.configure_sets(
                PostUpdate,
                set.after(propagate_ui_target_cameras)
                    .before(ui_layout_system),
            );
        }
        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::new(800, 600),
                        scale_factor: 1.,
                    }),
                    ..default()
                },
                viewport: Some(Viewport {
                    physical_size: UVec2::new(800, 600),
                    ..default()
                }),
                ..default()
            },
        ));
        app
    }

    /// A screen: a column with a clipping panel holding two rows.
    #[derive(Clone, Copy)]
    struct Screen {
        root: Entity,
        panel: Entity,
        row: Entity,
        cell: Entity,
    }

    fn screen(world: &mut World, left: f32) -> Screen {
        let cell = world
            .spawn(Node {
                width: Val::Px(30.),
                height: Val::Px(20.),
                ..default()
            })
            .id();
        let row = world
            .spawn(Node {
                width: Val::Px(200.),
                height: Val::Px(40.),
                padding: UiRect::all(Val::Px(4.)),
                ..default()
            })
            .add_child(cell)
            .id();
        let other = world
            .spawn(Node {
                width: Val::Px(120.),
                height: Val::Px(40.),
                ..default()
            })
            .id();
        let panel = world
            .spawn(Node {
                flex_direction: FlexDirection::Column,
                width: Val::Px(150.),
                height: Val::Px(60.),
                overflow: Overflow::clip(),
                ..default()
            })
            .add_children(&[row, other])
            .id();
        let root = world
            .spawn(Node {
                position_type: PositionType::Absolute,
                left: Val::Px(left),
                width: Val::Px(400.),
                height: Val::Px(300.),
                ..default()
            })
            .add_child(panel)
            .id();
        Screen {
            root,
            panel,
            row,
            cell,
        }
    }

    fn geometry(world: &World, entity: Entity) -> (Vec2, Vec2, Option<CalculatedClip>) {
        (
            world.get::<UiGlobalTransform>(entity).unwrap().translation,
            world.get::<ComputedNode>(entity).unwrap().size(),
            world.get::<CalculatedClip>(entity).cloned(),
        )
    }

    fn stacked(world: &World, entity: Entity) -> bool {
        world.resource::<UiStack>().uinodes.contains(&entity)
    }

    fn closed(world: &World, entity: Entity) -> bool {
        world.get::<ClosedSubtree>(entity).is_some()
    }

    #[test]
    fn a_hidden_root_is_skipped_and_its_first_shown_frame_is_laid_out() {
        let mut app = app(true);
        let shown = screen(app.world_mut(), 0.);
        let hidden = screen(app.world_mut(), 0.);
        app.update();
        app.world_mut()
            .entity_mut(hidden.root)
            .insert(Visibility::Hidden);
        app.update();
        assert!(closed(app.world(), hidden.root));
        assert!(!closed(app.world(), shown.root));
        // The root is stacked, nothing beneath it: picking and focus walk the
        // stack.
        assert!(stacked(app.world(), hidden.root));
        assert!(!stacked(app.world(), hidden.panel));
        assert!(!stacked(app.world(), hidden.cell));
        assert!(stacked(app.world(), shown.cell));

        // Changed in both while hidden: the hidden one is not laid out.
        let was = geometry(app.world(), hidden.cell);
        for s in [shown, hidden] {
            app.world_mut().get_mut::<Node>(s.row).unwrap().padding = UiRect::all(Val::Px(9.));
        }
        app.update();
        app.update();
        assert_eq!(geometry(app.world(), hidden.cell), was);
        assert_ne!(geometry(app.world(), shown.cell), was);

        // Shown: laid out, clipped and stacked that very frame.
        *app.world_mut().get_mut::<Visibility>(hidden.root).unwrap() = Visibility::Inherited;
        app.update();
        assert!(!closed(app.world(), hidden.root));
        for (a, b) in [
            (shown.panel, hidden.panel),
            (shown.row, hidden.row),
            (shown.cell, hidden.cell),
        ] {
            assert_eq!(geometry(app.world(), a), geometry(app.world(), b));
            assert!(stacked(app.world(), b));
        }
    }

    #[test]
    fn a_collapsed_subtree_settles_to_nothing_then_opens_laid_out() {
        let mut app = app(true);
        let s = screen(app.world_mut(), 0.);
        let reference = screen(app.world_mut(), 0.);
        app.update();
        for at in [s.row, reference.row] {
            app.world_mut().get_mut::<Node>(at).unwrap().display = Display::None;
        }
        app.update();
        assert!(closed(app.world(), s.row));
        // The frame it closed, what is beneath it was walked: no size, and
        // fully clipped, exactly as bevy_ui leaves a collapsed subtree.
        let (_, size, clip) = geometry(app.world(), s.cell);
        assert_eq!(size, Vec2::ZERO);
        assert_eq!(clip, Some(CalculatedClip::FullyClipped));
        assert!(!stacked(app.world(), s.cell));

        // A node spawned deep in it while collapsed, then the whole lot shown.
        let late = app
            .world_mut()
            .spawn(Node {
                width: Val::Px(10.),
                height: Val::Px(10.),
                ..default()
            })
            .id();
        app.world_mut().entity_mut(s.cell).add_child(late);
        app.update();
        app.update();
        app.world_mut().get_mut::<Node>(s.row).unwrap().display = Display::Flex;
        app.update();
        let (_, size, _) = geometry(app.world(), late);
        assert_eq!(size, Vec2::splat(10.));
        assert!(stacked(app.world(), late));
        assert_ne!(geometry(app.world(), s.cell).1, Vec2::ZERO);
        assert!(stacked(app.world(), s.cell));
    }

    #[test]
    fn a_node_moved_beneath_a_closed_one_is_left_with_nothing() {
        let mut app = app(true);
        let s = screen(app.world_mut(), 0.);
        let other = screen(app.world_mut(), 0.);
        app.update();
        app.world_mut().get_mut::<Node>(s.row).unwrap().display = Display::None;
        app.update();
        app.update();
        app.world_mut().entity_mut(s.row).add_child(other.cell);
        app.update();
        let (_, size, clip) = geometry(app.world(), other.cell);
        assert_eq!(size, Vec2::ZERO);
        assert_eq!(clip, Some(CalculatedClip::FullyClipped));
        assert!(!stacked(app.world(), other.cell));
    }

    #[test]
    fn a_collapsed_node_closed_while_its_root_hid_is_walked_when_the_root_opens() {
        let mut app = app(true);
        let s = screen(app.world_mut(), 0.);
        app.update();
        app.world_mut()
            .entity_mut(s.root)
            .insert(Visibility::Hidden);
        app.update();
        app.world_mut().get_mut::<Node>(s.row).unwrap().display = Display::None;
        app.update();
        app.update();
        *app.world_mut().get_mut::<Visibility>(s.root).unwrap() = Visibility::Inherited;
        app.update();
        let (_, size, clip) = geometry(app.world(), s.cell);
        assert_eq!(size, Vec2::ZERO);
        assert_eq!(clip, Some(CalculatedClip::FullyClipped));
        assert!(stacked(app.world(), s.row));
        assert!(!stacked(app.world(), s.cell));
    }

    #[test]
    fn a_visible_node_beneath_a_hidden_root_keeps_it_open() {
        let mut app = app(true);
        let s = screen(app.world_mut(), 0.);
        app.update();
        app.world_mut()
            .entity_mut(s.cell)
            .insert(Visibility::Visible);
        app.world_mut()
            .entity_mut(s.root)
            .insert(Visibility::Hidden);
        app.update();
        assert!(!closed(app.world(), s.root));
        assert!(stacked(app.world(), s.cell));

        // Shown through only after the root closed: it opens again.
        *app.world_mut().get_mut::<Visibility>(s.cell).unwrap() = Visibility::Inherited;
        *app.world_mut().get_mut::<Visibility>(s.root).unwrap() = Visibility::Inherited;
        app.update();
        *app.world_mut().get_mut::<Visibility>(s.root).unwrap() = Visibility::Hidden;
        app.update();
        assert!(closed(app.world(), s.root));
        *app.world_mut().get_mut::<Visibility>(s.cell).unwrap() = Visibility::Visible;
        app.update();
        assert!(!closed(app.world(), s.root));
        assert!(stacked(app.world(), s.cell));
    }

    /// Everything displayed is laid out, clipped and stacked exactly as
    /// without skipping, through closings, openings and edits.
    #[test]
    fn what_is_displayed_is_unchanged() {
        let mut apps = [app(true), app(false)];
        let mut screens = Vec::new();
        for app in &mut apps {
            let s: Vec<Screen> = (0..4)
                .map(|i| screen(app.world_mut(), 50. * i as f32))
                .collect();
            app.update();
            screens = s;
        }
        let steps: [&dyn Fn(&mut World, &[Screen]); 6] = [
            &|w, s| {
                w.entity_mut(s[1].root).insert(Visibility::Hidden);
            },
            &|w, s| w.get_mut::<Node>(s[2].row).unwrap().display = Display::None,
            &|w, s| {
                for x in s {
                    w.get_mut::<Node>(x.row).unwrap().width = Val::Px(260.);
                }
            },
            &|w, s| {
                *w.get_mut::<Visibility>(s[1].root).unwrap() = Visibility::Inherited;
            },
            &|w, s| {
                w.entity_mut(s[3].root).insert(Visibility::Hidden);
                w.get_mut::<Node>(s[2].row).unwrap().display = Display::Flex;
            },
            &|w, s| {
                for x in s {
                    w.get_mut::<Node>(x.panel).unwrap().height = Val::Px(30.);
                }
            },
        ];
        for step in steps {
            for app in &mut apps {
                step(app.world_mut(), &screens);
                app.update();
            }
            let [skipping, reference] = &mut apps;
            let mut displayed = Vec::new();
            for s in &screens {
                if skipping.world().get::<Visibility>(s.root) == Some(&Visibility::Hidden) {
                    displayed.push(s.root);
                    continue;
                }
                displayed.extend([s.root, s.panel]);
                if skipping.world().get::<Node>(s.row).unwrap().display != Display::None {
                    displayed.extend([s.row, s.cell]);
                } else {
                    displayed.push(s.row);
                }
            }
            for &e in &displayed {
                assert_eq!(
                    geometry(skipping.world(), e),
                    geometry(reference.world(), e),
                    "{e}"
                );
            }
            let order = |world: &World| -> Vec<Entity> {
                world
                    .resource::<UiStack>()
                    .uinodes
                    .iter()
                    .copied()
                    .filter(|e| displayed.contains(e))
                    .collect()
            };
            assert_eq!(order(skipping.world()), order(reference.world()));
        }
    }

    /// What sleeps beneath a closed node, in the whole of `UiPlugin`'s
    /// schedule: every scan that leaves the sleepers out, and what each owes
    /// one that wakes.
    mod sleeping {
        use crate::{
            prelude::*,
            widget::{ImageNodeSize, TextNodeFlags},
            CalculatedClip, ClosedSubtree, ClosedSubtreeChanges, ComputedStackIndex, ContentSize,
            ExternalLayout, InClosedSubtree, KeepSubtreeAwake, SkipClosedSubtrees, UiClipAudit,
            UiPlugin, UiStack, UiStackAudit, UiSystems,
        };
        use bevy_a11y::AccessibilityNode;
        use bevy_app::{App, PostUpdate, TaskPoolPlugin};
        use bevy_asset::{AssetApp, AssetId, AssetPlugin, Assets, Handle};
        use bevy_camera::{
            visibility::{InheritedVisibility, Visibility},
            Camera, Camera2d, ComputedCameraValues, RenderTargetInfo, Viewport,
        };
        use bevy_color::Color;
        use bevy_ecs::{change_detection::Tick, entity::EntityHashSet, prelude::*};
        use bevy_image::{Image, TextureAtlasLayout};
        use bevy_math::{Affine2, Rect, UVec2, Vec2};
        use bevy_text::{
            ComputedTextBlock, EmSize, Font, FontSize, TextFont, TextLayoutInfo, TextSpan,
            TextUnwatched,
        };
        use bevy_utils::prelude::default;

        fn app(skip: bool) -> App {
            let mut app = App::new();
            app.add_plugins((
                TaskPoolPlugin::default(),
                AssetPlugin::default(),
                bevy_time::TimePlugin,
                bevy_input::InputPlugin,
            ));
            app.init_asset::<Image>()
                .init_asset::<TextureAtlasLayout>()
                .add_plugins(bevy_text::TextPlugin);
            #[cfg(feature = "bevy_picking")]
            app.add_plugins((bevy_picking::PickingPlugin, bevy_picking::InteractionPlugin));
            app.add_plugins(UiPlugin);
            app.add_systems(PostUpdate, propagate_visibility.before(UiSystems::Prepare));
            app.world_mut()
                .resource_mut::<Assets<Font>>()
                .insert(
                    AssetId::default(),
                    Font::from_bytes(
                        include_bytes!("../../bevy_text/src/FiraMono-subset.ttf").to_vec(),
                    ),
                )
                .unwrap();
            app.insert_resource(SkipClosedSubtrees(skip));
            // The stack and the clips follow what changed: every frame of
            // every test here is checked against a build of everything.
            app.insert_resource(UiStackAudit {
                check: true,
                ..default()
            });
            app.insert_resource(UiClipAudit {
                check: true,
                ..default()
            });
            app.world_mut().spawn((Camera2d, camera(1.)));
            app
        }

        fn camera(scale_factor: f32) -> Camera {
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::new(800, 600),
                        scale_factor,
                    }),
                    ..default()
                },
                viewport: Some(Viewport {
                    physical_size: UVec2::new(800, 600),
                    ..default()
                }),
                ..default()
            }
        }

        /// A screen: a root, a panel, and in it a text with a span, an
        /// image and a bordered box.
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Screen {
            root: Entity,
            panel: Entity,
            label: Entity,
            span: Entity,
            icon: Entity,
            cell: Entity,
        }

        impl Screen {
            fn beneath_root(&self) -> [Entity; 5] {
                [self.panel, self.label, self.span, self.icon, self.cell]
            }

            fn beneath_panel(&self) -> [Entity; 4] {
                [self.label, self.span, self.icon, self.cell]
            }
        }

        /// Stands in for `bevy_camera`'s visibility propagation, whose
        /// plugin wants the mesh assets.
        fn propagate_visibility(
            roots: Query<Entity, (With<Node>, Without<ChildOf>)>,
            children: Query<&Children>,
            mut nodes: Query<(&Visibility, &mut InheritedVisibility)>,
        ) {
            let mut stack: Vec<(Entity, bool)> = roots.iter().map(|root| (root, true)).collect();
            while let Some((entity, parent_visible)) = stack.pop() {
                let Ok((visibility, mut inherited)) = nodes.get_mut(entity) else {
                    continue;
                };
                let visible = match visibility {
                    Visibility::Inherited => parent_visible,
                    Visibility::Visible => true,
                    Visibility::Hidden => false,
                };
                if inherited.get() != visible {
                    *inherited = if visible {
                        InheritedVisibility::VISIBLE
                    } else {
                        InheritedVisibility::HIDDEN
                    };
                }
                if let Ok(below) = children.get(entity) {
                    stack.extend(below.iter().map(|child| (child, visible)));
                }
            }
        }

        fn image(world: &mut World, size: u32) -> Handle<Image> {
            let mut image = Image::default();
            image.texture_descriptor.size.width = size;
            image.texture_descriptor.size.height = size;
            world.resource_mut::<Assets<Image>>().add(image)
        }

        fn screen(world: &mut World, left: f32) -> Screen {
            let picture = image(world, 8);
            let span = world.spawn(TextSpan::new(" there")).id();
            let label = world.spawn(Text::new("hello")).add_child(span).id();
            let icon = world.spawn(ImageNode::new(picture)).id();
            let cell = world
                .spawn(Node {
                    width: Val::Px(30.),
                    height: Val::Px(20.),
                    border: UiRect::all(Val::Px(2.)),
                    ..default()
                })
                .id();
            let panel = world
                .spawn(Node {
                    flex_direction: FlexDirection::Column,
                    width: Val::Px(300.),
                    height: Val::Px(200.),
                    overflow: Overflow::clip(),
                    ..default()
                })
                .add_children(&[label, icon, cell])
                .id();
            let root = world
                .spawn(Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(left),
                    width: Val::Px(400.),
                    height: Val::Px(300.),
                    ..default()
                })
                .add_child(panel)
                .id();
            Screen {
                root,
                panel,
                label,
                span,
                icon,
                cell,
            }
        }

        fn sleeps(world: &World, entity: Entity) -> bool {
            let sleeps = world.get::<InClosedSubtree>(entity).is_some();
            // The two halves of the mark go on and come off together.
            assert_eq!(sleeps, world.get::<TextUnwatched>(entity).is_some());
            sleeps
        }

        fn woke(world: &World, entity: Entity) -> bool {
            world
                .resource::<ClosedSubtreeChanges>()
                .woke(entity)
                .is_some()
        }

        fn hide(world: &mut World, entity: Entity) {
            world.entity_mut(entity).insert(Visibility::Hidden);
        }

        fn show(world: &mut World, entity: Entity) {
            world.entity_mut(entity).insert(Visibility::Inherited);
        }

        fn collapse(world: &mut World, entity: Entity) {
            world.get_mut::<Node>(entity).unwrap().display = Display::None;
        }

        fn expand(world: &mut World, entity: Entity) {
            world.get_mut::<Node>(entity).unwrap().display = Display::Flex;
        }

        /// The tick `T` was last written at on `entity`: the work a system
        /// did there leaves its tick.
        fn written<T: Component>(world: &World, entity: Entity) -> Tick {
            world
                .entity(entity)
                .get_change_ticks::<T>()
                .unwrap_or_else(|| panic!("{entity} has no such component"))
                .changed
        }

        #[test]
        fn what_is_beneath_a_closed_node_sleeps_from_the_frame_after_it_closed() {
            let mut app = app(true);
            let hidden = screen(app.world_mut(), 0.);
            let collapsed = screen(app.world_mut(), 0.);
            let open = screen(app.world_mut(), 0.);
            app.update();
            for s in [hidden, collapsed, open] {
                for entity in s.beneath_root() {
                    assert!(!sleeps(app.world(), entity));
                }
            }

            hide(app.world_mut(), hidden.root);
            collapse(app.world_mut(), collapsed.panel);
            app.update();
            // The frame they close they are walked closed, and every scan
            // sees them once more: nothing sleeps yet.
            assert!(app.world().get::<ClosedSubtree>(hidden.root).is_some());
            assert!(app.world().get::<ClosedSubtree>(collapsed.panel).is_some());
            for s in [hidden, collapsed, open] {
                for entity in s.beneath_root() {
                    assert!(!sleeps(app.world(), entity));
                }
            }

            app.update();
            // The closed node itself does not sleep, nor what is above it;
            // everything beneath it does, the span included.
            assert!(!sleeps(app.world(), hidden.root));
            for entity in hidden.beneath_root() {
                assert!(sleeps(app.world(), entity), "{entity}");
            }
            assert!(!sleeps(app.world(), collapsed.root));
            assert!(!sleeps(app.world(), collapsed.panel));
            for entity in collapsed.beneath_panel() {
                assert!(sleeps(app.world(), entity), "{entity}");
            }
            for entity in open.beneath_root() {
                assert!(!sleeps(app.world(), entity));
            }
            app.update();
            assert!(app.world().resource::<ClosedSubtreeChanges>().none_woke());

            show(app.world_mut(), hidden.root);
            expand(app.world_mut(), collapsed.panel);
            app.update();
            for (s, beneath) in [
                (hidden, &hidden.beneath_root()[..]),
                (collapsed, &collapsed.beneath_panel()[..]),
            ] {
                assert!(!woke(app.world(), s.root));
                for &entity in beneath {
                    assert!(!sleeps(app.world(), entity), "{entity}");
                    assert!(woke(app.world(), entity), "{entity}");
                }
            }
            app.update();
            assert!(app.world().resource::<ClosedSubtreeChanges>().none_woke());
        }

        /// What a frame leaves on a node that anything later reads.
        fn state(world: &World, entity: Entity) -> String {
            let e = world.entity(entity);
            format!(
                "{:?}",
                (
                    e.get::<ComputedNode>(),
                    e.get::<UiGlobalTransform>(),
                    e.get::<CalculatedClip>(),
                    e.get::<EmSize>(),
                    e.get::<ComputedUiTargetCamera>(),
                    e.get::<ComputedUiRenderTargetInfo>(),
                    e.get::<ImageNodeSize>(),
                    e.get::<TextNodeFlags>(),
                    e.get::<TextLayoutInfo>().map(|info| (
                        info.size,
                        info.glyphs.len(),
                        info.run_geometry.len()
                    )),
                    e.get::<ComputedTextBlock>()
                        .map(|block| block.entities().len()),
                    e.get::<InheritedVisibility>(),
                )
            )
        }

        fn closed_above(world: &World, entity: Entity) -> bool {
            core::iter::successors(world.get::<ChildOf>(entity), |at| {
                world.get::<ChildOf>(at.parent())
            })
            .any(|at| world.get::<ClosedSubtree>(at.parent()).is_some())
        }

        /// Asserts that every node of `skipping` not beneath a closed node (or
        /// every node, with `all`) is as it is in `reference`, and stacked
        /// in the same order. A closed root is not compared either: nothing
        /// of it is laid out until it opens.
        fn assert_same(skipping: &mut App, reference: &mut App, all: bool, step: &str) {
            let nodes: Vec<Entity> = skipping
                .world_mut()
                .query_filtered::<Entity, With<Node>>()
                .iter(skipping.world())
                .collect();
            let mut compared = EntityHashSet::default();
            for entity in nodes {
                let closed_root = skipping.world().get::<ClosedSubtree>(entity).is_some()
                    && skipping.world().get::<ChildOf>(entity).is_none();
                if !all && (closed_root || closed_above(skipping.world(), entity)) {
                    continue;
                }
                compared.insert(entity);
                assert_eq!(
                    state(skipping.world(), entity),
                    state(reference.world(), entity),
                    "{entity} after {step}"
                );
            }
            let order = |world: &World| -> Vec<Entity> {
                world
                    .resource::<UiStack>()
                    .uinodes
                    .iter()
                    .copied()
                    .filter(|entity| compared.contains(entity))
                    .collect()
            };
            assert_eq!(
                order(skipping.world()),
                order(reference.world()),
                "after {step}"
            );
        }

        /// Two apps given the same steps, one skipping and one not: the
        /// second is what the first has to equal.
        struct Pair {
            skipping: App,
            reference: App,
        }

        impl Pair {
            fn new() -> Self {
                Self {
                    skipping: app(true),
                    reference: app(false),
                }
            }

            fn each<T: PartialEq + core::fmt::Debug>(
                &mut self,
                mut step: impl FnMut(&mut World) -> T,
            ) -> T {
                let a = step(self.skipping.world_mut());
                let b = step(self.reference.world_mut());
                assert_eq!(a, b);
                a
            }

            fn update(&mut self) {
                self.skipping.update();
                self.reference.update();
            }

            /// Asserts that what is displayed is the same in both.
            fn same_displayed(&mut self, step: &str) {
                assert_same(&mut self.skipping, &mut self.reference, false, step);
            }

            /// Asserts that everything is the same in both.
            fn same(&mut self, step: &str) {
                assert_same(&mut self.skipping, &mut self.reference, true, step);
            }
        }

        fn closed_screen(pair: &mut Pair, by_display: bool) -> Screen {
            let s = pair.each(|world| screen(world, 0.));
            pair.update();
            pair.each(|world| {
                if by_display {
                    collapse(world, s.panel);
                } else {
                    hide(world, s.root);
                }
            });
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), s.label));
            assert!(!sleeps(pair.reference.world(), s.label));
            s
        }

        fn open_screen(pair: &mut Pair, s: Screen, by_display: bool) {
            pair.each(|world| {
                if by_display {
                    expand(world, s.panel);
                } else {
                    show(world, s.root);
                }
            });
        }

        /// `measure_text_system`: a text written in its sleep is measured the
        /// frame it wakes, and one that was not is not measured again.
        #[test]
        fn a_text_written_in_its_sleep_is_measured_when_it_wakes_and_no_other() {
            for by_display in [false, true] {
                let mut pair = Pair::new();
                let s = closed_screen(&mut pair, by_display);
                let other = pair.each(|world| {
                    let other = world.spawn(Text::new("unchanged")).id();
                    world.entity_mut(s.panel).add_child(other);
                    other
                });
                pair.update();
                pair.update();
                pair.update();
                let world = pair.skipping.world();
                assert!(sleeps(world, other));
                // A measure is set in `ContentSize` by nothing else.
                let before = [s.label, other].map(|text| written::<ContentSize>(world, text));

                pair.each(|world| {
                    world.get_mut::<Text>(s.label).unwrap().0 = "a longer text".into();
                });
                pair.update();
                pair.update();
                // Asleep, nothing measures it.
                let world = pair.skipping.world();
                assert_eq!(written::<ContentSize>(world, s.label), before[0]);
                assert_ne!(
                    written::<ContentSize>(pair.reference.world(), s.label),
                    written::<ContentSize>(world, s.label)
                );

                open_screen(&mut pair, s, by_display);
                pair.update();
                pair.same("opening");
                let world = pair.skipping.world();
                assert_ne!(written::<ContentSize>(world, s.label), before[0]);
                // The text nobody wrote was not shaped again.
                assert_eq!(written::<ContentSize>(world, other), before[1]);
            }
        }

        /// What is written between a scan's last look and the mark going on
        /// (the frame after the subtree closed, before that frame's scans) is
        /// written in its sleep too: each scan compares with its own last
        /// look, not with when the mark went on.
        #[test]
        fn what_is_written_just_before_it_falls_asleep_is_seen_when_it_wakes() {
            for by_display in [false, true] {
                let mut pair = Pair::new();
                let s = pair.each(|world| screen(world, 0.));
                pair.update();
                pair.each(|world| {
                    if by_display {
                        collapse(world, s.panel);
                    } else {
                        hide(world, s.root);
                    }
                });
                pair.update();
                assert!(!sleeps(pair.skipping.world(), s.label));
                let measured = written::<ContentSize>(pair.skipping.world(), s.label);
                pair.each(|world| {
                    world.get_mut::<Text>(s.label).unwrap().0 = "written late".into();
                    world.get_mut::<TextSpan>(s.span).unwrap().0 = " and its span".into();
                    world.get_mut::<TextFont>(s.label).unwrap().font_size = FontSize::Px(33.);
                    world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(77.);
                    let larger = image(world, 32);
                    world.get_mut::<ImageNode>(s.icon).unwrap().image = larger;
                });
                pair.update();
                // It fell asleep with all of that unseen.
                assert!(sleeps(pair.skipping.world(), s.label));
                assert_eq!(
                    written::<ContentSize>(pair.skipping.world(), s.label),
                    measured
                );
                pair.update();
                open_screen(&mut pair, s, by_display);
                pair.update();
                pair.same("opening");
                let world = pair.skipping.world();
                assert_ne!(written::<ContentSize>(world, s.label), measured);
                assert_eq!(world.get::<EmSize>(s.label).unwrap().0, 33.);
                assert_eq!(
                    world.get::<ImageNodeSize>(s.icon).unwrap().size(),
                    UVec2::splat(32)
                );
                assert_eq!(world.get::<ComputedNode>(s.cell).unwrap().size().x, 77.);
            }
        }

        /// `detect_text_needs_rerender`: a span or a font written in its sleep
        /// has its block measured the frame it wakes, and no other block.
        #[test]
        fn a_span_written_in_its_sleep_has_its_block_measured_when_it_wakes() {
            let edits: [&dyn Fn(&mut World, Screen); 4] = [
                &|world, s| {
                    world.get_mut::<TextSpan>(s.span).unwrap().0 = " everybody".into();
                },
                &|world, s| {
                    world.get_mut::<TextFont>(s.span).unwrap().font_size = FontSize::Px(31.);
                },
                &|world, s| {
                    world.get_mut::<TextFont>(s.label).unwrap().font_size = FontSize::Px(31.);
                },
                &|world, s| {
                    let span = world.spawn(TextSpan::new(" and more")).id();
                    world.entity_mut(s.label).add_child(span);
                },
            ];
            for edit in edits {
                let mut pair = Pair::new();
                let s = closed_screen(&mut pair, false);
                let other = pair.each(|world| {
                    let span = world.spawn(TextSpan::new(" span")).id();
                    let other = world.spawn(Text::new("unchanged")).add_child(span).id();
                    world.entity_mut(s.panel).add_child(other);
                    other
                });
                pair.update();
                pair.update();
                pair.update();
                let before = [s.label, other]
                    .map(|text| written::<ContentSize>(pair.skipping.world(), text));

                pair.each(|world| edit(world, s));
                pair.update();
                pair.update();
                pair.update();
                assert_eq!(
                    written::<ContentSize>(pair.skipping.world(), s.label),
                    before[0]
                );

                open_screen(&mut pair, s, false);
                pair.update();
                pair.same("opening");
                let world = pair.skipping.world();
                assert_ne!(written::<ContentSize>(world, s.label), before[0]);
                assert_eq!(written::<ContentSize>(world, other), before[1]);
            }
        }

        /// `text_system`: a text beneath a hidden root, which keeps its
        /// geometry, is not laid out again for having been closed; one whose
        /// box changed in its sleep is.
        #[test]
        fn a_text_is_laid_out_again_only_if_something_of_it_changed_in_its_sleep() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let before = written::<TextLayoutInfo>(pair.skipping.world(), s.label);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening unchanged");
            assert_eq!(
                written::<TextLayoutInfo>(pair.skipping.world(), s.label),
                before
            );

            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), s.label));
            // Its owner gives it another box while it sleeps.
            pair.each(|world| {
                world.entity_mut(s.label).insert(ExternalLayout);
            });
            pair.update();
            pair.each(|world| {
                world.get_mut::<ComputedNode>(s.label).unwrap().size = Vec2::new(31., 77.);
            });
            pair.update();
            pair.update();
            let before = written::<TextLayoutInfo>(pair.skipping.world(), s.label);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening with another box");
            assert_ne!(
                written::<TextLayoutInfo>(pair.skipping.world(), s.label),
                before
            );
        }

        /// `sync_font_size_to_em_size`.
        #[test]
        fn a_font_size_set_in_its_sleep_is_the_em_size_when_it_wakes() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let before = *pair.skipping.world().get::<EmSize>(s.label).unwrap();
            pair.each(|world| {
                world.get_mut::<TextFont>(s.label).unwrap().font_size = FontSize::Px(44.);
            });
            pair.update();
            pair.update();
            assert_eq!(
                *pair.skipping.world().get::<EmSize>(s.label).unwrap(),
                before
            );
            assert_eq!(
                pair.reference.world().get::<EmSize>(s.label).unwrap().0,
                44.
            );
            let unchanged = written::<EmSize>(pair.skipping.world(), s.cell);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            assert_eq!(pair.skipping.world().get::<EmSize>(s.label).unwrap().0, 44.);
            assert_eq!(written::<EmSize>(pair.skipping.world(), s.cell), unchanged);
        }

        /// `update_image_content_size_system`.
        #[test]
        fn an_image_set_in_its_sleep_is_sized_when_it_wakes_and_no_other() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let other = pair.each(|world| {
                let picture = image(world, 8);
                let other = world.spawn(ImageNode::new(picture)).id();
                world.entity_mut(s.panel).add_child(other);
                other
            });
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), other));
            let before =
                [s.icon, other].map(|image| written::<ContentSize>(pair.skipping.world(), image));
            pair.each(|world| {
                let larger = image(world, 32);
                world.get_mut::<ImageNode>(s.icon).unwrap().image = larger;
            });
            pair.update();
            pair.update();
            let world = pair.skipping.world();
            assert_eq!(
                world.get::<ImageNodeSize>(s.icon).unwrap().size(),
                UVec2::splat(8)
            );
            assert_eq!(written::<ContentSize>(world, s.icon), before[0]);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            let world = pair.skipping.world();
            assert_eq!(
                world.get::<ImageNodeSize>(s.icon).unwrap().size(),
                UVec2::splat(32)
            );
            assert_ne!(written::<ContentSize>(world, s.icon), before[0]);
            assert_eq!(written::<ContentSize>(world, other), before[1]);
        }

        /// `ui_layout_system`'s sync of nodes to the layout tree.
        #[test]
        fn a_node_restyled_in_its_sleep_is_laid_out_so_when_it_wakes() {
            for by_display in [false, true] {
                let mut pair = Pair::new();
                let s = closed_screen(&mut pair, by_display);
                pair.each(|world| {
                    world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(77.);
                });
                pair.update();
                pair.update();
                assert_ne!(
                    pair.skipping
                        .world()
                        .get::<ComputedNode>(s.cell)
                        .unwrap()
                        .size()
                        .x,
                    77.
                );
                open_screen(&mut pair, s, by_display);
                pair.update();
                pair.same("opening");
                assert_eq!(
                    pair.skipping
                        .world()
                        .get::<ComputedNode>(s.cell)
                        .unwrap()
                        .size()
                        .x,
                    77.
                );
            }
        }

        /// `ui_layout_system`: a node marked `ExternalLayout` in its sleep
        /// leaves the layout when it wakes, and one whose mark came off is in
        /// it again.
        #[test]
        fn a_node_given_to_another_layout_in_its_sleep_leaves_this_one_when_it_wakes() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let row = pair
                .skipping
                .world()
                .get::<UiGlobalTransform>(s.cell)
                .unwrap()
                .translation;
            pair.each(|world| {
                world.entity_mut(s.icon).insert(ExternalLayout);
            });
            pair.update();
            pair.update();
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            // The cell took the room the image had in the column.
            assert!(
                pair.skipping
                    .world()
                    .get::<UiGlobalTransform>(s.cell)
                    .unwrap()
                    .translation
                    .y
                    < row.y
            );

            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.update();
            pair.each(|world| {
                world.entity_mut(s.icon).remove::<ExternalLayout>();
            });
            pair.update();
            pair.update();
            // The image is laid out here again: this layout writes its place.
            pair.each(|world| {
                *world.get_mut::<UiGlobalTransform>(s.icon).unwrap() =
                    Affine2::from_translation(Vec2::splat(-9.)).into();
            });
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening again");
            assert_ne!(
                pair.skipping
                    .world()
                    .get::<UiGlobalTransform>(s.icon)
                    .unwrap()
                    .translation,
                Vec2::splat(-9.)
            );
        }

        /// A tree every node of which another system lays out, as a markup
        /// library's documents are: it sleeps and wakes with what its owner
        /// wrote, and its texts are measured as any other's.
        #[test]
        fn a_tree_laid_out_elsewhere_sleeps_and_wakes_as_its_owner_left_it() {
            let mut pair = Pair::new();
            let s = pair.each(|world| {
                let s = screen(world, 0.);
                for entity in [s.root, s.panel, s.label, s.icon, s.cell] {
                    world.entity_mut(entity).insert(ExternalLayout);
                }
                s
            });
            let place = |world: &mut World, size: f32| {
                for (index, entity) in [s.root, s.panel, s.label, s.icon, s.cell]
                    .into_iter()
                    .enumerate()
                {
                    let mut node = world.get_mut::<ComputedNode>(entity).unwrap();
                    node.size = Vec2::splat(size + index as f32);
                    node.inverse_scale_factor = 1.;
                    *world.get_mut::<UiGlobalTransform>(entity).unwrap() =
                        Affine2::from_translation(Vec2::splat(10. * index as f32)).into();
                }
            };
            pair.each(|world| place(world, 100.));
            pair.update();
            pair.same("a first frame");
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.update();
            for entity in s.beneath_root() {
                assert!(sleeps(pair.skipping.world(), entity));
            }
            let measured = written::<ContentSize>(pair.skipping.world(), s.label);
            // Its owner lays it out again while it is closed, and a text of
            // it is written.
            pair.each(|world| place(world, 50.));
            pair.each(|world| {
                world.get_mut::<Text>(s.label).unwrap().0 = "written".into();
            });
            pair.update();
            pair.update();
            assert_eq!(
                written::<ContentSize>(pair.skipping.world(), s.label),
                measured
            );
            pair.each(|world| show(world, s.root));
            pair.update();
            pair.same("opening");
            let world = pair.skipping.world();
            assert_ne!(written::<ContentSize>(world, s.label), measured);
            assert_eq!(
                world.get::<ComputedNode>(s.cell).unwrap().size(),
                Vec2::splat(54.)
            );
            assert!(!sleeps(world, s.cell));
        }

        /// The two propagated components: a target rescaled, or another
        /// camera named, while a subtree sleeps reaches it the frame it
        /// wakes, before its texts are measured.
        #[test]
        fn a_target_that_changed_in_its_sleep_reaches_a_node_when_it_wakes() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let was = |world: &World| {
                (
                    *world.get::<ComputedUiRenderTargetInfo>(s.label).unwrap(),
                    *world.get::<ComputedUiTargetCamera>(s.label).unwrap(),
                )
            };
            let before = was(pair.skipping.world());
            let other = pair.each(|world| {
                world.resource_mut::<UiScale>().0 = 2.;
                let other = world.spawn((Camera2d, camera(1.5))).id();
                world.entity_mut(s.root).insert(UiTargetCamera(other));
                other
            });
            pair.update();
            pair.update();
            // The sleeper was left out of the propagation; its root was not.
            assert_eq!(was(pair.skipping.world()), before);
            assert_ne!(was(pair.reference.world()), before);
            assert_eq!(
                pair.skipping
                    .world()
                    .get::<ComputedUiTargetCamera>(s.root)
                    .unwrap()
                    .get(),
                Some(other)
            );
            let unchanged = closed_screen(&mut pair, false);
            let untouched = [
                written::<ComputedUiRenderTargetInfo>(pair.skipping.world(), unchanged.label),
                written::<ComputedUiTargetCamera>(pair.skipping.world(), unchanged.label),
            ];
            open_screen(&mut pair, s, false);
            open_screen(&mut pair, unchanged, false);
            pair.update();
            pair.same("opening");
            let world = pair.skipping.world();
            assert_eq!(was(world).0.scale_factor(), 3.);
            assert_eq!(was(world).1.get(), Some(other));
            assert_eq!(
                world.get::<TextLayoutInfo>(s.label).unwrap().scale_factor,
                3.
            );
            // What held the right values is not written.
            assert_eq!(
                untouched,
                [
                    written::<ComputedUiRenderTargetInfo>(world, unchanged.label),
                    written::<ComputedUiTargetCamera>(world, unchanged.label),
                ]
            );
        }

        /// Nodes that come and go beneath a closed node.
        #[test]
        fn a_node_spawned_into_moved_into_or_out_of_or_despawned_in_a_closed_subtree() {
            for by_display in [false, true] {
                let mut pair = Pair::new();
                let closed = closed_screen(&mut pair, by_display);
                let open = pair.each(|world| screen(world, 0.));
                pair.update();

                // Spawned into it: seen by every scan once, then asleep.
                let spawned = pair.each(|world| {
                    let span = world.spawn(TextSpan::new(" span")).id();
                    let spawned = world.spawn(Text::new("spawned")).add_child(span).id();
                    world.entity_mut(closed.cell).add_child(spawned);
                    (spawned, span)
                });
                pair.update();
                let world = pair.skipping.world();
                assert!(!sleeps(world, spawned.0) && !sleeps(world, spawned.1));
                pair.update();
                let world = pair.skipping.world();
                assert!(sleeps(world, spawned.0) && sleeps(world, spawned.1));
                pair.same_displayed("spawning into it");

                // Moved into it, with what is beneath it.
                pair.each(|world| {
                    world.entity_mut(closed.panel).add_child(open.panel);
                });
                pair.update();
                assert!(!sleeps(pair.skipping.world(), open.label));
                pair.same_displayed("moving into it");
                pair.update();
                for entity in open.beneath_root() {
                    assert!(sleeps(pair.skipping.world(), entity), "{entity}");
                }
                pair.each(|world| {
                    world.get_mut::<Text>(open.label).unwrap().0 = "moved".into();
                });
                pair.update();

                // Moved out of it again: awake that frame, and caught up.
                pair.each(|world| {
                    world.entity_mut(open.root).add_child(open.panel);
                });
                pair.update();
                for entity in open.beneath_root() {
                    assert!(!sleeps(pair.skipping.world(), entity), "{entity}");
                    assert!(woke(pair.skipping.world(), entity), "{entity}");
                }
                pair.same_displayed("moving out of it");
                assert_eq!(
                    state(pair.skipping.world(), open.label),
                    state(pair.reference.world(), open.label)
                );

                // A sleeper moved within it wakes, and sleeps again.
                pair.each(|world| {
                    world.entity_mut(closed.panel).add_child(spawned.0);
                });
                pair.update();
                assert!(woke(pair.skipping.world(), spawned.0));
                assert!(!sleeps(pair.skipping.world(), spawned.0));
                pair.update();
                pair.update();
                assert!(sleeps(pair.skipping.world(), spawned.0));
                assert!(sleeps(pair.skipping.world(), spawned.1));

                // Made a root: it is no longer beneath anything closed.
                pair.each(|world| {
                    world.entity_mut(closed.cell).remove::<ChildOf>();
                });
                pair.update();
                assert!(woke(pair.skipping.world(), closed.cell));
                pair.same_displayed("making it a root");
                assert_eq!(
                    state(pair.skipping.world(), closed.cell),
                    state(pair.reference.world(), closed.cell)
                );

                // Despawned in its sleep.
                pair.each(|world| world.entity_mut(spawned.0).despawn());
                pair.update();
                open_screen(&mut pair, closed, by_display);
                pair.update();
                pair.same("opening");
            }
        }

        /// A node that woke by being moved out of a closed subtree, not by
        /// the subtree opening, has its children synced to the layout as an
        /// opened node's are: their order was changed while it slept.
        #[test]
        fn a_sleeper_moved_out_is_laid_out_with_its_children_as_they_now_are() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let open = pair.each(|world| screen(world, 0.));
            let inner = pair.each(|world| {
                let inner = [10., 4.].map(|width| {
                    world
                        .spawn(Node {
                            width: Val::Px(width),
                            height: Val::Px(10.),
                            ..default()
                        })
                        .id()
                });
                world.entity_mut(s.cell).add_children(&inner);
                inner
            });
            pair.update();
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), inner[0]));
            let first = |world: &World| {
                world
                    .get::<UiGlobalTransform>(inner[0])
                    .unwrap()
                    .translation
                    .x
            };
            let was = first(pair.skipping.world());
            // The two children change places in their sleep.
            pair.each(|world| world.get_mut::<Children>(s.cell).unwrap().swap(0, 1));
            pair.update();
            pair.update();
            assert_eq!(first(pair.skipping.world()), was);
            // Their parent is moved to an open screen.
            pair.each(|world| {
                world.entity_mut(open.panel).add_child(s.cell);
            });
            pair.update();
            pair.same_displayed("moving their parent out");
            assert_ne!(first(pair.skipping.world()), was);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
        }

        /// A sleeper moved within its closed subtree wakes for that frame
        /// with what sleeps beneath it, even when the subtree is being put to
        /// sleep in that very frame: the scans look at them before they are
        /// marked again, or what was written in their first sleep would be
        /// lost with it.
        #[test]
        fn a_sleeper_moved_as_its_neighbours_fall_asleep_is_looked_at_first() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let inner = pair.each(|world| {
                let inner = world.spawn(Text::new("inner")).id();
                world.entity_mut(s.cell).add_child(inner);
                inner
            });
            pair.update();
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), inner));
            // A node arrives: the closed subtree is walked, and what is not
            // asleep in it is marked in the next frame.
            pair.each(|world| {
                let arrival = world.spawn(Node::default()).id();
                world.entity_mut(s.panel).add_child(arrival);
            });
            pair.update();
            let measured = written::<ContentSize>(pair.skipping.world(), inner);
            // In that next frame a sleeper is moved, a text beneath which
            // was written in its sleep.
            pair.each(|world| {
                world.get_mut::<Text>(inner).unwrap().0 = "written in its sleep".into();
                world.entity_mut(s.root).add_child(s.cell);
            });
            pair.update();
            let world = pair.skipping.world();
            for entity in [s.cell, inner] {
                assert!(woke(world, entity) && !sleeps(world, entity), "{entity}");
            }
            assert_ne!(written::<ContentSize>(world, inner), measured);
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), inner));
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
        }

        /// A closed node beneath a closed node.
        #[test]
        fn a_closed_node_beneath_one_that_opens_keeps_what_is_beneath_it_asleep() {
            let mut pair = Pair::new();
            let s = pair.each(|world| {
                let s = screen(world, 0.);
                let inner = world.spawn(Text::new("inner")).id();
                world.entity_mut(s.cell).add_child(inner);
                (s, inner)
            });
            let (s, inner) = s;
            pair.update();
            pair.each(|world| collapse(world, s.cell));
            pair.update();
            pair.update();
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            let world = pair.skipping.world();
            assert!(sleeps(world, s.cell) && sleeps(world, inner));

            open_screen(&mut pair, s, false);
            pair.update();
            pair.same_displayed("opening the outer one");
            let world = pair.skipping.world();
            assert!(!sleeps(world, s.cell) && woke(world, s.cell));
            assert!(sleeps(world, inner) && !woke(world, inner));

            // The inner one opened in its sleep: when the outer one opens,
            // it is found open, and what is beneath it wakes too.
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.each(|world| expand(world, s.cell));
            pair.update();
            assert!(sleeps(pair.skipping.world(), inner));
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening both");
            let world = pair.skipping.world();
            assert!(world.get::<ClosedSubtree>(s.cell).is_none());
            assert!(!sleeps(world, inner) && woke(world, inner));

            // And one that closed in its sleep is found closed.
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.each(|world| collapse(world, s.cell));
            pair.update();
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same_displayed("opening the outer one, the inner closed in its sleep");
            let world = pair.skipping.world();
            assert!(world.get::<ClosedSubtree>(s.cell).is_some());
            assert!(sleeps(world, inner));
            assert_eq!(world.get::<ComputedNode>(inner).unwrap().size(), Vec2::ZERO);
        }

        /// Closed and opened with no frame between, and opened the frame
        /// after it closed.
        #[test]
        fn a_subtree_closed_and_opened_at_once_never_sleeps() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            pair.update();
            pair.each(|world| {
                hide(world, s.root);
                show(world, s.root);
                collapse(world, s.panel);
                expand(world, s.panel);
            });
            pair.update();
            pair.same("closing and opening at once");
            assert!(pair.skipping.world().get::<ClosedSubtree>(s.root).is_none());
            pair.update();
            assert!(!sleeps(pair.skipping.world(), s.label));

            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.each(|world| {
                show(world, s.root);
                world.get_mut::<Text>(s.label).unwrap().0 = "written".into();
            });
            pair.update();
            pair.same("opening the frame after");
            let world = pair.skipping.world();
            assert!(!sleeps(world, s.label) && !woke(world, s.label));
            pair.update();
            assert!(!sleeps(pair.skipping.world(), s.label));

            // Asleep, then opened and closed again at once: it sleeps on.
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.each(|world| {
                show(world, s.root);
                hide(world, s.root);
            });
            pair.update();
            let world = pair.skipping.world();
            assert!(sleeps(world, s.label) && !woke(world, s.label));
        }

        /// `SkipClosedSubtrees(false)`: no mark anywhere, and turning it off
        /// wakes what slept as opening does.
        #[test]
        fn nothing_sleeps_with_skipping_off() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let marks = |world: &mut World| {
                world
                    .query_filtered::<(), Or<(
                        With<InClosedSubtree>,
                        With<TextUnwatched>,
                        With<ClosedSubtree>,
                    )>>()
                    .iter(world)
                    .count()
            };
            assert_eq!(marks(pair.reference.world_mut()), 0);
            assert_eq!(marks(pair.skipping.world_mut()), 6);
            pair.each(|world| {
                world.get_mut::<Text>(s.label).unwrap().0 = "written".into();
                world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(77.);
            });
            pair.update();
            pair.skipping
                .world_mut()
                .resource_mut::<SkipClosedSubtrees>()
                .0 = false;
            pair.update();
            assert_eq!(marks(pair.skipping.world_mut()), 0);
            assert!(woke(pair.skipping.world(), s.label));
            pair.same("turning it off");
            pair.update();
            pair.same("a frame with it off");

            pair.skipping
                .world_mut()
                .resource_mut::<SkipClosedSubtrees>()
                .0 = true;
            pair.update();
            pair.update();
            assert_eq!(marks(pair.skipping.world_mut()), 6);
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
        }

        /// The clips beneath a closed node are not kept while it is closed:
        /// the frame it opens they are what its ancestors now make them.
        #[test]
        fn a_clip_lifted_in_its_sleep_is_gone_when_it_wakes() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            pair.each(|world| {
                world.get_mut::<Node>(s.panel).unwrap().overflow = Overflow::visible();
            });
            pair.update();
            pair.update();
            assert!(pair
                .skipping
                .world()
                .get::<CalculatedClip>(s.cell)
                .is_some());
            assert!(pair
                .reference
                .world()
                .get::<CalculatedClip>(s.cell)
                .is_none());
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            assert!(pair
                .skipping
                .world()
                .get::<CalculatedClip>(s.cell)
                .is_none());
        }

        /// A scan keeps a tick for each sleep, and a sleep begins every
        /// frame something falls asleep: the sleeps that are over are
        /// counted now and then and forgotten, and those that are not are
        /// still known when they end.
        #[test]
        fn the_sleeps_that_are_over_are_forgotten_and_no_other() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            let kept = pair
                .skipping
                .world()
                .get::<InClosedSubtree>(s.label)
                .unwrap()
                .sleep();
            let measured =
                [s.label, s.span].map(|_| written::<ContentSize>(pair.skipping.world(), s.label));
            // A node falls asleep in the closed screen every frame, and is
            // despawned a few frames later: a thousand sleeps and more, all
            // but the last few over.
            let mut arrivals = Vec::new();
            for frame in 0..1100 {
                arrivals.push(pair.each(|world| {
                    let arrival = world.spawn(Node::default()).id();
                    world.entity_mut(s.panel).add_child(arrival);
                    arrival
                }));
                if frame >= 4 {
                    let gone = arrivals.remove(0);
                    pair.each(|world| world.entity_mut(gone).despawn());
                }
                pair.update();
            }
            let sleeps = pair
                .skipping
                .world()
                .resource::<ClosedSubtreeChanges>()
                .sleeps()
                .clone();
            assert!(sleeps.begun >= 1100);
            assert!(sleeps.counted_at >= 1024);
            assert!(sleeps.live.contains(&kept));
            assert!(sleeps.live.len() < 10, "{:?}", sleeps.live);
            // The screen wakes from a sleep older than the count: what was
            // not written in it is not measured again, so the scans still
            // knew when they last looked at it.
            let other = closed_screen(&mut pair, false);
            pair.each(|world| {
                world.get_mut::<Text>(other.label).unwrap().0 = "written".into();
            });
            pair.update();
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same_displayed("opening");
            assert_eq!(
                written::<ContentSize>(pair.skipping.world(), s.label),
                measured[0]
            );
        }

        /// A ghost node beneath a closed node sleeps, and so does what is
        /// beneath it.
        #[cfg(feature = "ghost_nodes")]
        #[test]
        fn what_is_beneath_a_ghost_node_in_a_closed_subtree_sleeps() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let (ghost, text) = pair.each(|world| {
                let text = world.spawn(Text::new("ghostly")).id();
                let ghost = world
                    .spawn(crate::experimental::GhostNode)
                    .add_child(text)
                    .id();
                world.entity_mut(s.panel).add_child(ghost);
                (ghost, text)
            });
            pair.update();
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            let world = pair.skipping.world();
            assert!(sleeps(world, ghost) && sleeps(world, text));
            pair.each(|world| {
                world.get_mut::<Text>(text).unwrap().0 = "written in its sleep".into();
            });
            pair.update();
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            let world = pair.skipping.world();
            assert!(woke(world, ghost) && woke(world, text));
        }

        /// A node shown through a hidden root in its sleep opens the root:
        /// the one scan that still reads what sleeps.
        #[test]
        fn a_sleeper_made_visible_opens_its_hidden_root() {
            let mut pair = Pair::new();
            let s = closed_screen(&mut pair, false);
            pair.each(|world| {
                world.entity_mut(s.label).insert(Visibility::Visible);
            });
            pair.update();
            pair.same("showing a sleeper through");
            let world = pair.skipping.world();
            assert!(world.get::<ClosedSubtree>(s.root).is_none());
            assert!(!sleeps(world, s.label) && woke(world, s.label));
        }

        /// `sync_bounds_and_transforms`: the bounds an accessible node has for
        /// the accessibility tree.
        #[test]
        fn an_accessible_node_resized_in_its_sleep_has_its_bounds_when_it_wakes() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let nodes = pair.each(|world| {
                [(); 2].map(|()| {
                    let node = world
                        .spawn((
                            Node::default(),
                            ExternalLayout,
                            AccessibilityNode::from(accesskit::Node::new(accesskit::Role::Label)),
                        ))
                        .id();
                    world.entity_mut(s.panel).add_child(node);
                    node
                })
            });
            let bounds = |world: &World, node: Entity| {
                world
                    .get::<AccessibilityNode>(node)
                    .unwrap()
                    .bounds()
                    .map(|bounds| bounds.width())
            };
            pair.each(|world| {
                for node in nodes {
                    world.get_mut::<ComputedNode>(node).unwrap().size = Vec2::splat(10.);
                }
            });
            pair.update();
            assert_eq!(bounds(pair.skipping.world(), nodes[0]), Some(10.));
            pair.each(|world| hide(world, s.root));
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), nodes[0]));
            let untouched = written::<AccessibilityNode>(pair.skipping.world(), nodes[1]);
            pair.each(|world| {
                world.get_mut::<ComputedNode>(nodes[0]).unwrap().size = Vec2::splat(30.);
            });
            pair.update();
            pair.update();
            assert_eq!(bounds(pair.skipping.world(), nodes[0]), Some(10.));
            assert_eq!(bounds(pair.reference.world(), nodes[0]), Some(30.));
            open_screen(&mut pair, s, false);
            pair.update();
            pair.same("opening");
            assert_eq!(bounds(pair.skipping.world(), nodes[0]), Some(30.));
            assert_eq!(
                written::<AccessibilityNode>(pair.skipping.world(), nodes[1]),
                untouched
            );
        }

        /// `ui_stack_system`: the stack is built in a frame something it is
        /// built from changed, and in no other. `UiStackAudit::check` is on in
        /// every test here, so a stack kept where it should have been built
        /// is a panic.
        #[test]
        fn the_stack_is_built_only_in_a_frame_something_of_it_changed() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let other = pair.each(|world| screen(world, 0.));
            let leaf = pair.each(|world| {
                let leaf = world.spawn(Node::default()).id();
                world.entity_mut(other.cell).add_child(leaf);
                leaf
            });
            // Not a node yet, though it has what a node has for the stack;
            // and an entity that is no node at all.
            let (late, plain) = pair.each(|world| {
                let late = world
                    .spawn((ComputedStackIndex::default(), ZIndex::default()))
                    .id();
                // The other has a child that stays, so that it keeps its
                // `Children` whatever else comes and goes.
                let stays = world.spawn_empty().id();
                (late, world.spawn_empty().add_child(stays).id())
            });
            // A root, and one whose only child is in the stack without being
            // a node.
            let (lone, only) = pair.each(|world| {
                let only = world.spawn(ComputedStackIndex::default()).id();
                world.spawn(Node::default()).add_child(only);
                (world.spawn(Node::default()).id(), only)
            });
            pair.update();
            pair.update();
            let audit = |pair: &Pair| {
                let audit = pair.skipping.world().resource::<UiStackAudit>();
                (audit.built, audit.kept)
            };

            // Frames in which nothing the stack is made of changes: none,
            // then a text, a style, a colour, a place.
            let (built, kept) = audit(&pair);
            pair.update();
            pair.each(|world| {
                world.get_mut::<Text>(s.label).unwrap().0 = "another".into();
                world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(55.);
                world.get_mut::<BackgroundColor>(s.cell).unwrap().0 = Color::BLACK;
                world.get_mut::<UiTransform>(s.icon).unwrap().translation = Val2::px(3., 4.);
            });
            pair.update();
            pair.update();
            assert_eq!(audit(&pair), (built, kept + 3));

            // Each of these is one build, in its frame.
            let steps: [(&str, &dyn Fn(&mut World)); 22] = [
                ("a child spawned", &|world| {
                    let child = world.spawn(Node::default()).id();
                    world.entity_mut(s.panel).add_child(child);
                }),
                ("children reordered", &|world| {
                    world.get_mut::<Children>(s.panel).unwrap().swap(0, 1);
                }),
                ("a ZIndex written", &|world| {
                    world.get_mut::<ZIndex>(s.cell).unwrap().0 = -3;
                }),
                ("a ZIndex removed", &|world| {
                    world.entity_mut(s.cell).remove::<ZIndex>();
                }),
                ("a GlobalZIndex added", &|world| {
                    world.entity_mut(s.icon).insert(GlobalZIndex(2));
                }),
                ("a GlobalZIndex written", &|world| {
                    world.get_mut::<GlobalZIndex>(s.icon).unwrap().0 = -2;
                }),
                ("a GlobalZIndex removed", &|world| {
                    world.entity_mut(s.icon).remove::<GlobalZIndex>();
                }),
                ("a node moved", &|world| {
                    world.entity_mut(other.panel).add_child(s.cell);
                }),
                ("a node made a root", &|world| {
                    world.entity_mut(s.cell).remove::<ChildOf>();
                }),
                ("a root's ZIndex written", &|world| {
                    world.get_mut::<ZIndex>(other.root).unwrap().0 = 5;
                }),
                ("a root spawned", &|world| {
                    world.spawn(Node::default());
                }),
                ("a node despawned", &|world| {
                    world.entity_mut(s.icon).despawn();
                }),
                ("a node that is a node no longer", &|world| {
                    world.entity_mut(leaf).remove::<Node>();
                }),
                ("an entity that becomes a node", &|world| {
                    world.entity_mut(late).insert(Node::default());
                }),
                ("a root given a parent that is no node", &|world| {
                    world.entity_mut(plain).add_child(lone);
                }),
                ("a node taken from a parent that is no node", &|world| {
                    world.entity_mut(lone).remove::<ChildOf>();
                }),
                (
                    "a node's only child, no node itself, taken from it",
                    &|world| {
                        world.entity_mut(plain).add_child(only);
                    },
                ),
                ("a stack index taken off by another", &|world| {
                    world.entity_mut(other.label).remove::<ComputedStackIndex>();
                }),
                ("a node closed", &|world| collapse(world, s.panel)),
                ("a node opened", &|world| expand(world, s.panel)),
                ("a stack index written by another", &|world| {
                    world.get_mut::<ComputedStackIndex>(s.label).unwrap().0 = 999;
                }),
                ("the stack written by another", &|world| {
                    world.resource_mut::<UiStack>().set_changed();
                }),
            ];
            for (name, step) in steps {
                let (built, kept) = audit(&pair);
                pair.each(|world| step(world));
                pair.update();
                assert_eq!(audit(&pair), (built + 1, kept), "{name}");
                pair.same_displayed(name);
                let world = pair.skipping.world();
                for (index, &entity) in world.resource::<UiStack>().uinodes.iter().enumerate() {
                    assert_eq!(
                        world.get::<ComputedStackIndex>(entity).map(|index| index.0),
                        Some(index as u32),
                        "{name}"
                    );
                }
                // And the frame after it is none.
                pair.update();
                assert_eq!(
                    audit(&pair),
                    (built + 1, kept + 1),
                    "the frame after {name}"
                );
            }
        }

        /// `update_clipping_system`: only what is beneath a node something
        /// of whose clip changed is walked. `UiClipAudit::check` is on in
        /// every test here, so a node left with a clip a walk of everything
        /// would not give it is a panic.
        ///
        /// With ghost nodes everything is walked every frame, and this test
        /// has nothing to count.
        #[cfg(not(feature = "ghost_nodes"))]
        #[test]
        fn the_clips_are_walked_only_beneath_what_changed() {
            let mut pair = Pair::new();
            let s = pair.each(|world| screen(world, 0.));
            let other = pair.each(|world| screen(world, 0.));
            // A clipping box and a node in it that another layout owns: only
            // what is written to them changes, nothing follows from a layout.
            let (owned, inside) = pair.each(|world| {
                let inside = world.spawn((Node::default(), ExternalLayout)).id();
                let owned = world
                    .spawn((
                        Node {
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        ExternalLayout,
                    ))
                    .add_child(inside)
                    .id();
                world.entity_mut(s.root).add_child(owned);
                for entity in [owned, inside] {
                    world.get_mut::<ComputedNode>(entity).unwrap().size = Vec2::splat(50.);
                }
                (owned, inside)
            });
            for _ in 0..4 {
                pair.update();
            }
            let walked = |pair: &Pair| pair.skipping.world().resource::<UiClipAudit>().walked;
            assert_eq!(walked(&pair), 0);
            let clip = |pair: &Pair, entity: Entity| {
                pair.skipping.world().get::<CalculatedClip>(entity).cloned()
            };
            assert!(clip(&pair, inside).is_some());

            // Nothing a clip is made of: a colour, a z index.
            pair.each(|world| {
                world.get_mut::<BackgroundColor>(s.cell).unwrap().0 = Color::BLACK;
                world.get_mut::<ZIndex>(s.cell).unwrap().0 = 3;
            });
            pair.update();
            assert_eq!(walked(&pair), 0);

            // Each of these walks what is beneath the node it is on, at
            // most; the frames after it, until nothing is walked, are the
            // clips it put on or took off being found written.
            let steps: [(&str, u32, &dyn Fn(&mut World)); 18] = [
                // The panel and its three nodes, and the root whose content they
                // are with all that is in it.
                ("a clip lifted", 7, &|world| {
                    world.get_mut::<Node>(s.panel).unwrap().overflow = Overflow::visible();
                }),
                ("a clip set", 7, &|world| {
                    world.get_mut::<Node>(s.panel).unwrap().overflow = Overflow::clip();
                }),
                ("a clipping node moved by its transform", 4, &|world| {
                    world.get_mut::<UiTransform>(s.panel).unwrap().translation = Val2::px(3., 4.);
                }),
                ("a clipping box resized by its owner", 2, &|world| {
                    world.get_mut::<ComputedNode>(owned).unwrap().size = Vec2::splat(20.);
                }),
                ("a clipping box moved by its owner", 2, &|world| {
                    *world.get_mut::<UiGlobalTransform>(owned).unwrap() =
                        Affine2::from_translation(Vec2::splat(7.)).into();
                }),
                (
                    "a clip lifted from a box another layout owns",
                    2,
                    &|world| {
                        world.get_mut::<Node>(owned).unwrap().overflow = Overflow::visible();
                    },
                ),
                ("a clip set on a box another layout owns", 2, &|world| {
                    world.get_mut::<Node>(owned).unwrap().overflow = Overflow::clip();
                }),
                ("a node fixed", 1, &|world| {
                    world.entity_mut(inside).insert(FixedNode);
                }),
                ("a node no longer fixed", 1, &|world| {
                    world.entity_mut(inside).remove::<FixedNode>();
                }),
                ("a node given a parent that does not clip", 1, &|world| {
                    world.entity_mut(s.root).add_child(inside);
                }),
                ("a node given a parent that clips", 1, &|world| {
                    world.entity_mut(owned).add_child(inside);
                }),
                ("a node made a root", 1, &|world| {
                    world.entity_mut(inside).remove::<ChildOf>();
                }),
                ("a node that takes no clip", 1, &|world| {
                    world.entity_mut(s.cell).insert(OverrideClip);
                }),
                ("a node that takes its clip again", 1, &|world| {
                    world.entity_mut(s.cell).remove::<OverrideClip>();
                }),
                ("a clip taken off by another", 1, &|world| {
                    world.entity_mut(s.label).remove::<CalculatedClip>();
                }),
                ("a clip written by another", 1, &|world| {
                    *world.get_mut::<CalculatedClip>(s.label).unwrap() =
                        CalculatedClip::FullyClipped;
                }),
                ("a node given another parent", 10, &|world| {
                    world.entity_mut(other.root).add_child(s.cell);
                }),
                ("a node collapsed", 7, &|world| collapse(world, s.panel)),
            ];
            for (name, at_most, step) in steps {
                pair.each(|world| step(world));
                pair.update();
                assert!(
                    (1..=at_most).contains(&walked(&pair)),
                    "{name}: {} nodes walked",
                    walked(&pair)
                );
                pair.same_displayed(name);
                assert_eq!(
                    clip(&pair, inside),
                    pair.reference
                        .world()
                        .get::<CalculatedClip>(inside)
                        .cloned(),
                    "{name}"
                );
                pair.update();
                pair.update();
                pair.update();
                assert_eq!(walked(&pair), 0, "after {name}");
                assert_eq!(
                    pair.skipping.world().resource::<UiClipAudit>().full_walks,
                    0,
                    "{name}"
                );
            }

            // More changed nodes than it is worth finding one by one:
            // everything is walked.
            pair.each(|world| {
                for _ in 0..70 {
                    let child = world.spawn(Node::default()).id();
                    world.entity_mut(other.panel).add_child(child);
                }
            });
            pair.update();
            pair.same_displayed("many new nodes");
            assert_eq!(
                pair.skipping.world().resource::<UiClipAudit>().full_walks,
                1
            );
        }

        /// Another system may write its own clip over this one's every frame,
        /// after it, and give the component back the tick it had when the
        /// clip is the one it wrote before, so that it is no change to the
        /// renderer (a markup library does, for its images). Nothing then
        /// says the clip is not this system's: such a node is walked every
        /// frame, as every node used to be, and the other system always
        /// starts from the clip the node inherits.
        #[test]
        fn a_clip_another_system_writes_over_every_frame_is_reset_every_frame() {
            /// The rect its owner clips a node to, on top of what it inherits.
            #[derive(Component)]
            struct OwnClip(Rect);
            /// The clip the owner last wrote, and when.
            #[derive(Component)]
            struct Kept(CalculatedClip, Tick);

            fn own_clips(world: &mut World) {
                let mut nodes = world.query::<(
                    Entity,
                    &OwnClip,
                    &UiGlobalTransform,
                    Option<&CalculatedClip>,
                )>();
                let clips: Vec<(Entity, CalculatedClip)> = nodes
                    .iter(world)
                    .map(|(entity, own, transform, inherited)| {
                        let inherited = inherited.cloned().unwrap_or_default();
                        (entity, inherited.with_rect(own.0, transform))
                    })
                    .collect();
                let now = world.change_tick();
                for (entity, clip) in clips {
                    let mut node = world.entity_mut(entity);
                    let kept = node
                        .get::<Kept>()
                        .filter(|kept| kept.0 == clip)
                        .map(|kept| kept.1);
                    match kept {
                        Some(since) => match node.get_mut::<CalculatedClip>() {
                            Some(mut current) => {
                                *current.bypass_change_detection() = clip;
                                current.set_last_changed(since);
                            }
                            None => {
                                node.insert(clip);
                                node.get_mut::<CalculatedClip>()
                                    .unwrap()
                                    .set_last_added(since);
                            }
                        },
                        None => {
                            node.insert((clip.clone(), Kept(clip, now)));
                        }
                    }
                }
            }

            let mut pair = Pair::new();
            for app in [&mut pair.skipping, &mut pair.reference] {
                app.add_systems(
                    PostUpdate,
                    own_clips
                        .in_set(UiSystems::PostLayout)
                        .after(crate::update::update_clipping_system),
                );
            }
            let s = pair.each(|world| screen(world, 0.));
            pair.update();
            pair.update();
            // One beneath a panel that clips, one beneath nothing that does.
            let own = OwnClip(Rect::new(-2., -2., 2., 2.));
            let bare = pair.each(|world| {
                world.entity_mut(s.icon).insert(OwnClip(own.0));
                let bare = world.spawn((Node::default(), OwnClip(own.0))).id();
                world.entity_mut(s.root).add_child(bare);
                bare
            });
            let rects = |world: &World, entity: Entity| {
                world
                    .get::<CalculatedClip>(entity)
                    .and_then(CalculatedClip::rects)
                    .map(<[_]>::len)
            };
            let mut written_at = None;
            for frame in 0..8 {
                pair.update();
                let world = pair.skipping.world();
                // The panel's box and its own; its own alone.
                assert_eq!(rects(world, s.icon), Some(2), "frame {frame}");
                assert_eq!(rects(world, bare), Some(1), "frame {frame}");
                // And to the renderer, a clip written once.
                if frame >= 2 {
                    let now = [s.icon, bare].map(|node| written::<CalculatedClip>(world, node));
                    assert_eq!(*written_at.get_or_insert(now), now, "frame {frame}");
                }
            }
            // Its owner lets go of it: it has the clip it inherits, and is
            // no longer walked.
            pair.each(|world| {
                world.entity_mut(s.icon).remove::<OwnClip>();
                world.entity_mut(bare).remove::<OwnClip>();
            });
            pair.update();
            pair.update();
            let world = pair.skipping.world();
            assert_eq!(rects(world, s.icon), Some(1));
            assert_eq!(rects(world, bare), None);
            #[cfg(not(feature = "ghost_nodes"))]
            {
                pair.update();
                assert_eq!(world_walked(&pair), 0);
            }
        }

        #[cfg(not(feature = "ghost_nodes"))]
        fn world_walked(pair: &Pair) -> u32 {
            pair.skipping.world().resource::<UiClipAudit>().walked
        }

        /// What the scans leave on a node: what [`KeepSubtreeAwake`] keeps
        /// up beneath a closed node, where the walks (layout, clipping, the
        /// stack) still stop.
        fn scanned(world: &World, entity: Entity) -> String {
            let e = world.entity(entity);
            format!(
                "{:?}",
                (
                    e.get::<EmSize>(),
                    e.get::<ComputedUiTargetCamera>(),
                    e.get::<ComputedUiRenderTargetInfo>(),
                    e.get::<ImageNodeSize>(),
                    e.get::<ComputedTextBlock>()
                        .map(|block| (block.entities().len(), block.buffer().scale())),
                )
            )
        }

        /// A screen with a text in its cell, and that text.
        fn deep_screen(pair: &mut Pair) -> (Screen, Entity) {
            pair.each(|world| {
                let s = screen(world, 0.);
                let inner = world.spawn(Text::new("inner")).id();
                world.entity_mut(s.cell).add_child(inner);
                (s, inner)
            })
        }

        /// [`KeepSubtreeAwake`] on a closed node, above one and beneath one:
        /// nothing at or beneath it sleeps, nor the nodes above it, and the
        /// scans keep all of them up as they change, the frame they change;
        /// the closed node still stops the walks.
        #[test]
        fn a_subtree_kept_awake_is_scanned_as_it_changes_though_it_is_closed() {
            // Which node closes (a hidden root, a collapsed panel, or both),
            // which carries the mark, and whether what is beside the marked
            // node's line to the root sleeps.
            #[derive(Clone, Copy, Debug)]
            enum At {
                Root,
                Panel,
                Cell,
            }
            let cases = [
                (true, false, At::Root, false),
                (false, true, At::Panel, false),
                (false, true, At::Root, false),
                (true, true, At::Panel, false),
                (true, false, At::Panel, false),
                (true, false, At::Cell, true),
                (false, true, At::Cell, true),
            ];
            for (hides, collapses, at, others_sleep) in cases {
                let case = format!("{hides} {collapses} {at:?}");
                let mut pair = Pair::new();
                let (s, inner) = deep_screen(&mut pair);
                let kept = match at {
                    At::Root => s.root,
                    At::Panel => s.panel,
                    At::Cell => s.cell,
                };
                pair.each(|world| {
                    world.entity_mut(kept).insert(KeepSubtreeAwake);
                });
                pair.update();
                pair.each(|world| {
                    if hides {
                        hide(world, s.root);
                    }
                    if collapses {
                        collapse(world, s.panel);
                    }
                });
                for _ in 0..4 {
                    pair.update();
                }
                let world = pair.skipping.world();
                let closed = if hides { s.root } else { s.panel };
                assert!(world.get::<ClosedSubtree>(closed).is_some(), "{case}");
                // The marked node, what is beneath it and what is above it.
                for entity in [s.panel, s.cell, inner] {
                    assert!(!sleeps(world, entity), "{case}: {entity}");
                }
                for entity in [s.label, s.span, s.icon] {
                    assert_eq!(sleeps(world, entity), others_sleep, "{case}: {entity}");
                }
                // A node that arrives beneath it does not sleep either.
                let arrival = pair.each(|world| {
                    let arrival = world.spawn(Text::new("arrival")).id();
                    world.entity_mut(s.cell).add_child(arrival);
                    arrival
                });
                pair.update();
                pair.update();
                pair.update();
                assert!(!sleeps(pair.skipping.world(), arrival), "{case}");

                // It changes while it is closed: a text, a font, an image,
                // its target's scale.
                let before = pair.skipping.world().get::<ComputedNode>(s.cell).cloned();
                let measured = [inner, arrival]
                    .map(|text| written::<ContentSize>(pair.skipping.world(), text));
                pair.each(|world| {
                    world.get_mut::<Text>(inner).unwrap().0 = "written while closed".into();
                    world.get_mut::<TextFont>(inner).unwrap().font_size = FontSize::Px(33.);
                    let larger = image(world, 32);
                    world.get_mut::<ImageNode>(s.icon).unwrap().image = larger;
                    world.resource_mut::<UiScale>().0 = 2.;
                    world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(77.);
                });
                pair.update();
                let (skipping, reference) = (pair.skipping.world(), pair.reference.world());
                for entity in [s.panel, s.cell, inner, arrival] {
                    assert_eq!(
                        scanned(skipping, entity),
                        scanned(reference, entity),
                        "{case}: {entity}"
                    );
                }
                assert_ne!(
                    written::<ContentSize>(skipping, inner),
                    measured[0],
                    "{case}"
                );
                assert_eq!(skipping.get::<EmSize>(inner).unwrap().0, 33., "{case}");
                if others_sleep {
                    // What sleeps beside it was not kept up.
                    assert_ne!(
                        scanned(skipping, s.icon),
                        scanned(reference, s.icon),
                        "{case}"
                    );
                } else {
                    assert_eq!(
                        scanned(skipping, s.icon),
                        scanned(reference, s.icon),
                        "{case}"
                    );
                    assert_eq!(
                        scanned(skipping, s.label),
                        scanned(reference, s.label),
                        "{case}"
                    );
                }
                // The walks stopped at the closed node all the same: the
                // cell is not laid out again, nor stacked.
                if hides {
                    assert_eq!(
                        skipping.get::<ComputedNode>(s.cell).cloned(),
                        before,
                        "{case}"
                    );
                    assert_ne!(
                        reference.get::<ComputedNode>(s.cell).cloned(),
                        before,
                        "{case}"
                    );
                }
                assert!(
                    !skipping.resource::<UiStack>().uinodes.contains(&inner),
                    "{case}"
                );

                pair.each(|world| {
                    show(world, s.root);
                    expand(world, s.panel);
                });
                pair.update();
                pair.same(&format!("opening ({case})"));
            }
        }

        /// [`KeepSubtreeAwake`] put on at run time wakes what sleeps beneath
        /// it that frame, caught up as an opening catches it up; taken off,
        /// it sleeps a frame later, as after a closing.
        #[test]
        fn a_subtree_wakes_when_it_is_kept_awake_and_sleeps_again_when_it_is_not() {
            // On the closed node itself, above it, and beneath it.
            for (hides, collapses, on_root) in [
                (true, false, true),
                (false, true, true),
                (true, true, true),
                (true, false, false),
            ] {
                let case = format!("{hides} {collapses} {on_root}");
                let mut pair = Pair::new();
                let (s, inner) = deep_screen(&mut pair);
                pair.update();
                pair.each(|world| {
                    if hides {
                        hide(world, s.root);
                    }
                    if collapses {
                        collapse(world, s.panel);
                    }
                });
                for _ in 0..4 {
                    pair.update();
                }
                let beneath = [s.label, s.span, s.icon, s.cell, inner];
                for entity in beneath {
                    assert!(sleeps(pair.skipping.world(), entity), "{case}: {entity}");
                }
                // Written in its sleep, and resized by the layout's inputs.
                let measured = [inner, s.label]
                    .map(|text| written::<ContentSize>(pair.skipping.world(), text));
                let laid_out = pair.skipping.world().get::<ComputedNode>(s.cell).cloned();
                pair.each(|world| {
                    world.get_mut::<Text>(inner).unwrap().0 = "written in its sleep".into();
                    world.get_mut::<TextFont>(inner).unwrap().font_size = FontSize::Px(33.);
                    world.get_mut::<Node>(s.cell).unwrap().width = Val::Px(77.);
                });
                pair.update();
                assert_eq!(
                    written::<ContentSize>(pair.skipping.world(), inner),
                    measured[0]
                );

                let kept = if on_root { s.root } else { s.cell };
                pair.each(|world| {
                    world.entity_mut(kept).insert(KeepSubtreeAwake);
                });
                pair.update();
                let (skipping, reference) = (pair.skipping.world(), pair.reference.world());
                // What is beneath it woke, and what is above it; beside it,
                // nothing did.
                for entity in [s.cell, inner] {
                    assert!(
                        !sleeps(skipping, entity) && woke(skipping, entity),
                        "{case}"
                    );
                    assert_eq!(
                        scanned(skipping, entity),
                        scanned(reference, entity),
                        "{case}"
                    );
                }
                assert!(!sleeps(skipping, s.panel), "{case}");
                assert_eq!(sleeps(skipping, s.label), !on_root, "{case}");
                // Caught up as an opening catches up: what was written is
                // measured, what was not is not.
                assert_ne!(
                    written::<ContentSize>(skipping, inner),
                    measured[0],
                    "{case}"
                );
                assert_eq!(
                    written::<ContentSize>(skipping, s.label),
                    measured[1],
                    "{case}"
                );
                // And nothing was walked for it: the closed node is closed.
                if hides {
                    assert_eq!(
                        skipping.get::<ComputedNode>(s.cell).cloned(),
                        laid_out,
                        "{case}"
                    );
                }
                pair.update();
                assert!(pair
                    .skipping
                    .world()
                    .resource::<ClosedSubtreeChanges>()
                    .none_woke());

                // Taken off: awake for the frame, asleep from the next.
                pair.each(|world| {
                    world.entity_mut(kept).remove::<KeepSubtreeAwake>();
                });
                pair.update();
                for entity in [s.panel, s.cell, inner] {
                    let sleeps_already = sleeps(pair.skipping.world(), entity);
                    assert!(
                        !sleeps_already || entity == s.panel && hides && on_root,
                        "{case}"
                    );
                }
                assert!(!sleeps(pair.skipping.world(), inner), "{case}");
                pair.update();
                for entity in beneath {
                    assert!(sleeps(pair.skipping.world(), entity), "{case}: {entity}");
                }
                assert_eq!(sleeps(pair.skipping.world(), s.panel), hides, "{case}");
                let measured = written::<ContentSize>(pair.skipping.world(), inner);
                pair.each(|world| world.get_mut::<Text>(inner).unwrap().0 = "again".into());
                pair.update();
                assert_eq!(
                    written::<ContentSize>(pair.skipping.world(), inner),
                    measured
                );

                pair.each(|world| {
                    show(world, s.root);
                    expand(world, s.panel);
                });
                pair.update();
                pair.same(&format!("opening ({case})"));
            }
        }

        /// One [`KeepSubtreeAwake`] beneath another; one that is moved with
        /// its node, and one that goes with its node.
        #[test]
        fn what_is_kept_awake_follows_the_nodes_that_say_so() {
            let mut pair = Pair::new();
            let (s, inner) = deep_screen(&mut pair);
            let other = closed_screen(&mut pair, false);
            pair.each(|world| {
                world.entity_mut(s.root).insert(KeepSubtreeAwake);
                world.entity_mut(s.cell).insert(KeepSubtreeAwake);
                hide(world, s.root);
            });
            for _ in 0..3 {
                pair.update();
            }
            let asleep = |pair: &Pair, entities: &[Entity]| -> Vec<bool> {
                entities
                    .iter()
                    .map(|&entity| sleeps(pair.skipping.world(), entity))
                    .collect()
            };
            let nodes = [s.panel, s.label, s.icon, s.cell, inner];
            assert_eq!(asleep(&pair, &nodes), [false; 5]);

            // The one beneath taken off: the one above still keeps it.
            pair.each(|world| {
                world.entity_mut(s.cell).remove::<KeepSubtreeAwake>();
            });
            for _ in 0..3 {
                pair.update();
            }
            assert_eq!(asleep(&pair, &nodes), [false; 5]);

            // The one above taken off, the one beneath put back: the cell,
            // what is beneath it and what is above it.
            pair.each(|world| {
                world.entity_mut(s.cell).insert(KeepSubtreeAwake);
                world.entity_mut(s.root).remove::<KeepSubtreeAwake>();
            });
            for _ in 0..3 {
                pair.update();
            }
            assert_eq!(asleep(&pair, &nodes), [false, true, true, false, false]);

            // The cell is moved beneath a node that sleeps: that node and
            // those above it wake, and the ones it left sleep.
            assert!(sleeps(pair.skipping.world(), other.panel));
            pair.each(|world| {
                world.entity_mut(other.panel).add_child(s.cell);
            });
            pair.update();
            let world = pair.skipping.world();
            assert!(!sleeps(world, other.panel) && woke(world, other.panel));
            assert!(sleeps(world, other.label));
            pair.update();
            pair.update();
            assert_eq!(asleep(&pair, &nodes), [true, true, true, false, false]);
            assert_eq!(
                scanned(pair.skipping.world(), inner),
                scanned(pair.reference.world(), inner)
            );

            // The cell is despawned: nothing is kept awake any more.
            pair.each(|world| world.entity_mut(s.cell).despawn());
            pair.update();
            pair.update();
            pair.update();
            assert!(sleeps(pair.skipping.world(), other.panel));
            pair.each(|world| {
                show(world, s.root);
                show(world, other.root);
            });
            pair.update();
            pair.same("opening");
        }

        /// A closed node moved beneath a node that is kept awake brings what
        /// sleeps beneath it: it wakes that frame, caught up.
        #[test]
        fn what_sleeps_beneath_a_node_moved_beneath_a_kept_one_wakes() {
            let mut pair = Pair::new();
            let (s, inner) = deep_screen(&mut pair);
            let kept = pair.each(|world| screen(world, 0.));
            pair.update();
            pair.each(|world| {
                collapse(world, s.cell);
                world.entity_mut(kept.root).insert(KeepSubtreeAwake);
                hide(world, kept.root);
            });
            for _ in 0..3 {
                pair.update();
            }
            assert!(sleeps(pair.skipping.world(), inner));
            let measured = written::<ContentSize>(pair.skipping.world(), inner);
            pair.each(|world| {
                world.get_mut::<Text>(inner).unwrap().0 = "written in its sleep".into();
            });
            pair.update();
            assert_eq!(
                written::<ContentSize>(pair.skipping.world(), inner),
                measured
            );

            pair.each(|world| {
                world.entity_mut(kept.panel).add_child(s.cell);
            });
            pair.update();
            let world = pair.skipping.world();
            assert!(!sleeps(world, inner) && woke(world, inner));
            assert_ne!(written::<ContentSize>(world, inner), measured);
            assert_eq!(
                scanned(world, inner),
                scanned(pair.reference.world(), inner)
            );
            for _ in 0..3 {
                pair.update();
            }
            assert!(!sleeps(pair.skipping.world(), inner));
        }

        /// With [`SkipClosedSubtrees`] off nothing sleeps, and
        /// [`KeepSubtreeAwake`] changes nothing.
        #[test]
        fn keeping_awake_changes_nothing_with_skipping_off() {
            let mut pair = Pair::new();
            pair.skipping
                .world_mut()
                .resource_mut::<SkipClosedSubtrees>()
                .0 = false;
            let (s, inner) = deep_screen(&mut pair);
            pair.each(|world| {
                world.entity_mut(s.cell).insert(KeepSubtreeAwake);
                hide(world, s.root);
            });
            for step in 0..4 {
                if step == 2 {
                    pair.each(|world| {
                        world.entity_mut(s.cell).remove::<KeepSubtreeAwake>();
                        world.get_mut::<Text>(inner).unwrap().0 = "written".into();
                    });
                }
                pair.update();
                pair.same("with skipping off");
                let world = pair.skipping.world_mut();
                assert_eq!(
                    world
                        .query_filtered::<(), Or<(With<InClosedSubtree>, With<ClosedSubtree>)>>()
                        .iter(world)
                        .count(),
                    0
                );
            }
            // Turned on with the mark already on a node: that node's line is
            // kept.
            pair.each(|world| {
                world.entity_mut(s.cell).insert(KeepSubtreeAwake);
            });
            pair.update();
            pair.skipping
                .world_mut()
                .resource_mut::<SkipClosedSubtrees>()
                .0 = true;
            for _ in 0..3 {
                pair.update();
            }
            let world = pair.skipping.world();
            assert!(!sleeps(world, s.panel) && !sleeps(world, inner));
            assert!(sleeps(world, s.label));
        }

        /// Everything at once: two apps, one skipping and one not, are given
        /// the same long run of closings, openings, edits, moves, spawns and
        /// despawns. What is displayed is the same in both after every
        /// step, and everything is the same whenever all of it is open.
        #[test]
        fn a_long_run_of_edits_leaves_what_skipping_leaves_out_as_if_it_had_not() {
            for first in [0x2545_f491_4f6c_dd1d_u64, 3] {
                a_long_run(first, 300);
            }
        }

        fn a_long_run(first: u64, steps: usize) {
            let mut pair = Pair::new();
            let screens: Vec<Screen> = (0..5)
                .map(|index| pair.each(|world| screen(world, 30. * index as f32)))
                .collect();
            // Each world keeps its own two pictures alive.
            #[derive(Resource)]
            struct Pictures([Handle<Image>; 2]);
            pair.each(|world| {
                let pictures = Pictures([image(world, 8), image(world, 16)]);
                world.insert_resource(pictures);
            });
            let other_camera = pair.each(|world| world.spawn((Camera2d, camera(2.))).id());
            let mut spawned: Vec<Entity> = Vec::new();
            pair.update();

            // A fixed sequence: a small generator, so a failure names its step.
            let mut seed = first;
            let mut next = move |below: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % below as u64) as usize
            };
            for step in 0..steps {
                let own_z = next(screens.len());
                let s = screens[own_z];
                let own_z = own_z as i32 + 1;
                let kind = next(25);
                let value = next(1000);
                let to = screens[next(screens.len())];
                let victim =
                    (!spawned.is_empty()).then(|| spawned.swap_remove(next(spawned.len())));
                let made = pair.each(|world| {
                    match kind {
                        0 | 1 => {
                            let hidden =
                                world.get::<Visibility>(s.root) == Some(&Visibility::Hidden);
                            if hidden {
                                show(world, s.root);
                            } else {
                                hide(world, s.root);
                            }
                        }
                        2 | 3 => {
                            let at = if kind == 2 { s.panel } else { s.cell };
                            if world.get::<Node>(at).unwrap().display == Display::None {
                                expand(world, at);
                            } else {
                                collapse(world, at);
                            }
                        }
                        4 => {
                            world.get_mut::<Text>(s.label).unwrap().0 = format!("text {value}");
                        }
                        5 => {
                            world.get_mut::<TextSpan>(s.span).unwrap().0 = format!(" span {value}");
                        }
                        6 => {
                            world.get_mut::<TextFont>(s.label).unwrap().font_size =
                                FontSize::Px(10. + (value % 20) as f32);
                        }
                        7 => {
                            let picture = world.resource::<Pictures>().0[value % 2].clone();
                            world.get_mut::<ImageNode>(s.icon).unwrap().image = picture;
                        }
                        8 => {
                            world.get_mut::<Node>(s.cell).unwrap().width =
                                Val::Px(20. + (value % 50) as f32);
                        }
                        9 => {
                            // A cell, and whatever was spawned into it, to
                            // another screen's panel.
                            world.entity_mut(to.panel).add_child(s.cell);
                        }
                        10 | 11 => {
                            let span = world.spawn(TextSpan::new(" more")).id();
                            let text = world.spawn(Text::new(format!("new {value}"))).id();
                            world.entity_mut(text).add_child(span);
                            let parent = if kind == 10 { s.panel } else { s.cell };
                            world.entity_mut(parent).add_child(text);
                            return Some(text);
                        }
                        12 => {
                            if let Some(victim) = victim {
                                world.entity_mut(victim).despawn();
                            }
                        }
                        18 => {
                            world.get_mut::<ZIndex>(s.cell).unwrap().0 = (value % 5) as i32 - 2;
                        }
                        19 => {
                            // Its own z, shared with no other: a stack root
                            // beneath a closed node leaves the stack, and
                            // comes back to it after its equals.
                            if world.get::<GlobalZIndex>(s.icon).is_some() {
                                world.entity_mut(s.icon).remove::<GlobalZIndex>();
                            } else {
                                world.entity_mut(s.icon).insert(GlobalZIndex(own_z));
                            }
                        }
                        20 => {
                            // The other camera's target is rescaled.
                            let scale_factor = 1. + (value % 3) as f32;
                            *world.get_mut::<Camera>(other_camera).unwrap() = camera(scale_factor);
                        }
                        21..=23 => {
                            // Kept awake, or no longer: a root, a panel
                            // or a cell.
                            let at = [s.root, s.panel, s.cell][kind - 21];
                            if world.get::<KeepSubtreeAwake>(at).is_some() {
                                world.entity_mut(at).remove::<KeepSubtreeAwake>();
                            } else {
                                world.entity_mut(at).insert(KeepSubtreeAwake);
                            }
                        }
                        17 => {
                            // A spawned text to another screen's panel.
                            if let Some(victim) = victim {
                                world.entity_mut(to.panel).add_child(victim);
                            }
                        }
                        13 => {
                            let visible =
                                world.get::<Visibility>(s.label) == Some(&Visibility::Visible);
                            world.entity_mut(s.label).insert(if visible {
                                Visibility::Inherited
                            } else {
                                Visibility::Visible
                            });
                        }
                        15 => {
                            // A cell made a root, with whatever is in it.
                            world.entity_mut(s.cell).remove::<ChildOf>();
                        }
                        16 => {
                            world.entity_mut(s.panel).add_child(s.cell);
                        }
                        14 => {
                            if world.get::<UiTargetCamera>(s.root).is_some() {
                                world.entity_mut(s.root).remove::<UiTargetCamera>();
                            } else {
                                world
                                    .entity_mut(s.root)
                                    .insert(UiTargetCamera(other_camera));
                            }
                        }
                        _ => {
                            if value % 5 == 0 {
                                world.resource_mut::<UiScale>().0 = 1. + (value % 3) as f32 * 0.5;
                            }
                        }
                    }
                    None
                });
                spawned.extend(made);
                if kind != 12 {
                    spawned.extend(victim);
                }
                pair.update();
                pair.same_displayed(&format!("step {step} of {first} (kind {kind})"));
                // What is kept awake is what the scans leave it, closed or
                // not.
                let world = pair.skipping.world_mut();
                let nodes: Vec<Entity> = world
                    .query_filtered::<Entity, With<Node>>()
                    .iter(world)
                    .collect();
                for entity in nodes {
                    let world = pair.skipping.world();
                    let kept = core::iter::successors(Some(entity), |&at| {
                        world.get::<ChildOf>(at).map(ChildOf::parent)
                    })
                    .any(|at| world.get::<KeepSubtreeAwake>(at).is_some());
                    if kept {
                        assert!(!sleeps(world, entity), "{entity} at step {step} of {first}");
                        assert_eq!(
                            scanned(world, entity),
                            scanned(pair.reference.world(), entity),
                            "{entity} at step {step} of {first} (kind {kind})"
                        );
                    }
                }

                if step % 25 == 24 {
                    // Everything open: nothing may be left of having slept.
                    pair.each(|world| {
                        for s in &screens {
                            show(world, s.root);
                            expand(world, s.panel);
                            expand(world, s.cell);
                        }
                    });
                    pair.update();
                    pair.same(&format!("opening everything after step {step} of {first}"));
                    let world = pair.skipping.world_mut();
                    assert_eq!(
                        world
                            .query_filtered::<(), Or<(With<InClosedSubtree>, With<ClosedSubtree>)>>(
                            )
                            .iter(world)
                            .count(),
                        0
                    );
                }
            }
        }
    }
}
