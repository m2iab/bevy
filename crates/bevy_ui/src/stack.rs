//! This module contains the systems that update the stored UI nodes stack

#[cfg(feature = "ghost_nodes")]
use crate::experimental::GhostNode;
use crate::{
    closed::{ClosedSubtree, ClosedSubtreeChanges, InClosedSubtree},
    experimental::{UiChildren, UiRootNodes},
    GlobalZIndex, Node, ZIndex,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    lifecycle::RemovedComponents,
    prelude::*,
    system::SystemParam,
};
use bevy_reflect::std_traits::ReflectDefault;
use bevy_reflect::Reflect;
use core::ops::Range;

/// The order of the node in the UI layout.
/// Nodes with a higher stack index are drawn on top of and receive interactions before nodes with lower stack indices.
///
/// Automatically calculated in [`UiSystems::Stack`](`super::UiSystems::Stack`).
#[derive(Component, Default, PartialEq, Eq, Deref, DerefMut, Reflect)]
#[reflect(Component, Default)]
pub struct ComputedStackIndex(pub u32);

/// The current UI stack, which contains all UI nodes ordered by their depth (back-to-front).
///
/// The first entry is the furthest node from the camera and is the first one to get rendered
/// while the last entry is the first node to receive interactions.
#[derive(Debug, Resource, Default, Reflect)]
#[reflect(Resource, Default)]
pub struct UiStack {
    /// Partition of the `uinodes` list into disjoint slices of nodes that all share the same camera target.
    pub partition: Vec<Range<usize>>,
    /// List of UI nodes ordered from back-to-front
    pub uinodes: Vec<Entity>,
}

/// A debug check of [`ui_stack_system`], which builds the stack only in a frame
/// in which something it reads changed. Insert it to count the builds, and
/// set [`check`](Self::check) to have every other frame build the stack
/// anyway and compare.
#[derive(Debug, Resource, Default)]
pub struct UiStackAudit {
    /// In a frame the stack is kept, build it anyway, and panic if it is not
    /// the stack that is kept: something the system reads is missing from
    /// [`StackChanges`].
    pub check: bool,
    /// How many frames the stack was built in.
    pub built: u32,
    /// How many frames it was kept in.
    pub kept: u32,
}

/// A `StackRoot` can be either a root UI node, or a parented UI node with a `GlobalZIndex` component.
/// The stack root and its descedents, up to any nested `StackRoots`, occupy a contiguous range in the render stack.
#[derive(Ord, PartialOrd, PartialEq, Eq)]
pub(crate) struct StackRoot {
    global_z: i32,
    local_z: i32,
    new_or_changed: bool,
    previous_index: usize,
}

/// What [`ui_stack_system`] builds the stack from.
#[derive(SystemParam)]
pub struct StackInputs<'w, 's> {
    ui_root_nodes: UiRootNodes<'w, 's>,
    root_node_query: Query<
        'w,
        's,
        (
            Entity,
            Option<Ref<'static, GlobalZIndex>>,
            Option<Ref<'static, ZIndex>>,
        ),
    >,
    zindex_global_node_query: Query<
        'w,
        's,
        (
            Entity,
            Ref<'static, GlobalZIndex>,
            Option<Ref<'static, ZIndex>>,
        ),
        With<ComputedStackIndex>,
    >,
    ui_children: UiChildren<'w, 's>,
    zindex_query:
        Query<'w, 's, Option<&'static ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    closed_query: Query<'w, 's, (), With<ClosedSubtree>>,
    closed_changes: Option<Res<'w, ClosedSubtreeChanges>>,
    parents: Query<'w, 's, &'static ChildOf>,
}

/// An entity the stack holds or is reached through.
#[cfg(not(feature = "ghost_nodes"))]
type Stacked = With<Node>;
#[cfg(feature = "ghost_nodes")]
type Stacked = Or<(With<Node>, With<GhostNode>)>;

/// A change of something [`StackInputs`] reads on an entity: the half of
/// [`StackChanges`] that a scan finds.
type StackedChanged = (
    Stacked,
    // What sleeps beneath a closed node (closed.rs) is not in the stack, and
    // nothing of it is read.
    Without<InClosedSubtree>,
    Or<(
        // The roots, and what is reached from them.
        Added<Node>,
        Changed<ChildOf>,
        Changed<Children>,
        // The order, and what is a stack root.
        Changed<ZIndex>,
        Changed<GlobalZIndex>,
        // What the stack writes back, new or written by another.
        Changed<ComputedStackIndex>,
    )>,
);

/// Whether anything [`ui_stack_system`] reads has changed since its last
/// run: with nothing changed, the stack it would build is the stack it has.
///
/// THE LIST: whatever [`StackInputs`] comes to read has its changes named
/// here, in [`StackedChanged`] for a component written or added and
/// below for one removed, or the stack goes stale. [`UiStackAudit::check`]
/// finds a read that is missing.
#[derive(SystemParam)]
pub struct StackChanges<'w, 's> {
    removed_nodes: RemovedComponents<'w, 's, Node>,
    removed_child_of: RemovedComponents<'w, 's, ChildOf>,
    removed_children: RemovedComponents<'w, 's, Children>,
    removed_zindex: RemovedComponents<'w, 's, ZIndex>,
    removed_global_zindex: RemovedComponents<'w, 's, GlobalZIndex>,
    removed_stack_index: RemovedComponents<'w, 's, ComputedStackIndex>,
    #[cfg(feature = "ghost_nodes")]
    changed_ghosts: Query<'w, 's, (), Added<GhostNode>>,
    #[cfg(feature = "ghost_nodes")]
    removed_ghosts: RemovedComponents<'w, 's, GhostNode>,
    /// Closed nodes are stacked without what is beneath them.
    closed_changes: Option<Res<'w, ClosedSubtreeChanges>>,
}

impl StackChanges<'_, '_> {
    /// Whether anything of the list changed, the scan of
    /// [`StackedChanged`] apart. Every reader is read to its end.
    fn any(&mut self) -> bool {
        let removed = self.removed_nodes.read().count()
            + self.removed_child_of.read().count()
            + self.removed_children.read().count()
            + self.removed_zindex.read().count()
            + self.removed_global_zindex.read().count()
            + self.removed_stack_index.read().count();
        #[cfg(feature = "ghost_nodes")]
        let removed = removed
            + self.removed_ghosts.read().count()
            + usize::from(!self.changed_ghosts.is_empty());
        removed > 0
            || self
                .closed_changes
                .as_ref()
                .is_some_and(|changes| changes.any())
    }
}

/// Buffers [`ui_stack_system`] keeps between runs.
#[derive(Default)]
pub struct StackScratch {
    cache: Vec<(Entity, i32)>,
    stack_roots: Vec<(Entity, StackRoot)>,
    stack_root_order: EntityHashMap<usize>,
    visited_stack_roots: EntityHashSet,
    built: UiStack,
}

/// Generates the render stack for UI nodes.
///
/// Create a list of `StackRoot`s from parentless entities and entities with a `GlobalZIndex` component.
/// Then build the `UiStack` from a walk of the existing layout trees starting from each stack root,
/// filtering branches by `Without<GlobalZIndex>`so that we don't revisit nodes.
///
/// The stack is built in a frame in which something it is built from changed
/// ([`StackChanges`]), and kept as it is in every other.
pub fn ui_stack_system(
    mut scratch: Local<StackScratch>,
    mut ui_stack: ResMut<UiStack>,
    inputs: StackInputs,
    mut changes: StackChanges,
    mut indices: ParamSet<(Query<(), StackedChanged>, Query<&mut ComputedStackIndex>)>,
    mut audit: Option<ResMut<UiStackAudit>>,
) {
    let scratch = &mut *scratch;
    // Not short-circuited: each of them is read every run.
    let changed = changes.any() | !indices.p0().is_empty() | ui_stack.is_changed();
    if !changed {
        let Some(audit) = &mut audit else {
            return;
        };
        audit.kept += 1;
        if audit.check {
            build_stack(&inputs, &ui_stack, scratch);
            let update_query = indices.p1();
            assert!(
                scratch.built.uinodes == ui_stack.uinodes
                    && scratch.built.partition == ui_stack.partition
                    && ui_stack
                        .uinodes
                        .iter()
                        .enumerate()
                        .all(|(index, &entity)| update_query
                            .get(entity)
                            .is_ok_and(|stack_index| stack_index.0 == index as u32)),
                "the UI stack was kept in a frame it would have been built differently: \
                something ui_stack_system reads is not in StackChanges"
            );
        }
        return;
    }
    if let Some(audit) = &mut audit {
        audit.built += 1;
    }

    build_stack(&inputs, &ui_stack, scratch);
    core::mem::swap(&mut *ui_stack, &mut scratch.built);

    let mut update_query = indices.p1();
    for (i, entity) in ui_stack.uinodes.iter().enumerate() {
        if let Ok(mut stack_index) = update_query.get_mut(*entity) {
            stack_index.set_if_neq(ComputedStackIndex(i as u32));
        }
    }
}

/// Builds the stack that follows `previous` into `scratch.built`.
fn build_stack(inputs: &StackInputs, previous: &UiStack, scratch: &mut StackScratch) {
    let StackScratch {
        cache,
        stack_roots,
        stack_root_order,
        visited_stack_roots,
        built,
    } = scratch;
    // A closed node's descendants (closed.rs) are left out of the stack:
    // nothing draws, picks or focuses them until it opens.
    let closed_changes = inputs.closed_changes.as_deref();
    let skips_below = |entity: Entity| {
        closed_changes.is_some_and(|changes| {
            changes.unstacks_below(entity, inputs.closed_query.contains(entity))
        })
    };
    stack_root_order.clear();
    for (order, partition) in previous.partition.iter().enumerate() {
        stack_root_order.insert(previous.uinodes[partition.start], order);
    }
    built.partition.clear();
    built.uinodes.clear();
    visited_stack_roots.clear();

    for (id, maybe_global_zindex, maybe_zindex) in inputs
        .root_node_query
        .iter_many(inputs.ui_root_nodes.iter())
        .matched()
    {
        let previous = stack_root_order.get(&id).copied();
        stack_roots.push((
            id,
            StackRoot {
                global_z: maybe_global_zindex.as_ref().map(|z| z.0).unwrap_or(0),
                local_z: maybe_zindex.as_ref().map(|z| z.0).unwrap_or(0),
                new_or_changed: previous.is_none()
                    || maybe_global_zindex.as_ref().is_some_and(Ref::is_changed)
                    || maybe_zindex.as_ref().is_some_and(Ref::is_changed),
                previous_index: previous.unwrap_or(usize::MAX),
            },
        ));
        visited_stack_roots.insert(id);
    }

    for (id, global_zindex, maybe_zindex) in inputs.zindex_global_node_query.iter() {
        if visited_stack_roots.contains(&id) {
            continue;
        }
        // Not out of a closed subtree either.
        if inputs.parents.iter_ancestors(id).any(&skips_below) {
            continue;
        }

        let previous = stack_root_order.get(&id).copied();
        stack_roots.push((
            id,
            StackRoot {
                global_z: global_zindex.0,
                local_z: maybe_zindex.as_ref().map(|z| z.0).unwrap_or(0),
                new_or_changed: previous.is_none()
                    || global_zindex.is_changed()
                    || maybe_zindex.as_ref().is_some_and(Ref::is_changed),
                previous_index: previous.unwrap_or(usize::MAX),
            },
        ));
    }

    // An unstable sort is sufficient here. Roots that are equal must be new, and we
    // only care about maintaining stability across frames.
    stack_roots.sort_unstable_by(|(_, a), (_, b)| a.cmp(b));

    for (root_entity, _) in stack_roots.drain(..) {
        let start = built.uinodes.len();
        update_uistack_recursive(
            cache,
            root_entity,
            &inputs.ui_children,
            &inputs.zindex_query,
            &skips_below,
            &mut built.uinodes,
        );
        let end = built.uinodes.len();
        built.partition.push(start..end);
    }
}

fn update_uistack_recursive(
    child_buffer: &mut Vec<(Entity, i32)>,
    node_entity: Entity,
    ui_children: &UiChildren,
    zindex_query: &Query<Option<&ZIndex>, (With<ComputedStackIndex>, Without<GlobalZIndex>)>,
    skips_below: &dyn Fn(Entity) -> bool,
    ui_stack: &mut Vec<Entity>,
) {
    ui_stack.push(node_entity);
    if skips_below(node_entity) {
        return;
    }

    let start = child_buffer.len();
    child_buffer.extend(
        ui_children
            .iter_ui_children(node_entity)
            .filter_map(|child_entity| {
                zindex_query
                    .get(child_entity)
                    .ok()
                    .map(|zindex| (child_entity, zindex.map(|zindex| zindex.0).unwrap_or(0)))
            }),
    );
    let end = child_buffer.len();

    child_buffer[start..end].sort_by_key(|child| child.1);

    for index in start..end {
        let child_entity = child_buffer[index].0;
        update_uistack_recursive(
            child_buffer,
            child_entity,
            ui_children,
            zindex_query,
            skips_below,
            ui_stack,
        );
    }

    child_buffer.truncate(start);
}

#[cfg(test)]
mod tests {
    use bevy_ecs::{
        component::Component,
        hierarchy::ChildOf,
        schedule::Schedule,
        system::Commands,
        world::{CommandQueue, World},
    };

    use crate::{GlobalZIndex, Node, UiStack, ZIndex};

    use super::ui_stack_system;

    #[derive(Component, PartialEq, Debug, Clone)]
    struct Label(&'static str);

    fn node_with_global_and_local_zindex(
        name: &'static str,
        global_zindex: i32,
        local_zindex: i32,
    ) -> (Label, Node, GlobalZIndex, ZIndex) {
        (
            Label(name),
            Node::default(),
            GlobalZIndex(global_zindex),
            ZIndex(local_zindex),
        )
    }

    fn node_with_global_zindex(
        name: &'static str,
        global_zindex: i32,
    ) -> (Label, Node, GlobalZIndex) {
        (Label(name), Node::default(), GlobalZIndex(global_zindex))
    }

    fn node_with_zindex(name: &'static str, zindex: i32) -> (Label, Node, ZIndex) {
        (Label(name), Node::default(), ZIndex(zindex))
    }

    fn node_without_zindex(name: &'static str) -> (Label, Node) {
        (Label(name), Node::default())
    }

    /// Tests the UI Stack system.
    ///
    /// This tests for siblings default ordering according to their insertion order, but it
    /// can't test the same thing for UI roots. UI roots having no parents, they do not have
    /// a stable ordering that we can test against. If we test it, it may pass now and start
    /// failing randomly in the future because of some unrelated `bevy_ecs` change.
    #[test]
    fn test_ui_stack_system() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_zindex("0", 2));

        commands
            .spawn(node_with_zindex("1", 1))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("1-0"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-0-0"));
                        parent.spawn(node_without_zindex("1-0-1"));
                        parent.spawn(node_with_zindex("1-0-2", -1));
                    });
                parent.spawn(node_without_zindex("1-1"));
                parent
                    .spawn(node_with_global_zindex("1-2", -1))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("1-2-0"));
                        parent.spawn(node_with_global_zindex("1-2-1", -3));
                        parent
                            .spawn(node_without_zindex("1-2-2"))
                            .with_children(|_| ());
                        parent.spawn(node_without_zindex("1-2-3"));
                    });
                parent.spawn(node_without_zindex("1-3"));
            });

        commands
            .spawn(node_without_zindex("2"))
            .with_children(|parent| {
                parent
                    .spawn(node_without_zindex("2-0"))
                    .with_children(|_parent| ());
                parent
                    .spawn(node_without_zindex("2-1"))
                    .with_children(|parent| {
                        parent.spawn(node_without_zindex("2-1-0"));
                    });
            });

        commands.spawn(node_with_global_zindex("3", -2));

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1-2-1")), // GlobalZIndex(-3)
            (Label("3")),     // GlobalZIndex(-2)
            (Label("1-2")),   // GlobalZIndex(-1)
            (Label("1-2-0")),
            (Label("1-2-2")),
            (Label("1-2-3")),
            (Label("2")),
            (Label("2-0")),
            (Label("2-1")),
            (Label("2-1-0")),
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
            (Label("0")), // GlobalZIndex(2)
        ];
        assert_eq!(actual_result, expected_result);

        // Test partitioning
        let last_part = ui_stack.partition.last().unwrap();
        assert_eq!(last_part.len(), 1);
        let last_entity = ui_stack.uinodes[last_part.start];
        assert_eq!(*query.get(&world, last_entity).unwrap(), Label("0"));

        let actual_result = ui_stack.uinodes[ui_stack.partition[4].clone()]
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();
        let expected_result = vec![
            (Label("1")), // ZIndex(1)
            (Label("1-0")),
            (Label("1-0-2")), // ZIndex(-1)
            (Label("1-0-0")),
            (Label("1-0-1")),
            (Label("1-1")),
            (Label("1-3")),
        ];
        assert_eq!(actual_result, expected_result);
    }

    #[test]
    fn test_with_equal_global_zindex_zindex_decides_order() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut queue = CommandQueue::default();
        let mut commands = Commands::new(&mut queue, &world);
        commands.spawn(node_with_global_and_local_zindex("0", -1, 1));
        commands.spawn(node_with_global_and_local_zindex("1", -1, 2));
        commands.spawn(node_with_global_and_local_zindex("2", 1, 3));
        commands.spawn(node_with_global_and_local_zindex("3", 1, -3));
        commands
            .spawn(node_without_zindex("4"))
            .with_children(|builder| {
                builder.spawn(node_with_global_and_local_zindex("5", 0, -1));
                builder.spawn(node_with_global_and_local_zindex("6", 0, 1));
                builder.spawn(node_with_global_and_local_zindex("7", -1, -1));
                builder.spawn(node_with_global_zindex("8", 1));
            });

        queue.apply(&mut world);

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);
        schedule.run(&mut world);

        let mut query = world.query::<&Label>();
        let ui_stack = world.resource::<UiStack>();
        let actual_result = ui_stack
            .uinodes
            .iter()
            .map(|entity| query.get(&world, *entity).unwrap().clone())
            .collect::<Vec<_>>();

        let expected_result = vec![
            (Label("7")),
            (Label("0")),
            (Label("1")),
            (Label("5")),
            (Label("4")),
            (Label("6")),
            (Label("3")),
            (Label("8")),
            (Label("2")),
        ];

        assert_eq!(actual_result, expected_result);

        assert_eq!(ui_stack.partition.len(), expected_result.len());
        for (i, part) in ui_stack.partition.iter().enumerate() {
            assert_eq!(*part, i..i + 1);
        }
    }

    #[test]
    fn order_of_stack_roots_should_be_preserved_between_frames() {
        #[derive(Component)]
        struct Marker;
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);

        for _ in 0..10 {
            world.spawn((Node::default(), GlobalZIndex(0)));
        }

        schedule.run(&mut world);

        let uinodes = world.resource::<UiStack>().uinodes.clone();

        for marked_entity in uinodes.iter().take(3) {
            world.entity_mut(*marked_entity).insert(Marker);
        }

        schedule.run(&mut world);

        assert_eq!(uinodes, world.resource::<UiStack>().uinodes);
    }

    #[test]
    fn last_updated_stack_root_should_be_on_top() {
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);

        for _ in 0..10 {
            world.spawn((Node::default(), GlobalZIndex(0)));
        }

        schedule.run(&mut world);

        let first = world.resource::<UiStack>().uinodes[0];

        world.entity_mut(first).insert(GlobalZIndex(0));

        schedule.run(&mut world);

        assert_eq!(first, *world.resource::<UiStack>().uinodes.last().unwrap());

        let first = world.resource::<UiStack>().uinodes[0];

        world.entity_mut(first).insert(ZIndex(0));

        schedule.run(&mut world);

        assert_eq!(first, *world.resource::<UiStack>().uinodes.last().unwrap());
    }

    #[test]
    fn order_of_parented_stack_roots_should_be_preserved_between_frames() {
        #[derive(Component)]
        struct Marker;
        let mut world = World::default();
        world.init_resource::<UiStack>();

        let mut schedule = Schedule::default();
        schedule.add_systems(ui_stack_system);

        let parent = world.spawn(Node::default()).id();
        for _ in 0..10 {
            world.spawn((Node::default(), GlobalZIndex(0), ChildOf(parent)));
        }

        schedule.run(&mut world);

        let uinodes = world.resource::<UiStack>().uinodes.clone();

        for marked_entity in uinodes.iter().filter(|entity| **entity != parent).take(3) {
            world.entity_mut(*marked_entity).insert(Marker);
        }

        schedule.run(&mut world);

        assert_eq!(uinodes, world.resource::<UiStack>().uinodes);
    }
}
