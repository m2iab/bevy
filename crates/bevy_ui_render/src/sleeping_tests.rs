//! What sleeps beneath a closed node (`bevy_ui`'s `InClosedSubtree`) is left out
//! of the extraction's scans, and extracted afresh the frame it wakes.

use crate::{
    box_shadow::{extract_shadows, ExtractedBoxShadows},
    extract_uinode_changes,
    gradient::{extract_gradients, ExtractedGradients},
    ui_texture_slice_pipeline::{extract_ui_texture_slices, ExtractedUiTextureSlices},
    ExtractedUiNodes,
};
use bevy_app::{App, HierarchyPropagatePlugin, PostUpdate, PropagateSet};
use bevy_asset::{Assets, Handle};
use bevy_camera::{
    visibility::{InheritedVisibility, Visibility},
    Camera, Camera2d, ComputedCameraValues, RenderTargetInfo, Viewport,
};
use bevy_color::{Color, LinearRgba};
use bevy_ecs::{prelude::*, system::SystemId};
use bevy_image::TextureAtlasLayout;
use bevy_math::{UVec2, Vec2};
use bevy_render::{
    sync_world::{MainEntity, RenderEntity},
    MainWorld,
};
use bevy_sprite::TextureSlicer;
use bevy_text::{TextColor, TextSpan};
use bevy_ui::{
    prelude::*,
    repropagate_woken,
    update::propagate_ui_target_cameras,
    update_closed_subtrees,
    widget::{NodeImageMode, Text},
    BackgroundGradient, ClosedSubtreeChanges, ComputedUiRenderTargetInfo, ComputedUiTargetCamera,
    InClosedSubtree, IsDefaultUiCamera, KeepSubtreeAwake, LinearGradient, SkipClosedSubtrees,
};
use bevy_utils::default;

/// A main world whose closed subtrees are kept, and a render world the
/// extraction's change scans run in.
struct Rig {
    app: App,
    render: World,
    systems: [SystemId; 4],
}

type Target = ComputedUiTargetCamera;
type Info = ComputedUiRenderTargetInfo;

impl Rig {
    fn new(skip: bool) -> Self {
        let mut app = App::new();
        app.add_plugins((
            HierarchyPropagatePlugin::<Target, Without<InClosedSubtree>>::new(PostUpdate),
            HierarchyPropagatePlugin::<Info, Without<InClosedSubtree>>::new(PostUpdate),
        ));
        app.init_resource::<UiScale>()
            .init_resource::<ClosedSubtreeChanges>()
            .init_resource::<Assets<TextureAtlasLayout>>()
            .insert_resource(SkipClosedSubtrees(skip));
        #[cfg(feature = "bevy_ui_debug")]
        app.init_resource::<crate::GlobalUiDebugOptions>();
        app.add_systems(
            PostUpdate,
            (
                update_closed_subtrees,
                (repropagate_woken::<Target>, repropagate_woken::<Info>),
                propagate_ui_target_cameras,
            )
                .chain(),
        );
        for set in [
            PropagateSet::<Target>::default().intern(),
            PropagateSet::<Info>::default().intern(),
        ] {
            app.configure_sets(PostUpdate, set.after(propagate_ui_target_cameras));
        }
        let mut render = World::new();
        render.init_resource::<MainWorld>();
        render.init_resource::<ExtractedUiNodes>();
        render.init_resource::<ExtractedBoxShadows>();
        render.init_resource::<ExtractedGradients>();
        render.init_resource::<ExtractedUiTextureSlices>();
        let view = render.spawn_empty().id();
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
            IsDefaultUiCamera,
            RenderEntity::from(view),
        ));
        let systems = [
            render.register_system(extract_uinode_changes),
            render.register_system(extract_shadows),
            render.register_system(extract_gradients),
            render.register_system(extract_ui_texture_slices),
        ];
        Self {
            app,
            render,
            systems,
        }
    }

    /// A frame of the main world, then the extraction's scans of it.
    fn frame(&mut self) {
        self.app.update();
        let main = core::mem::take(self.app.world_mut());
        **self.render.resource_mut::<MainWorld>() = main;
        for system in self.systems {
            self.render.run_system(system).unwrap();
        }
        let main = core::mem::take(&mut **self.render.resource_mut::<MainWorld>());
        *self.app.world_mut() = main;
    }

    /// Whether the scan of this frame took `entity` as changed.
    fn changed(&self, entity: Entity) -> bool {
        self.render
            .resource::<ExtractedUiNodes>()
            .changed
            .contains(&MainEntity::from(entity))
    }

    fn shadow(&self, entity: Entity) -> Option<LinearRgba> {
        let shadows = self.render.resource::<ExtractedBoxShadows>();
        let (_, shadows) = shadows.box_shadows.get(&MainEntity::from(entity))?;
        shadows.values().next().map(|shadow| shadow.color)
    }

    fn gradients(&self, entity: Entity) -> usize {
        let gradients = self.render.resource::<ExtractedGradients>();
        gradients
            .items
            .get(&MainEntity::from(entity))
            .map_or(0, |(_, gradients)| gradients.len())
    }

    fn slice_color(&self, entity: Entity) -> Option<LinearRgba> {
        let slices = self.render.resource::<ExtractedUiTextureSlices>();
        let (_, slices) = slices.slices.get(&MainEntity::from(entity))?;
        slices.values().next().map(|slice| slice.color)
    }
}

/// A root with, beneath it, a cell that has a shadow, a gradient and a
/// sliced image, and a text with a span.
#[derive(Clone, Copy)]
struct Screen {
    root: Entity,
    cell: Entity,
    label: Entity,
    span: Entity,
}

const RED: Color = Color::srgb(1., 0., 0.);
const BLUE: Color = Color::srgb(0., 0., 1.);

fn shadow(color: Color) -> BoxShadow {
    BoxShadow::new(color, Val::Px(2.), Val::Px(2.), Val::Px(0.), Val::Px(1.))
}

fn screen(world: &mut World) -> Screen {
    let span = world.spawn(TextSpan::new("span")).id();
    let label = world.spawn(Text::new("label")).add_child(span).id();
    let cell = world
        .spawn((
            Node::default(),
            shadow(RED),
            BackgroundGradient::from(LinearGradient::to_right(vec![
                ColorStop::new(RED, Val::Percent(0.)),
                ColorStop::new(BLUE, Val::Percent(100.)),
            ])),
            ImageNode {
                // Any image but the transparent one.
                image: Handle::default(),
                image_mode: NodeImageMode::Sliced(TextureSlicer::default()),
                color: RED,
                ..default()
            },
        ))
        .id();
    let root = world
        .spawn(Node::default())
        .add_children(&[cell, label])
        .id();
    // No layout runs here: the nodes are given a size as an owner would.
    for entity in [root, cell, label] {
        world.get_mut::<ComputedNode>(entity).unwrap().size = Vec2::splat(40.);
    }
    Screen {
        root,
        cell,
        label,
        span,
    }
}

/// Hides or shows a root, and writes what the visibility propagation would
/// beneath it. With `quietly` no change is recorded beneath the root, so
/// that only having woken can bring those nodes to the extraction.
fn set_shown(world: &mut World, s: Screen, shown: bool, quietly: bool) {
    world.entity_mut(s.root).insert(if shown {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    });
    let visibility = if shown {
        InheritedVisibility::VISIBLE
    } else {
        InheritedVisibility::HIDDEN
    };
    *world.get_mut::<InheritedVisibility>(s.root).unwrap() = visibility;
    for entity in [s.cell, s.label] {
        let mut inherited = world.get_mut::<InheritedVisibility>(entity).unwrap();
        if quietly {
            *inherited.bypass_change_detection() = visibility;
        } else {
            *inherited = visibility;
        }
    }
}

/// The same step, then a frame, in both.
fn each(rigs: [&mut Rig; 2], step: &dyn Fn(&mut World)) {
    for rig in rigs {
        step(rig.app.world_mut());
        rig.frame();
    }
}

#[test]
fn what_sleeps_is_not_scanned_and_is_extracted_afresh_when_it_wakes() {
    let mut skipping = Rig::new(true);
    let mut reference = Rig::new(false);
    let s = screen(skipping.app.world_mut());
    assert_eq!(s.cell, screen(reference.app.world_mut()).cell);

    each([&mut skipping, &mut reference], &|world| {
        set_shown(world, s, true, false);
    });
    each([&mut skipping, &mut reference], &|_| {});
    for rig in [&skipping, &reference] {
        assert!(!rig.changed(s.cell) && !rig.changed(s.label));
        assert_eq!(rig.shadow(s.cell), Some(RED.to_linear()));
        assert_eq!(rig.gradients(s.cell), 1);
        assert_eq!(rig.slice_color(s.cell), Some(RED.to_linear()));
    }

    // The frame it closes it does not sleep yet: the scans see it go.
    each([&mut skipping, &mut reference], &|world| {
        set_shown(world, s, false, false);
    });
    for rig in [&skipping, &reference] {
        assert!(rig.changed(s.cell) && rig.changed(s.label));
        assert_eq!(rig.shadow(s.cell), None);
        assert_eq!(rig.gradients(s.cell), 0);
        assert_eq!(rig.slice_color(s.cell), None);
    }
    // A node moved into it in the next frame, the frame the rest of it falls
    // asleep, is not marked with the rest: the scans see it go too.
    let other = screen(skipping.app.world_mut());
    assert_eq!(other.cell, screen(reference.app.world_mut()).cell);
    each([&mut skipping, &mut reference], &|world| {
        set_shown(world, other, true, false);
        set_shown(world, s, true, false);
    });
    each([&mut skipping, &mut reference], &|world| {
        set_shown(world, s, false, false);
    });
    assert_eq!(skipping.shadow(other.cell), Some(RED.to_linear()));
    each([&mut skipping, &mut reference], &|world| {
        world.entity_mut(s.root).add_child(other.cell);
        *world.get_mut::<InheritedVisibility>(other.cell).unwrap() = InheritedVisibility::HIDDEN;
    });
    for rig in [&skipping, &reference] {
        assert!(rig.changed(other.cell));
        assert_eq!(rig.shadow(other.cell), None);
    }
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(s.cell)
        .is_some());
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(other.cell)
        .is_none());
    each([&mut skipping, &mut reference], &|_| {});
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(other.cell)
        .is_some());
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(s.span)
        .is_some());

    // Written in its sleep: the scans do not visit it.
    each([&mut skipping, &mut reference], &|world| {
        *world.get_mut::<BackgroundColor>(s.cell).unwrap() = BackgroundColor(BLUE);
        *world.get_mut::<BoxShadow>(s.cell).unwrap() = shadow(BLUE);
        world
            .get_mut::<BackgroundGradient>(s.cell)
            .unwrap()
            .0
            .clear();
        world.get_mut::<ImageNode>(s.cell).unwrap().color = BLUE;
        world.entity_mut(s.span).insert(TextColor(BLUE));
    });
    assert!(!skipping.changed(s.cell) && !skipping.changed(s.label));
    assert!(reference.changed(s.cell) && reference.changed(s.label));

    // A component removed in its sleep is no scan's to find: it is honoured
    // at once.
    each([&mut skipping, &mut reference], &|world| {
        world.entity_mut(s.cell).remove::<BorderColor>();
    });
    assert!(skipping.changed(s.cell) && reference.changed(s.cell));
    each([&mut skipping, &mut reference], &|_| {});
    assert!(!skipping.changed(s.cell) && !reference.changed(s.cell));

    // It wakes: taken as changed, though nothing was written this frame,
    // and extracted as it now is.
    skipping
        .app
        .world_mut()
        .get_mut::<BackgroundGradient>(s.cell)
        .unwrap()
        .0 = vec![LinearGradient::to_right(vec![
        ColorStop::new(BLUE, Val::Percent(0.)),
        ColorStop::new(RED, Val::Percent(100.)),
    ])
    .into()];
    skipping.frame();
    assert!(!skipping.changed(s.cell));
    set_shown(skipping.app.world_mut(), s, true, true);
    skipping.frame();
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(s.cell)
        .is_none());
    assert!(skipping.changed(s.cell) && skipping.changed(s.label));
    assert_eq!(skipping.shadow(s.cell), Some(BLUE.to_linear()));
    assert_eq!(skipping.gradients(s.cell), 1);
    assert_eq!(skipping.slice_color(s.cell), Some(BLUE.to_linear()));
    skipping.frame();
    assert!(!skipping.changed(s.cell) && !skipping.changed(s.label));
}

/// A hidden screen kept awake (`KeepSubtreeAwake`) is scanned by the
/// extraction as it changes, as a screen that never slept is; and when the
/// mark comes off, it is left out again.
#[test]
fn what_is_kept_awake_is_scanned_though_it_is_closed() {
    let mut skipping = Rig::new(true);
    let mut reference = Rig::new(false);
    let s = screen(skipping.app.world_mut());
    assert_eq!(s.cell, screen(reference.app.world_mut()).cell);
    each([&mut skipping, &mut reference], &|world| {
        world.entity_mut(s.root).insert(KeepSubtreeAwake);
        set_shown(world, s, true, false);
    });
    each([&mut skipping, &mut reference], &|world| {
        set_shown(world, s, false, false);
    });
    for _ in 0..3 {
        each([&mut skipping, &mut reference], &|_| {});
    }
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(s.cell)
        .is_none());
    assert!(!skipping.changed(s.cell) && !reference.changed(s.cell));

    each([&mut skipping, &mut reference], &|world| {
        *world.get_mut::<BackgroundColor>(s.cell).unwrap() = BackgroundColor(BLUE);
        world.entity_mut(s.span).insert(TextColor(BLUE));
    });
    for rig in [&skipping, &reference] {
        assert!(rig.changed(s.cell) && rig.changed(s.label));
    }

    each([&mut skipping, &mut reference], &|world| {
        world.entity_mut(s.root).remove::<KeepSubtreeAwake>();
    });
    each([&mut skipping, &mut reference], &|_| {});
    assert!(skipping
        .app
        .world()
        .get::<InClosedSubtree>(s.cell)
        .is_some());
    each([&mut skipping, &mut reference], &|world| {
        *world.get_mut::<BackgroundColor>(s.cell).unwrap() = BackgroundColor(RED);
    });
    assert!(!skipping.changed(s.cell) && reference.changed(s.cell));
}
