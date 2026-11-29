#![expect(missing_docs, reason = "Not all docs are written yet, see #3492.")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://bevy.org/assets/icon.png",
    html_favicon_url = "https://bevy.org/assets/icon.png"
)]

//! This crate contains Bevy's UI system, which can be used to create UI for both 2D and 3D games
//! # Basic usage
//! Spawn UI elements with [`widget::Button`], [`ImageNode`](widget::ImageNode), [`Text`](prelude::Text) and [`Node`]
//! This UI is laid out with the Flexbox and CSS Grid layout models (see <https://cssreference.io/flexbox/>)

extern crate alloc;

pub mod auto_directional_navigation;
pub mod interaction_states;
pub mod measurement;
pub mod update;
pub mod widget;

pub mod gradients;
#[cfg(feature = "bevy_picking")]
pub mod picking_backend;
pub mod ui_transform;

use bevy_derive::{Deref, DerefMut};
#[cfg(feature = "bevy_picking")]
use bevy_picking::PickingSystems;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
mod accessibility;
pub use accessibility::AccessibilityUiSystems;
mod closed;
pub use closed::{
    repropagate_woken, update_closed_subtrees, ClosedSubtree, ClosedSubtreeChanges,
    ClosedSubtreeInputs, InClosedSubtree, KeepSubtreeAwake, SkipClosedSubtrees, SleepLooks, Slept,
};
// This module is not re-exported, but is instead made public.
// This is intended to discourage accidental use of the experimental API.
pub mod experimental;
mod focus;
mod geometry;
mod layout;
mod stack;
mod ui_node;

use bevy_text::{detect_text_needs_rerender, EditableTextSystems};
pub use focus::*;
pub use geometry::*;
pub use gradients::*;
pub use interaction_states::{
    Checkable, Checked, InteractionDisabled, Pressed, Selectable, Selected,
};
pub use layout::*;
pub use measurement::*;
pub use ui_node::*;
pub use ui_transform::*;
pub use widget::TextNodeFlags;

/// The UI prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    pub use crate::accessibility::AccessibleLabel;
    #[doc(hidden)]
    #[cfg(feature = "bevy_picking")]
    pub use crate::picking_backend::{UiPickingCamera, UiPickingPlugin, UiPickingSettings};
    #[doc(hidden)]
    pub use crate::widget::{Text, TextShadow, TextUiReader, TextUiWriter};
    #[expect(
        deprecated,
        reason = "Should be removed after 0.20 is released when Button & Interaction are removed."
    )]
    #[doc(hidden)]
    pub use crate::{widget::Button, Interaction};
    #[doc(hidden)]
    pub use {
        crate::{
            geometry::*,
            gradients::*,
            ui_node::*,
            ui_transform::*,
            widget::{ImageNode, InlineImage, Label, NodeImageMode, ViewportNode},
            UiScale,
        },
        // `bevy_sprite` re-exports for texture slicing
        bevy_sprite::{BorderRect, SliceScaleMode, SpriteImageMode, TextureSlicer},
        bevy_text::{EmSize, RemSize, TextBackgroundColor},
    };
}

use bevy_app::{prelude::*, AnimationSystems, HierarchyPropagatePlugin, PropagateSet};
use bevy_camera::CameraUpdateSystems;
use bevy_ecs::prelude::*;
use bevy_input::InputSystems;
pub use layout::clipping::{ClipChanges, ClipScratch, UiClipAudit};
use layout::ui_surface::UiSurface;
use stack::ui_stack_system;
pub use stack::{
    ComputedStackIndex, StackChanges, StackInputs, StackScratch, UiStack, UiStackAudit,
};
use update::{propagate_ui_target_cameras, update_clipping_system};

/// The basic plugin for Bevy UI
#[derive(Default)]
pub struct UiPlugin;

/// The label enum labeling the types of systems in the Bevy UI
#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum UiSystems {
    /// After this label, input interactions with UI entities have been updated for this frame.
    ///
    /// Runs in [`PreUpdate`].
    Focus,
    /// All UI systems in [`PostUpdate`] will run in or after this label.
    Prepare,
    /// Propagate UI component values needed by layout.
    Propagate,
    /// Update content requirements before layout.
    Content,
    /// After this label, the UI layout state has been updated.
    ///
    /// Runs in [`PostUpdate`].
    Layout,
    /// UI systems ordered after [`UiSystems::Layout`].
    ///
    /// Runs in [`PostUpdate`].
    PostLayout,
    /// After this label, the [`UiStack`] resource has been updated.
    ///
    /// Runs in [`PostUpdate`].
    Stack,
}

/// The current scale of the UI.
///
/// A multiplier to fixed-sized UI values.
/// **Note:** This will only affect fixed UI values like [`Val::Px`]
#[derive(Debug, Reflect, Resource, Deref, DerefMut)]
#[reflect(Resource, Debug, Default)]
pub struct UiScale(pub f32);

impl Default for UiScale {
    fn default() -> Self {
        Self(1.0)
    }
}

// Marks systems that can be ambiguous with [`widget::text_system`] if the `bevy_text` feature is enabled.
// See https://github.com/bevyengine/bevy/pull/11391 for more details.
#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
struct AmbiguousWithText;

#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
struct AmbiguousWithUpdateText2dLayout;

impl Plugin for UiPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<UiSurface>()
            .init_resource::<UiScale>()
            .init_resource::<UiStack>()
            .init_resource::<SkipClosedSubtrees>()
            .init_resource::<ClosedSubtreeChanges>()
            .register_required_components::<
                bevy_text::EditableText,
                widget::EditableTextContentSizeState,
            >()
            .configure_sets(
                PostUpdate,
                (
                    CameraUpdateSystems,
                    UiSystems::Prepare.after(AnimationSystems),
                    UiSystems::Propagate,
                    UiSystems::Content,
                    UiSystems::Layout,
                    UiSystems::PostLayout,
                )
                    .chain_weak(),
            )
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiTargetCamera>::default().in_set(UiSystems::Propagate),
            )
            // What sleeps beneath a closed node (closed.rs) is left out of
            // the propagation, and caught up when it wakes.
            .add_plugins(HierarchyPropagatePlugin::<
                ComputedUiTargetCamera,
                Without<InClosedSubtree>,
            >::new(PostUpdate))
            .configure_sets(
                PostUpdate,
                PropagateSet::<ComputedUiRenderTargetInfo>::default().in_set(UiSystems::Propagate),
            )
            .add_plugins(HierarchyPropagatePlugin::<
                ComputedUiRenderTargetInfo,
                Without<InClosedSubtree>,
            >::new(PostUpdate))
            .add_systems(
                PreUpdate,
                ui_focus_system.in_set(UiSystems::Focus).after(InputSystems),
            );

        #[cfg(feature = "bevy_picking")]
        app.add_plugins(picking_backend::UiPickingPlugin)
            .add_systems(
                First,
                widget::viewport_picking.in_set(PickingSystems::PostInput),
            );

        app.add_systems(
            PostUpdate,
            (
                update_closed_subtrees.in_set(UiSystems::Prepare),
                (
                    repropagate_woken::<ComputedUiTargetCamera>,
                    repropagate_woken::<ComputedUiRenderTargetInfo>,
                )
                    .after(update_closed_subtrees)
                    .in_set(UiSystems::Prepare),
                propagate_ui_target_cameras
                    .in_set(UiSystems::Prepare)
                    .before(bevy_app::TransformGizmoRenderStep),
                ui_layout_system
                    .in_set(UiSystems::Layout)
                    .ambiguous_with(bevy_sprite::update_text2d_layout),
                // The stack leaves out what is beneath a closed node: it is
                // built from this frame's closings and openings, not the last
                // one's.
                ui_stack_system
                    .in_set(UiSystems::Stack)
                    .after(update_closed_subtrees),
                update_clipping_system.in_set(UiSystems::PostLayout),
                // Potential conflicts: `Assets<Image>`
                // They run independently since `widget::image_node_system` will only ever observe
                // its own ImageNode, and `widget::text_system` & `bevy_text::update_text2d_layout`
                // will never modify a pre-existing `Image` asset.
                widget::update_image_content_size_system
                    .in_set(UiSystems::Content)
                    .in_set(AmbiguousWithText)
                    .in_set(AmbiguousWithUpdateText2dLayout),
                // Potential conflicts: `Assets<Image>`
                // `widget::text_system` and `bevy_text::update_text2d_layout` run independently
                // since this system will only ever update viewport images.
                widget::update_viewport_render_target_size
                    .in_set(UiSystems::PostLayout)
                    .in_set(AmbiguousWithText)
                    .in_set(AmbiguousWithUpdateText2dLayout),
            ),
        );

        // Nothing scans a sleeper for a new parent (closed.rs).
        app.add_observer(closed::note_reparented_sleeper);
        // Registered now, the two bundles have low ids: an archetype's insert
        // edges are an array as long as the highest bundle id it has seen.
        app.world_mut().register_bundle::<ClosedSubtree>();
        app.world_mut()
            .register_bundle::<(InClosedSubtree, bevy_text::TextUnwatched)>();

        app.add_plugins(accessibility::AccessibilityPlugin);

        app.add_observer(interaction_states::on_add_disabled)
            .add_observer(interaction_states::on_remove_disabled)
            .add_observer(interaction_states::on_add_checkable)
            .add_observer(interaction_states::on_remove_checkable)
            .add_observer(interaction_states::on_add_checked)
            .add_observer(interaction_states::on_remove_checked)
            .add_observer(interaction_states::on_add_selectable)
            .add_observer(interaction_states::on_remove_selectable)
            .add_observer(interaction_states::on_add_selected)
            .add_observer(interaction_states::on_remove_selected);

        build_text_interop(app);
    }
}

fn build_text_interop(app: &mut App) {
    // A text that woke this frame is named to `detect_text_needs_rerender`
    // by `update_closed_subtrees`: before it runs.
    app.configure_sets(
        PostUpdate,
        UiSystems::Prepare.before(detect_text_needs_rerender),
    );
    app.add_systems(
        PostUpdate,
        (
            widget::update_inline_image_boxes
                .before(detect_text_needs_rerender)
                .in_set(UiSystems::Content),
            widget::measure_text_system
                .after(detect_text_needs_rerender)
                .after(bevy_text::load_font_assets_into_font_collection)
                .in_set(UiSystems::Content)
                // Text and Text2d are independent.
                // Potential conflict: `Assets<Image>`
                // Since both systems will only ever insert new [`Image`] assets,
                // they will never observe each other's effects.
                .ambiguous_with(bevy_sprite::update_text2d_layout)
                // We assume Text is on disjoint UI entities to ImageNode and UiTextureAtlasImage
                // FIXME: Add an archetype invariant for this https://github.com/bevyengine/bevy/issues/1481.
                .ambiguous_with(widget::update_image_content_size_system)
                .ambiguous_with(EditableTextSystems),
            widget::text_system
                .in_set(UiSystems::PostLayout)
                .after(bevy_text::load_font_assets_into_font_collection)
                .before(bevy_asset::AssetEventSystems)
                // Text2d and bevy_ui text are entirely on separate entities,
                // but their glyphs go into the same textures, in the order
                // they are laid out in: which of the two comes first is
                // settled, so that a glyph lies where it lay in the last run.
                .after(bevy_sprite::update_text2d_layout)
                .ambiguous_with(bevy_sprite::calculate_bounds_text2d),
            (
                widget::update_editable_text_content_size,
                widget::update_editable_text_styles,
            )
                .chain()
                .in_set(UiSystems::Content)
                .after(bevy_text::load_font_assets_into_font_collection)
                .before(EditableTextSystems)
                .ambiguous_with(widget::update_image_content_size_system)
                .ambiguous_with(widget::measure_text_system)
                .ambiguous_with(bevy_sprite::update_text2d_layout),
            widget::sync_editable_text_viewports
                .after(UiSystems::Layout)
                .before(EditableTextSystems),
            widget::update_editable_text_layout
                .in_set(UiSystems::PostLayout)
                // This is unlikely to result in real conflicts,
                // as FocusChangeEvents only mutates internal state of InputFocus,
                // and editable_text_system only reads from it.
                // However, in case this changes in the future, this is a safer choice,
                // as editable_text_system or related systems could generate focus changes
                // which should be processed ASAP.
                .before(bevy_input_focus::InputFocusSystems::FocusChangeEvents)
                .before(bevy_asset::AssetEventSystems)
                // Its glyphs go into the textures the other texts' go into:
                // after theirs, every run.
                .after(widget::text_system)
                .ambiguous_with(bevy_sprite::calculate_bounds_text2d),
            sync_font_size_to_em_size
                .in_set(UiSystems::Content)
                .after(bevy_text::load_font_assets_into_font_collection),
        ),
    );

    app.configure_sets(
        PostUpdate,
        AmbiguousWithText.ambiguous_with(widget::text_system),
    );

    app.configure_sets(
        PostUpdate,
        AmbiguousWithUpdateText2dLayout.ambiguous_with(bevy_sprite::update_text2d_layout),
    );

    // We cannot set this up in bevy_text as this would create a circular dependency between bevy_ui and bevy_text
    app.configure_sets(
        PostUpdate,
        EditableTextSystems
            .after(UiSystems::Layout)
            .before(UiSystems::PostLayout),
    );
}
