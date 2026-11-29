//! Counts what the UI pass draws and what the font atlases hold, for the
//! examples that measure them.
//!
//! The numbers are filled in while a frame runs and read after it:
//! [`UiStats::views`] has, for every view with UI, how many items its phase
//! held and how many draws they made; the rest says how many textures the
//! font atlases own, how many glyphs they hold and how many bytes they keep
//! in the main world and on the GPU.

use std::sync::{Arc, Mutex};

use bevy::{
    asset::AssetId,
    image::TextureFormatPixelInfo,
    platform::collections::HashSet,
    prelude::*,
    render::{
        render_asset::RenderAssets,
        render_phase::{PhaseItem, ViewSortedRenderPhases},
        texture::GpuImage,
        Render, RenderApp, RenderSystems,
    },
    text::FontAtlasSet,
    ui_render::TransparentUi,
};

/// What one frame's UI and the font atlases came to.
#[derive(Default, Clone, Debug)]
pub struct UiStats {
    /// Items and draws of every view that drew UI, the largest first.
    pub views: Vec<(usize, usize)>,
    /// The textures the font atlases own.
    pub pages: Vec<AssetId<Image>>,
    /// The sizes of those textures, in the main world's order.
    pub page_sizes: Vec<UVec2>,
    /// How many atlases (a face at a size) there are.
    pub atlases: usize,
    /// How many glyphs the atlases hold.
    pub glyphs: usize,
    /// The bytes of the font textures kept in the main world.
    pub main_bytes: usize,
    /// The bytes of the font textures on the GPU.
    pub gpu_bytes: usize,
}

impl UiStats {
    /// Items of all the views.
    pub fn items(&self) -> usize {
        self.views.iter().map(|view| view.0).sum()
    }

    /// Draws of all the views.
    pub fn draws(&self) -> usize {
        self.views.iter().map(|view| view.1).sum()
    }
}

/// The stats, shared by the main world and the render world.
#[derive(Resource, Clone, Default)]
pub struct SharedUiStats(pub Arc<Mutex<UiStats>>);

/// Fills [`SharedUiStats`] every frame.
pub struct UiStatsPlugin;

impl Plugin for UiStatsPlugin {
    fn build(&self, app: &mut App) {
        let shared = SharedUiStats::default();
        app.insert_resource(shared.clone())
            .add_systems(Last, count_font_pages);
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.insert_resource(shared).add_systems(
                Render,
                count_ui_draws
                    .after(RenderSystems::PrepareBindGroups)
                    .before(RenderSystems::Render),
            );
        }
    }
}

fn count_font_pages(
    stats: Res<SharedUiStats>,
    font_atlas_set: Res<FontAtlasSet>,
    images: Res<Assets<Image>>,
) {
    let mut pages: Vec<AssetId<Image>> = Vec::new();
    let mut seen = HashSet::new();
    let mut atlases = 0;
    let mut glyphs = 0;
    for font_atlases in font_atlas_set.values() {
        atlases += 1;
        for font_atlas in font_atlases {
            glyphs += font_atlas.glyph_to_atlas_index.len();
            if seen.insert(font_atlas.texture.id()) {
                pages.push(font_atlas.texture.id());
            }
        }
    }
    pages.sort();
    let mut stats = stats.0.lock().unwrap();
    stats.main_bytes = pages
        .iter()
        .filter_map(|id| images.get(*id))
        .filter_map(|image| image.data.as_ref())
        .map(Vec::len)
        .sum();
    stats.page_sizes = pages
        .iter()
        .filter_map(|id| images.get(*id))
        .map(Image::size)
        .collect();
    stats.pages = pages;
    stats.atlases = atlases;
    stats.glyphs = glyphs;
}

fn count_ui_draws(
    stats: Res<SharedUiStats>,
    phases: Res<ViewSortedRenderPhases<TransparentUi>>,
    gpu_images: Res<RenderAssets<GpuImage>>,
) {
    let mut stats = stats.0.lock().unwrap();
    stats.views.clear();
    for phase in phases.values() {
        if phase.items.is_empty() {
            continue;
        }
        // The walk the phase makes when it renders: a draw for every item that
        // begins a batch, and the batch's other items passed over.
        let mut draws = 0;
        let mut index = 0;
        while index < phase.items.len() {
            let batch = phase.items[index].batch_range();
            if batch.is_empty() {
                index += 1;
            } else {
                draws += 1;
                index += batch.len();
            }
        }
        stats.views.push((phase.items.len(), draws));
    }
    stats.views.sort_by(|a, b| b.cmp(a));
    stats.gpu_bytes = stats
        .pages
        .iter()
        .filter_map(|id| gpu_images.get(*id))
        .map(|image| {
            let size = image.texture_descriptor.size;
            (size.width * size.height) as usize
                * image.texture_descriptor.format.pixel_size().unwrap_or(0)
        })
        .sum();
}
