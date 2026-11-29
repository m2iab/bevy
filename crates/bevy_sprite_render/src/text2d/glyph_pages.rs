//! Copies the glyphs added to the font atlases' pages to the GPU, without
//! the rest of their pages.

use bevy_asset::{AssetId, Assets};
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::{URect, UVec2};
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{
        Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureId,
    },
    renderer::RenderQueue,
    texture::GpuImage,
    Extract,
};
use bevy_text::FontAtlasSet;

/// How much of each glyph page is on the GPU, and the texels on their way there.
#[derive(Resource, Default)]
pub struct GlyphPageCopies {
    states: HashMap<AssetId<Image>, GlyphPageState>,
    copies: Vec<GlyphPageCopy>,
}

/// How much of a page is on the GPU.
#[derive(Default)]
struct GlyphPageState {
    /// The texture the page's writes were last copied to.
    texture: Option<TextureId>,
    /// The number of the page's last write that is in that texture, if it is
    /// known that every write before it is too.
    seen: Option<u64>,
    live: bool,
}

/// Texels of a page to copy to its texture.
struct GlyphPageCopy {
    image: AssetId<Image>,
    /// The page's size when the texels were taken.
    page_size: UVec2,
    rect: URect,
    data: Vec<u8>,
    /// The page's write this copy is (a whole page: the last write it holds).
    write: u64,
    whole: bool,
}

/// The bytes of a texel of a glyph page (RGBA).
const TEXEL_BYTES: usize = 4;

/// Reads the texels written to each of the main world's glyph pages since
/// the render world last copied them.
pub fn extract_glyph_pages(
    mut page_copies: ResMut<GlyphPageCopies>,
    font_atlas_set: Extract<Option<Res<FontAtlasSet>>>,
    images: Extract<Res<Assets<Image>>>,
) {
    let GlyphPageCopies { states, copies } = &mut *page_copies;
    copies.clear();
    for state in states.values_mut() {
        state.live = false;
    }
    if let Some(font_atlas_set) = font_atlas_set.as_ref() {
        for page in font_atlas_set.pages() {
            let id = page.texture().id();
            let state = states.entry(id).or_default();
            state.live = true;
            if !font_atlas_set.renderer_copies_writes() {
                // Every write marks the image, and the image is copied whole.
                continue;
            }
            let Some(data) = images.get(id).and_then(|image| image.data.as_ref()) else {
                continue;
            };
            let recent = page.recent_writes();
            // The listed writes are numbered from here, exclusive.
            let listed_after = page.writes() - recent.len() as u64;
            match state.seen {
                Some(seen) if seen >= page.writes() => {}
                Some(seen) if seen >= listed_after => {
                    for (index, rect) in recent.iter().enumerate() {
                        let write = listed_after + 1 + index as u64;
                        if write <= seen {
                            continue;
                        }
                        let row = rect.width() as usize * TEXEL_BYTES;
                        let mut texels = Vec::with_capacity(row * rect.height() as usize);
                        for y in rect.min.y..rect.max.y {
                            let begin = (y as usize * page.size().x as usize + rect.min.x as usize)
                                * TEXEL_BYTES;
                            texels.extend_from_slice(&data[begin..begin + row]);
                        }
                        copies.push(GlyphPageCopy {
                            image: id,
                            page_size: page.size(),
                            rect: *rect,
                            data: texels,
                            write,
                            whole: false,
                        });
                    }
                }
                // Nothing of the page is known to be in its texture, or a
                // write was missed: all of it.
                _ => copies.push(GlyphPageCopy {
                    image: id,
                    page_size: page.size(),
                    rect: URect::from_corners(UVec2::ZERO, page.size()),
                    data: data.clone(),
                    write: page.writes(),
                    whole: true,
                }),
            }
        }
    }
    states.retain(|_, state| state.live);
}

/// Copies the texels [`extract_glyph_pages`] took to the pages' textures.
///
/// It runs after the images are prepared: a page that was made or grew this
/// frame has its new texture by now, and that texture is written whole.
pub fn copy_glyph_page_writes(
    mut page_copies: ResMut<GlyphPageCopies>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    render_queue: Res<RenderQueue>,
) {
    let GlyphPageCopies { states, copies } = &mut *page_copies;
    for (id, state) in states.iter_mut() {
        let texture = gpu_images.get(*id).map(|image| image.texture.id());
        if state.texture != texture {
            // Another texture, or none: what was copied is not in it.
            state.texture = texture;
            state.seen = None;
        }
    }
    for copy in copies.drain(..) {
        let (Some(state), Some(gpu_image)) =
            (states.get_mut(&copy.image), gpu_images.get(copy.image))
        else {
            continue;
        };
        let size = gpu_image.texture_descriptor.size;
        if UVec2::new(size.width, size.height) != copy.page_size {
            // The texture of the page's new size is not made yet.
            state.seen = None;
            continue;
        }
        // A rectangle is right only on top of every write before it.
        if !copy.whole && state.seen != Some(copy.write - 1) {
            continue;
        }
        render_queue.write_texture(
            TexelCopyTextureInfo {
                texture: &gpu_image.texture,
                mip_level: 0,
                origin: Origin3d {
                    x: copy.rect.min.x,
                    y: copy.rect.min.y,
                    z: 0,
                },
                aspect: TextureAspect::All,
            },
            &copy.data,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(copy.rect.width() * TEXEL_BYTES as u32),
                rows_per_image: None,
            },
            Extent3d {
                width: copy.rect.width(),
                height: copy.rect.height(),
                depth_or_array_layers: 1,
            },
        );
        state.seen = Some(copy.write);
    }
}
