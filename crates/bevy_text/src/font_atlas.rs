use bevy_asset::{AssetId, Assets, Handle, RenderAssetUsages};
use bevy_image::{prelude::*, ImageSampler, ToExtents};
use bevy_math::{URect, UVec2, Vec2};
use bevy_platform::collections::HashMap;
use guillotiere::{size2, AllocId, AtlasAllocator};
use swash::scale::Scaler;
use wgpu_types::{Extent3d, TextureDimension, TextureFormat};

use crate::{
    FontAtlasKey, FontAtlasSet, FontSmoothing, GlyphAtlasInfo, GlyphAtlasLocation, TextError,
};

/// The bytes a glyph page keeps for each texel: RGBA.
const TEXEL_BYTES: usize = 4;

/// Padding in pixels between glyph textures and the font atlas edges.
const GLYPH_ATLAS_PADDING: u32 = 2;

/// The side a glyph page starts with.
const GLYPH_PAGE_INITIAL_SIZE: u32 = 256;

/// The side a glyph page grows to before another page is opened. Every
/// backend Bevy runs on has textures this large (OpenGL ES 3.0 and WebGL 2
/// promise no more).
const GLYPH_PAGE_MAX_SIZE: u32 = 2048;

/// The unused glyphs are looked for at the end of a frame in which the glyphs
/// added to a page since the last look come to this share of its texels (one
/// in so many), so that a page fills with what is in use before it grows.
const FRESH_SHARE_BEFORE_SWEEP: u32 = 8;

/// How many of a page's writes are listed for a renderer at most.
const MAX_RECENT_WRITES: usize = 4096;

/// Key identifying a glyph
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct GlyphCacheKey {
    /// Id used to look up the glyph
    pub glyph_id: u16,
}

/// A texture that glyphs of every face and size are packed into.
///
/// The pages belong to the [`FontAtlasSet`]. A page holds the glyphs drawn with
/// one [`FontSmoothing`] (which sets the texture's sampler), coverage masks and
/// glyphs with colours of their own alike. It starts at 256 by 256 and doubles
/// a side whenever a glyph finds no room, up to 2048 by 2048, and then another
/// page is opened.
///
/// The texture is what a font atlas's has always been,
/// [`TextureFormat::Rgba8UnormSrgb`] with a coverage mask stored as white with
/// its coverage as alpha, so that whatever draws from it needs to know nothing
/// new. (Two channels would hold a mask, but a GPU does not filter a texture
/// that is not sRGB to the same last bit: the same glyphs in the same places
/// then differ by a level at some of their edges.)
pub struct GlyphPage {
    texture: Handle<Image>,
    font_smoothing: FontSmoothing,
    size: UVec2,
    allocator: AtlasAllocator,
    glyphs: usize,
    /// The texels given to glyphs since the unused glyphs were last looked for.
    pub(crate) fresh_area: u32,
    writes: u64,
    recent_writes: Vec<URect>,
}

impl GlyphPage {
    fn new(textures: &mut Assets<Image>, size: UVec2, font_smoothing: FontSmoothing) -> Self {
        let mut image = Image::new_fill(
            size.to_extents(),
            TextureDimension::D2,
            &[0; TEXEL_BYTES],
            TextureFormat::Rgba8UnormSrgb,
            // The main world's copy is what a larger texture is filled from
            // when the page grows.
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        if font_smoothing == FontSmoothing::None {
            image.sampler = ImageSampler::nearest();
        }
        Self {
            texture: textures.add(image),
            font_smoothing,
            size,
            // Leave out padding at the right and bottom, so that no glyph
            // lies on the edge of the texture.
            allocator: AtlasAllocator::new(allocator_size(size)),
            glyphs: 0,
            fresh_area: 0,
            writes: 0,
            recent_writes: Vec::new(),
        }
    }

    /// The page's texture.
    pub fn texture(&self) -> &Handle<Image> {
        &self.texture
    }

    /// The smoothing of the glyphs in the page.
    pub fn font_smoothing(&self) -> FontSmoothing {
        self.font_smoothing
    }

    /// The size of the page's texture.
    pub fn size(&self) -> UVec2 {
        self.size
    }

    /// How many glyphs the page holds.
    pub fn glyph_count(&self) -> usize {
        self.glyphs
    }

    /// How many bytes the page's texture takes, in the main world and again
    /// on the GPU.
    pub fn bytes(&self) -> usize {
        (self.size.x * self.size.y) as usize * TEXEL_BYTES
    }

    /// How many times the page's texels have been written to since the page
    /// was made, the last of them listed by [`Self::recent_writes`].
    pub fn writes(&self) -> u64 {
        self.writes
    }

    /// The rectangles of the page's latest writes, the oldest first: the
    /// last of them is write number [`Self::writes`]. They are forgotten
    /// at the start of the frame after the one they were made in. A renderer
    /// that copies only these to the GPU must copy the whole page when it
    /// finds that a write it has not seen is no longer listed.
    pub fn recent_writes(&self) -> &[URect] {
        &self.recent_writes
    }

    pub(crate) fn forget_recent_writes(&mut self) {
        self.recent_writes.clear();
    }

    /// Makes a renderer that follows [`Self::recent_writes`] copy the whole page.
    pub(crate) fn rewrite_whole(&mut self) {
        self.writes += 1;
        self.recent_writes.clear();
    }

    /// Finds room for a glyph of this size, without growing.
    fn allocate(&mut self, size: UVec2) -> Option<(AllocId, URect)> {
        // Enough space for the glyph and the padding to its top and left (the
        // bottom and right padding is the next glyph's, or the edge's).
        let allocation = self.allocator.allocate(size2(
            (size.x + GLYPH_ATLAS_PADDING) as i32,
            (size.y + GLYPH_ATLAS_PADDING) as i32,
        ))?;
        let rectangle = allocation.rectangle;
        self.fresh_area += rectangle.area() as u32;
        Some((
            allocation.id,
            URect {
                min: UVec2::new(
                    rectangle.min.x as u32 + GLYPH_ATLAS_PADDING,
                    rectangle.min.y as u32 + GLYPH_ATLAS_PADDING,
                ),
                max: UVec2::new(rectangle.max.x as u32, rectangle.max.y as u32),
            },
        ))
    }

    /// Doubles the page's smaller side. Returns false when the page is as
    /// large as a page gets.
    fn grow(&mut self, textures: &mut Assets<Image>) -> Result<bool, TextError> {
        let new_size = if self.size.x <= self.size.y {
            UVec2::new(self.size.x * 2, self.size.y)
        } else {
            UVec2::new(self.size.x, self.size.y * 2)
        };
        if new_size.max_element() > GLYPH_PAGE_MAX_SIZE {
            return Ok(false);
        }
        // A tracked write: the texture's size changes, so the renderer makes
        // a new texture from the whole of the new data.
        let mut image = textures
            .get_mut(&self.texture)
            .ok_or(TextError::MissingAtlasTexture)?;
        let old_row = self.size.x as usize * TEXEL_BYTES;
        let new_row = new_size.x as usize * TEXEL_BYTES;
        let mut data = vec![0; new_row * new_size.y as usize];
        if let Some(old) = image.data.as_ref() {
            for (old, new) in old
                .chunks_exact(old_row)
                .zip(data.chunks_exact_mut(new_row))
            {
                new[..old_row].copy_from_slice(old);
            }
        }
        image.data = Some(data);
        image.texture_descriptor.size = new_size.to_extents();
        self.allocator.grow(allocator_size(new_size));
        self.size = new_size;
        self.rewrite_whole();
        Ok(true)
    }

    /// Copies `data` (RGBA rows of `rect`'s width) into the page.
    fn write(
        &mut self,
        textures: &mut Assets<Image>,
        rect: URect,
        data: &[u8],
        tracked: bool,
    ) -> Result<(), TextError> {
        let image = if tracked {
            textures
                .get_mut(&self.texture)
                .map(bevy_asset::AssetMut::into_inner)
        } else {
            textures.get_mut_untracked(&self.texture)
        }
        .ok_or(TextError::MissingAtlasTexture)?;
        let page = image.data.as_mut().ok_or(TextError::MissingAtlasTexture)?;
        let row = rect.width() as usize * TEXEL_BYTES;
        if row > 0 {
            for (y, source) in (rect.min.y..rect.max.y).zip(data.chunks_exact(row)) {
                let begin = (y as usize * self.size.x as usize + rect.min.x as usize) * TEXEL_BYTES;
                page[begin..begin + row].copy_from_slice(source);
            }
        }
        self.writes += 1;
        if self.recent_writes.len() >= MAX_RECENT_WRITES {
            // Nothing is forgetting them (no `TextPlugin`): a renderer that
            // follows them finds a gap and copies the whole page.
            self.recent_writes.clear();
        }
        self.recent_writes.push(rect);
        Ok(())
    }

    /// Gives a glyph's room back and clears its texels, so that a glyph put
    /// beside them later has nothing but its own padding around it.
    fn free(&mut self, image: &mut Image, allocation: AllocId, rect: URect) {
        self.allocator.deallocate(allocation);
        self.glyphs -= 1;
        let Some(page) = image.data.as_mut() else {
            return;
        };
        let row = rect.width() as usize * TEXEL_BYTES;
        for y in rect.min.y..rect.max.y {
            let begin = (y as usize * self.size.x as usize + rect.min.x as usize) * TEXEL_BYTES;
            page[begin..begin + row].fill(0);
        }
    }
}

impl core::fmt::Debug for GlyphPage {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GlyphPage")
            .field("texture", &self.texture)
            .field("font_smoothing", &self.font_smoothing)
            .field("size", &self.size)
            .field("glyphs", &self.glyphs)
            .field("writes", &self.writes)
            .finish()
    }
}

fn allocator_size(size: UVec2) -> guillotiere::Size {
    size2(
        (size.x - GLYPH_ATLAS_PADDING) as i32,
        (size.y - GLYPH_ATLAS_PADDING) as i32,
    )
}

/// Rasterized glyphs are cached, stored in, and retrieved from, a `FontAtlas`.
///
/// A `FontAtlas` is the glyphs of one font face at one size (a [`FontAtlasKey`])
/// that lie in one [`GlyphPage`]: it says where in that page's texture each of
/// them is. The texture is shared with the other faces and sizes; the page, not
/// the atlas, owns it.
///
/// A [`FontAtlasSet`](crate::FontAtlasSet) contains a `FontAtlas` for each font size in the same font face.
///
/// For the same font face and font size, a glyph will be rasterized differently for different subpixel offsets.
/// In practice, ranges of subpixel offsets are grouped into subpixel bins to limit the number of rasterized glyphs,
/// providing a trade-off between visual quality and performance.
///
/// A [`GlyphCacheKey`] encodes all of the information of a subpixel-offset glyph and is used to
/// find that glyphs raster in a [`TextureAtlas`] through its corresponding [`GlyphAtlasLocation`].
pub struct FontAtlas {
    /// A mapping between subpixel-offset glyphs and their [`GlyphAtlasLocation`].
    pub glyph_to_atlas_index: HashMap<GlyphCacheKey, GlyphAtlasLocation>,
    /// The layout for the font atlas: the rectangles of this atlas's glyphs
    /// in the page's texture.
    pub texture_atlas: TextureAtlasLayout,
    /// The texture where this font atlas is located: its [`GlyphPage`]'s,
    /// which the atlases of other faces and sizes share.
    pub texture: Handle<Image>,
    /// For each rectangle of [`Self::texture_atlas`], the room it holds in the page.
    allocations: Vec<Option<AllocId>>,
}

impl FontAtlas {
    /// Create a new, empty [`FontAtlas`] in the texture of a [`GlyphPage`].
    pub fn new(page: &GlyphPage) -> FontAtlas {
        Self {
            texture_atlas: TextureAtlasLayout::new_empty(page.size),
            glyph_to_atlas_index: HashMap::default(),
            texture: page.texture.clone(),
            allocations: Vec::new(),
        }
    }

    /// Get the [`GlyphAtlasLocation`] for a subpixel-offset glyph.
    pub fn get_glyph_index(&self, cache_key: GlyphCacheKey) -> Option<GlyphAtlasLocation> {
        self.glyph_to_atlas_index.get(&cache_key).copied()
    }

    /// Checks if the given subpixel-offset glyph is contained in this [`FontAtlas`].
    pub fn has_glyph(&self, cache_key: GlyphCacheKey) -> bool {
        self.glyph_to_atlas_index.contains_key(&cache_key)
    }

    fn insert(
        &mut self,
        key: GlyphCacheKey,
        allocation: Option<AllocId>,
        rect: URect,
        offset: Vec2,
        is_alpha_mask: bool,
    ) {
        let glyph_index = self.texture_atlas.add_texture(rect);
        self.allocations.push(allocation);
        self.glyph_to_atlas_index.insert(
            key,
            GlyphAtlasLocation {
                glyph_index,
                offset,
                is_alpha_mask,
            },
        );
    }

    /// Drops the glyphs `keep` says no to (it is given a glyph's rectangle)
    /// and gives their room back to `page`. Returns how many were dropped.
    pub(crate) fn retain_glyphs(
        &mut self,
        page: &mut GlyphPage,
        image: &mut Image,
        mut keep: impl FnMut(URect) -> bool,
    ) -> usize {
        let rects = core::mem::take(&mut self.texture_atlas.textures);
        let allocations = core::mem::take(&mut self.allocations);
        let mut dropped = 0;
        let textures = &mut self.texture_atlas.textures;
        let kept = &mut self.allocations;
        self.glyph_to_atlas_index.retain(|_, location| {
            let rect = rects[location.glyph_index];
            let allocation = allocations[location.glyph_index];
            // A glyph with nothing to draw holds no room, and costs nothing to keep.
            let Some(allocation) = allocation.filter(|_| !keep(rect)) else {
                location.glyph_index = textures.len();
                textures.push(rect);
                kept.push(allocation);
                return true;
            };
            page.free(image, allocation, rect);
            dropped += 1;
            false
        });
        if dropped > 0 && self.allocations.iter().all(Option::is_none) {
            // Only glyphs with nothing to draw are left (spaces). Nothing is
            // lost with them: a layout that still names one draws nothing
            // from it, and one made later puts it back.
            self.glyph_to_atlas_index.clear();
            self.texture_atlas.textures.clear();
            self.allocations.clear();
        }
        dropped
    }
}

impl core::fmt::Debug for FontAtlas {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FontAtlas")
            .field("glyph_to_atlas_index", &self.glyph_to_atlas_index)
            .field("texture_atlas", &self.texture_atlas)
            .field("texture", &self.texture)
            .finish()
    }
}

/// Adds the given subpixel-offset glyph to the atlases of the font face and
/// size `key` names, in a [`GlyphPage`] of the [`FontAtlasSet`] shared with
/// every other face and size.
pub fn add_glyph_to_atlas(
    font_atlas_set: &mut FontAtlasSet,
    key: FontAtlasKey,
    textures: &mut Assets<Image>,
    scaler: &mut Scaler,
    font_smoothing: FontSmoothing,
    glyph_id: u16,
) -> Result<GlyphAtlasInfo, TextError> {
    let cache_key = GlyphCacheKey { glyph_id };
    // A glyph is in the pages once: its room is given back by its one entry.
    if let Some(info) = font_atlas_set
        .atlases
        .get_mut(&key)
        .and_then(|font_atlases| get_glyph_atlas_info(font_atlases, cache_key))
    {
        return Ok(info);
    }
    let glyph = rasterize_glyph(scaler, glyph_id, font_smoothing)?;
    let is_alpha_mask = glyph.is_alpha_mask;
    let size = UVec2::new(glyph.width, glyph.height);
    let tracked = !font_atlas_set.renderer_copies_writes;

    let (page_index, allocation, rect) = if size.x == 0 || size.y == 0 {
        // Nothing to draw (a space): the glyph needs a page to name, but no
        // room in it.
        let page_index = font_atlas_set.page_for(textures, font_smoothing, UVec2::ZERO);
        (page_index, None, URect::default())
    } else {
        let preferred = font_atlas_set
            .atlases
            .get(&key)
            .and_then(|font_atlases| font_atlases.last())
            .map(|font_atlas| font_atlas.texture.id());
        let (page_index, allocation, rect) = font_atlas_set
            .allocate(textures, font_smoothing, size, preferred)?
            .ok_or(TextError::FailedToAddGlyph(glyph_id))?;
        font_atlas_set.pages[page_index].write(textures, rect, &glyph.data, tracked)?;
        font_atlas_set.pages[page_index].glyphs += 1;
        (page_index, Some(allocation), rect)
    };

    let page = &font_atlas_set.pages[page_index];
    let font_atlases = font_atlas_set.atlases.entry(key).or_default();
    let font_atlas = match font_atlases
        .iter_mut()
        .position(|atlas| atlas.texture.id() == page.texture.id())
    {
        Some(index) => &mut font_atlases[index],
        None => {
            font_atlases.push(FontAtlas::new(page));
            font_atlases.last_mut().unwrap()
        }
    };
    font_atlas.insert(cache_key, allocation, rect, glyph.offset, is_alpha_mask);

    Ok(GlyphAtlasInfo {
        texture: page.texture.id(),
        rect: rect.as_rect(),
        offset: glyph.offset,
        is_alpha_mask,
    })
}

impl FontAtlasSet {
    /// For a glyph with nothing to draw, the first page of this smoothing;
    /// else, or if there is none, a new page of the smallest size that holds
    /// `glyph_size`.
    fn page_for(
        &mut self,
        textures: &mut Assets<Image>,
        font_smoothing: FontSmoothing,
        glyph_size: UVec2,
    ) -> usize {
        if glyph_size == UVec2::ZERO
            && let Some(index) = self
                .pages
                .iter()
                .position(|page| page.font_smoothing == font_smoothing)
        {
            return index;
        }
        // The smallest power-of-two size that fits the glyph and its padding.
        let side = glyph_size
            .max_element()
            .saturating_add(GLYPH_ATLAS_PADDING * 2)
            .next_power_of_two()
            .max(GLYPH_PAGE_INITIAL_SIZE);
        self.pages
            .push(GlyphPage::new(textures, UVec2::splat(side), font_smoothing));
        self.sweep_due = true;
        self.pages.len() - 1
    }

    /// Finds room for a glyph in a page of this smoothing: in the room the
    /// pages have, else by growing the last of them, else in a new page.
    ///
    /// `preferred` is the page of the newest atlas of the glyph's face and
    /// size. It is tried first, so that when there is more than one page a text's glyphs
    /// are together in one of them and not by turns in each (a text is drawn
    /// in runs of glyphs of one texture).
    fn allocate(
        &mut self,
        textures: &mut Assets<Image>,
        font_smoothing: FontSmoothing,
        size: UVec2,
        preferred: Option<AssetId<Image>>,
    ) -> Result<Option<(usize, AllocId, URect)>, TextError> {
        let preferred = preferred.and_then(|texture| {
            self.pages
                .iter()
                .position(|page| page.texture.id() == texture)
        });
        let mut last = None;
        for index in preferred.into_iter().chain(0..self.pages.len()) {
            let page = &mut self.pages[index];
            if page.font_smoothing != font_smoothing {
                continue;
            }
            if let Some((allocation, rect)) = page.allocate(size) {
                // Enough has been put in the page since the unused glyphs
                // were last looked for that looking again may pay.
                if page.fresh_area >= page.size.x * page.size.y / FRESH_SHARE_BEFORE_SWEEP {
                    self.sweep_due = true;
                }
                return Ok(Some((index, allocation, rect)));
            }
            last = last.max(Some(index));
        }
        // A glyph too large for a page of the largest size gets a page of its own.
        let fits_a_page = size.max_element() + GLYPH_ATLAS_PADDING * 2 <= GLYPH_PAGE_MAX_SIZE;
        if let Some(index) = last.filter(|_| fits_a_page) {
            let page = &mut self.pages[index];
            while page.grow(textures)? {
                // What was put in the page before it grew may be of no use
                // to any text now.
                self.sweep_due = true;
                let size_now = page.size;
                for font_atlas in self.atlases.values_mut().flatten() {
                    if font_atlas.texture.id() == page.texture.id() {
                        font_atlas.texture_atlas.size = size_now;
                    }
                }
                if let Some((allocation, rect)) = page.allocate(size) {
                    return Ok(Some((index, allocation, rect)));
                }
            }
        }
        let index = self.page_for(textures, font_smoothing, size);
        Ok(self.pages[index]
            .allocate(size)
            .map(|(allocation, rect)| (index, allocation, rect)))
    }
}

/// A glyph's picture.
struct GlyphRaster {
    width: u32,
    height: u32,
    /// RGBA. A coverage mask is white, with its coverage as alpha.
    data: Vec<u8>,
    offset: Vec2,
    is_alpha_mask: bool,
}

fn rasterize_glyph(
    scaler: &mut Scaler,
    glyph_id: u16,
    font_smoothing: FontSmoothing,
) -> Result<GlyphRaster, TextError> {
    let image = swash::scale::Render::new(&[
        swash::scale::Source::ColorOutline(0),
        swash::scale::Source::ColorBitmap(swash::scale::StrikeWith::BestFit),
        swash::scale::Source::Outline,
    ])
    .format(swash::zeno::Format::Alpha)
    .render(scaler, glyph_id)
    .ok_or(TextError::FailedToGetGlyphImage(glyph_id))?;

    let is_alpha_mask = image.content == swash::scale::image::Content::Mask;
    let data = match image.content {
        swash::scale::image::Content::Mask => match font_smoothing {
            FontSmoothing::AntiAliased => image
                .data
                .iter()
                .flat_map(|&a| [255, 255, 255, a])
                .collect(),
            FontSmoothing::None => image
                .data
                .iter()
                .flat_map(|&a| [255, 255, 255, if 127 < a { 255 } else { 0 }])
                .collect(),
        },
        swash::scale::image::Content::Color | swash::scale::image::Content::SubpixelMask => {
            image.data
        }
    };

    Ok(GlyphRaster {
        width: image.placement.width,
        height: image.placement.height,
        data,
        offset: Vec2::new(image.placement.left as f32, -image.placement.top as f32),
        is_alpha_mask,
    })
}

/// Get the texture of the glyph as a rendered image, and its offset
pub fn get_outlined_glyph_texture(
    scaler: &mut Scaler,
    glyph_id: u16,
    font_smoothing: FontSmoothing,
) -> Result<(Image, Vec2, bool), TextError> {
    let glyph = rasterize_glyph(scaler, glyph_id, font_smoothing)?;
    Ok((
        Image::new(
            Extent3d {
                width: glyph.width,
                height: glyph.height,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            glyph.data,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        ),
        glyph.offset,
        glyph.is_alpha_mask,
    ))
}

/// Generates the [`GlyphAtlasInfo`] for the given subpixel-offset glyph.
pub fn get_glyph_atlas_info(
    font_atlases: &mut [FontAtlas],
    cache_key: GlyphCacheKey,
) -> Option<GlyphAtlasInfo> {
    font_atlases.iter().find_map(|atlas| {
        atlas
            .get_glyph_index(cache_key)
            .map(|location| GlyphAtlasInfo {
                offset: location.offset,
                rect: atlas.texture_atlas.textures[location.glyph_index].as_rect(),
                texture: atlas.texture.id(),
                is_alpha_mask: location.is_alpha_mask,
            })
    })
}
