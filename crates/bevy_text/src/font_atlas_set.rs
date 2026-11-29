use crate::{FontAtlas, FontHinting, FontSmoothing, GlyphCacheKey, GlyphPage, TextLayoutInfo};
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    resource::Resource,
    system::{Query, ResMut},
};
use bevy_image::Image;
use bevy_platform::collections::{HashMap, HashSet};
use core::ops::{Deref, DerefMut};

/// Identifies the font atlases for a particular font in [`FontAtlasSet`]
///
/// Allows an `f32` font size to be used as a key in a `HashMap`, by its binary representation.
#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct FontAtlasKey {
    /// Font data id
    pub id: u32,
    /// Font data index
    pub index: u32,
    /// Font size via `f32::to_bits`
    pub font_size_bits: u32,
    /// Hash of normalized variation coords for this run.
    pub variations_hash: u64,
    /// Hinting
    pub hinting: FontHinting,
    /// Antialiasing method
    pub font_smoothing: FontSmoothing,
}

/// Set of rasterized fonts stored in [`FontAtlas`]es.
///
/// It dereferences to the map from a face at a size (a [`FontAtlasKey`]) to
/// that face's atlases. The glyphs of all of them are packed into a few shared
/// textures, the set's [`GlyphPage`]s (see [`Self::pages`]): a text of any
/// face and size draws from the same texture as any other, and the textures are
/// as large as the glyphs in them need.
///
/// # Glyphs no text uses any more
///
/// At the end of a frame in which a page had to grow, a page was added, or the
/// glyphs added to a page since the last time came to an eighth of it, the
/// glyphs that no [`TextLayoutInfo`] in the world refers to are dropped, and
/// their room is used for the glyphs that come after: the pages do not grow
/// with every font size (or scale factor) a text ever had. A page left empty
/// is given up; a page never shrinks.
/// An application that keeps [`PositionedGlyph`](crate::PositionedGlyph)s
/// anywhere but in `TextLayoutInfo` components turns this off with
/// [`Self::evict_unused_glyphs`].
#[derive(Debug, Resource)]
pub struct FontAtlasSet {
    pub(crate) atlases: HashMap<FontAtlasKey, Vec<FontAtlas>>,
    pub(crate) pages: Vec<GlyphPage>,
    /// Whether glyphs that no [`TextLayoutInfo`] refers to are dropped when
    /// the pages run out of room. On by default.
    pub evict_unused_glyphs: bool,
    /// Whether a renderer copies [`GlyphPage::recent_writes`] to the GPU.
    pub(crate) renderer_copies_writes: bool,
    /// A page grew or was added since the unused glyphs were last looked for.
    pub(crate) sweep_due: bool,
}

impl Default for FontAtlasSet {
    fn default() -> Self {
        Self {
            atlases: HashMap::default(),
            pages: Vec::new(),
            evict_unused_glyphs: true,
            renderer_copies_writes: false,
            sweep_due: false,
        }
    }
}

impl Deref for FontAtlasSet {
    type Target = HashMap<FontAtlasKey, Vec<FontAtlas>>;

    fn deref(&self) -> &Self::Target {
        &self.atlases
    }
}

impl DerefMut for FontAtlasSet {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.atlases
    }
}

impl FontAtlasSet {
    /// Checks whether the given subpixel-offset glyph is contained in any of the [`FontAtlas`]es for the font identified by the given [`FontAtlasKey`].
    pub fn has_glyph(&self, cache_key: GlyphCacheKey, font_key: &FontAtlasKey) -> bool {
        self.get(font_key)
            .is_some_and(|font_atlas| font_atlas.iter().any(|atlas| atlas.has_glyph(cache_key)))
    }

    /// The textures the glyphs of every face and size are packed into.
    pub fn pages(&self) -> &[GlyphPage] {
        &self.pages
    }

    /// Returns the total size in bytes of the image data for all fonts: the
    /// bytes of the pages' textures in the main world. They take as many again on the GPU.
    pub fn total_bytes(&self, images: &Assets<Image>) -> u64 {
        self.pages
            .iter()
            .map(|page| {
                images
                    .get(page.texture())
                    .and_then(|image| image.data.as_ref())
                    .map_or(0, |data| data.len() as u64)
            })
            .sum()
    }

    /// Clear all font atlases
    pub fn clear(&mut self) {
        self.atlases.clear();
        self.pages.clear();
    }

    /// Says whether a renderer copies each page's [`GlyphPage::recent_writes`]
    /// to the GPU itself.
    ///
    /// With no such renderer (the default) a glyph added to a page marks the
    /// page's [`Image`] as modified, and the whole image is copied to its
    /// texture again. With one, only a page that grows is marked: Bevy's sprite
    /// renderer, which the UI's uses, turns this on and copies the new glyphs'
    /// rectangles and nothing else.
    pub fn set_renderer_copies_writes(&mut self, copies: bool) {
        self.renderer_copies_writes = copies;
    }

    /// Whether [`Self::set_renderer_copies_writes`] is on.
    pub fn renderer_copies_writes(&self) -> bool {
        self.renderer_copies_writes
    }

    /// Drops every glyph no layout in `layouts` refers to, gives its room
    /// back to its page, and drops the pages and atlases left empty. Returns
    /// how many glyphs were dropped.
    ///
    /// `layouts` must be every layout whose glyphs may still be drawn: a
    /// glyph dropped here is overwritten by the glyphs added after it.
    pub fn retain_glyphs_in<'a>(
        &mut self,
        textures: &mut Assets<Image>,
        layouts: impl IntoIterator<Item = &'a TextLayoutInfo>,
    ) -> usize {
        self.sweep_due = false;
        for page in &mut self.pages {
            page.fresh_area = 0;
        }
        // A glyph is known by its page and where it is in it.
        let mut used: HashSet<(AssetId<Image>, [u32; 2])> = HashSet::default();
        for layout in layouts {
            for glyph in &layout.glyphs {
                used.insert((
                    glyph.atlas_info.texture,
                    glyph.atlas_info.rect.min.as_uvec2().to_array(),
                ));
            }
        }
        let tracked = !self.renderer_copies_writes;
        let mut dropped = 0;
        for page in &mut self.pages {
            let id = page.texture().id();
            // Looked at without a mark: only a page that loses glyphs changes.
            let Some(image) = textures.get_mut_untracked(id) else {
                continue;
            };
            let mut dropped_here = 0;
            for font_atlas in self.atlases.values_mut().flatten() {
                if font_atlas.texture.id() == id {
                    dropped_here += font_atlas.retain_glyphs(page, image, |rect| {
                        used.contains(&(id, rect.min.to_array()))
                    });
                }
            }
            if dropped_here > 0 {
                dropped += dropped_here;
                page.rewrite_whole();
                if tracked && page.glyph_count() > 0 {
                    // The cleared texels reach the GPU with the whole image.
                    let _ = textures.get_mut(id).map(bevy_asset::AssetMut::into_inner);
                }
            }
        }
        if dropped > 0 {
            for font_atlases in self.atlases.values_mut() {
                font_atlases.retain(|font_atlas| !font_atlas.glyph_to_atlas_index.is_empty());
            }
            self.atlases
                .retain(|_, font_atlases| !font_atlases.is_empty());
            // An empty page is given up whole, unless an atlas still names it
            // for its glyphs with nothing to draw.
            let atlases = &self.atlases;
            self.pages.retain(|page| {
                page.glyph_count() > 0
                    || atlases
                        .values()
                        .flatten()
                        .any(|font_atlas| font_atlas.texture.id() == page.texture().id())
            });
        }
        dropped
    }
}

/// Forgets the writes to the glyph pages that the frame before listed for a
/// renderer (see [`GlyphPage::recent_writes`]).
pub(crate) fn forget_glyph_page_writes(mut font_atlas_set: ResMut<FontAtlasSet>) {
    if font_atlas_set
        .pages
        .iter()
        .any(|page| !page.recent_writes().is_empty())
    {
        for page in &mut font_atlas_set.pages {
            page.forget_recent_writes();
        }
    }
}

/// Drops the glyphs no text uses any more, in a frame in which a glyph page
/// grew or was added (see [`FontAtlasSet`]).
pub(crate) fn evict_unused_glyphs(
    mut font_atlas_set: ResMut<FontAtlasSet>,
    mut textures: ResMut<Assets<Image>>,
    layouts: Query<&TextLayoutInfo>,
) {
    if !font_atlas_set.sweep_due {
        return;
    }
    if !font_atlas_set.evict_unused_glyphs {
        font_atlas_set.sweep_due = false;
        return;
    }
    font_atlas_set.retain_glyphs_in(&mut textures, layouts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{add_glyph_to_atlas, get_outlined_glyph_texture, GlyphAtlasInfo, PositionedGlyph};
    use bevy_math::{URect, UVec2, Vec2};
    use swash::{scale::ScaleContext, FontRef};

    const FONT: &[u8] = include_bytes!("FiraMono-subset.ttf");

    fn key(size: f32) -> FontAtlasKey {
        FontAtlasKey {
            id: 0,
            index: 0,
            font_size_bits: size.to_bits(),
            variations_hash: 0,
            hinting: FontHinting::Disabled,
            font_smoothing: FontSmoothing::AntiAliased,
        }
    }

    /// Adds a character at a size, as the text pipeline does.
    fn add(
        set: &mut FontAtlasSet,
        textures: &mut Assets<Image>,
        size: f32,
        character: char,
    ) -> GlyphAtlasInfo {
        let font = FontRef::from_index(FONT, 0).unwrap();
        let mut context = ScaleContext::new();
        let mut scaler = context.builder(font).size(size).build();
        add_glyph_to_atlas(
            set,
            key(size),
            textures,
            &mut scaler,
            FontSmoothing::AntiAliased,
            font.charmap().map(character),
        )
        .unwrap()
    }

    /// The glyph's picture, as it is drawn on its own.
    fn picture(size: f32, character: char) -> Image {
        let font = FontRef::from_index(FONT, 0).unwrap();
        let mut context = ScaleContext::new();
        let mut scaler = context.builder(font).size(size).build();
        get_outlined_glyph_texture(
            &mut scaler,
            font.charmap().map(character),
            FontSmoothing::AntiAliased,
        )
        .unwrap()
        .0
    }

    /// The texels of `rect` in a page.
    fn texels(textures: &Assets<Image>, info: &GlyphAtlasInfo) -> Vec<u8> {
        let image = textures.get(info.texture).unwrap();
        let data = image.data.as_ref().unwrap();
        let rect = info.rect.as_urect();
        let mut texels = Vec::new();
        for y in rect.min.y..rect.max.y {
            let begin = ((y * image.width() + rect.min.x) * 4) as usize;
            texels.extend_from_slice(&data[begin..begin + rect.width() as usize * 4]);
        }
        texels
    }

    fn layout_of(glyphs: &[GlyphAtlasInfo]) -> TextLayoutInfo {
        TextLayoutInfo {
            glyphs: glyphs
                .iter()
                .map(|atlas_info| PositionedGlyph {
                    position: Vec2::ZERO,
                    atlas_info: atlas_info.clone(),
                    section_index: 0,
                    line_index: 0,
                })
                .collect(),
            ..Default::default()
        }
    }

    /// Whether two rectangles, each with the atlas's padding around it, share a texel.
    fn too_close(a: URect, b: URect) -> bool {
        let a = URect::from_corners(a.min.saturating_sub(UVec2::splat(2)), a.max);
        let b = URect::from_corners(b.min.saturating_sub(UVec2::splat(2)), b.max);
        !a.intersect(b).is_empty()
    }

    #[test]
    fn glyphs_of_every_size_share_one_texture() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        let mut glyphs = Vec::new();
        for size in [12.0, 20.0, 33.0] {
            for character in "Orbit 7".chars() {
                glyphs.push((
                    size,
                    character,
                    add(&mut set, &mut textures, size, character),
                ));
            }
        }
        // Three faces-at-a-size, one page, and one texture in the assets.
        assert_eq!(set.len(), 3);
        assert_eq!(set.pages().len(), 1);
        assert_eq!(textures.len(), 1);
        let page = set.pages()[0].texture().id();
        for font_atlases in set.values() {
            assert_eq!(font_atlases.len(), 1);
            assert_eq!(font_atlases[0].texture.id(), page);
            assert_eq!(font_atlases[0].glyph_to_atlas_index.len(), 7);
        }
        for (index, (size, character, info)) in glyphs.iter().enumerate() {
            assert_eq!(info.texture, page);
            // Each glyph's texels are its own picture.
            let alone = picture(*size, *character);
            assert_eq!(info.rect.size(), alone.size().as_vec2());
            assert_eq!(&texels(&textures, info), alone.data.as_ref().unwrap());
            // And no two glyphs with something to draw are within the padding of each other.
            for (_, _, other) in &glyphs[index + 1..] {
                if info.rect.is_empty() || other.rect.is_empty() {
                    continue;
                }
                assert!(!too_close(info.rect.as_urect(), other.rect.as_urect()));
            }
        }
        // The space has nothing to draw and takes no room.
        let space = &glyphs[5].2;
        assert!(space.rect.is_empty());
        assert_eq!(set.pages()[0].glyph_count(), 3 * 6);
        // The bytes are the page's, counted once however many sizes share it.
        assert_eq!(set.total_bytes(&textures), 256 * 256 * 4);
        assert_eq!(set.pages()[0].bytes(), 256 * 256 * 4);
    }

    #[test]
    fn a_full_page_grows_and_keeps_what_it_holds() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        let first = add(&mut set, &mut textures, 40.0, 'A');
        let before = texels(&textures, &first);
        let mut glyphs = vec![(40.0, 'A', first)];
        // Enough large glyphs that 256 by 256 cannot hold them.
        for (index, character) in ('B'..='Z').chain('a'..='z').enumerate() {
            let size = 40.0 + index as f32;
            glyphs.push((
                size,
                character,
                add(&mut set, &mut textures, size, character),
            ));
        }
        assert_eq!(set.pages().len(), 1, "it grew, and no page was added");
        let page = &set.pages()[0];
        assert!(page.size().x > 256 && page.size().x.is_power_of_two());
        assert!(page.size().y.is_power_of_two());
        let image = textures.get(page.texture()).unwrap();
        assert_eq!(image.size(), page.size());
        assert_eq!(
            image.data.as_ref().unwrap().len(),
            (page.size().x * page.size().y * 4) as usize
        );
        // What was there is where it was.
        assert_eq!(texels(&textures, &glyphs[0].2), before);
        for (size, character, info) in &glyphs {
            assert_eq!(info.texture, page.texture().id());
            assert_eq!(
                &texels(&textures, info),
                picture(*size, *character).data.as_ref().unwrap()
            );
        }
        // Every atlas in the page knows its new size.
        for font_atlas in set.values().flatten() {
            assert_eq!(font_atlas.texture_atlas.size, page.size());
        }
    }

    // Regression test for https://github.com/bevyengine/bevy/issues/25224.
    // Atlas sizing must account for the padding used when constructing the atlas.
    #[test]
    fn a_glyph_that_fits_no_page_gets_a_page_that_fits_it() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        let small = add(&mut set, &mut textures, 20.0, 'M');
        let alone = picture(1479.0, 'M');
        assert_eq!(
            alone.width().max(alone.height()),
            1021,
            "test font no longer reproduces the atlas boundary"
        );
        let large = add(&mut set, &mut textures, 1479.0, 'M');
        assert_eq!(&texels(&textures, &large), alone.data.as_ref().unwrap());
        // 2048 is the largest a page grows to, and this glyph fits it.
        assert_eq!(large.texture, small.texture);
        assert_eq!(set.pages().len(), 1);
        assert!(set.pages()[0].size().max_element() <= 2048);

        // A glyph taller than the largest page has a page of its own, as large as it needs.
        let huge = add(&mut set, &mut textures, 3200.0, 'M');
        assert_ne!(huge.texture, small.texture);
        assert_eq!(set.pages().len(), 2);
        assert_eq!(set.pages()[1].size(), UVec2::splat(4096));
        assert_eq!(
            &texels(&textures, &huge),
            picture(3200.0, 'M').data.as_ref().unwrap()
        );
    }

    #[test]
    fn glyphs_no_layout_names_are_dropped_and_their_room_used_again() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        let old: Vec<_> = "Shields 87%"
            .chars()
            .map(|character| add(&mut set, &mut textures, 30.0, character))
            .collect();
        let kept: Vec<_> = "Hull"
            .chars()
            .map(|character| add(&mut set, &mut textures, 18.0, character))
            .collect();
        let page = set.pages()[0].texture().id();
        let size = set.pages()[0].size();
        let glyphs = set.pages()[0].glyph_count();
        let writes = set.pages()[0].writes();

        // Nothing is dropped while a layout names it.
        let all: Vec<_> = old.iter().chain(&kept).cloned().collect();
        assert_eq!(set.retain_glyphs_in(&mut textures, [&layout_of(&all)]), 0);
        assert_eq!(set.pages()[0].glyph_count(), glyphs);
        assert_eq!(set.pages()[0].writes(), writes);

        // The text of the old size is gone: its glyphs go, the other size's stay.
        let dropped = set.retain_glyphs_in(&mut textures, [&layout_of(&kept)]);
        assert_eq!(dropped, 10, "ten glyphs with something to draw");
        assert!(!set.contains_key(&key(30.0)));
        assert_eq!(set[&key(18.0)][0].glyph_to_atlas_index.len(), 3);
        assert_eq!(set.pages()[0].glyph_count(), 3);
        for (character, info) in "Hull".chars().zip(&kept) {
            assert_eq!(
                &texels(&textures, info),
                picture(18.0, character).data.as_ref().unwrap()
            );
        }
        // Their texels are cleared, so a later neighbour has only padding beside it.
        for info in &old {
            assert!(texels(&textures, info).iter().all(|&byte| byte == 0));
        }
        // A renderer that follows the writes is told to copy the whole page.
        assert!(set.pages()[0].writes() > writes);
        assert!(set.pages()[0].recent_writes().is_empty());

        // The room is used again: the same text at the old size fits where it was,
        // and the page is no larger.
        let again: Vec<_> = "Shields 87%"
            .chars()
            .map(|character| add(&mut set, &mut textures, 30.0, character))
            .collect();
        assert_eq!(set.pages().len(), 1);
        assert_eq!(set.pages()[0].texture().id(), page);
        assert_eq!(set.pages()[0].size(), size);
        for (character, info) in "Shields 87%".chars().zip(&again) {
            assert_eq!(
                &texels(&textures, info),
                picture(30.0, character).data.as_ref().unwrap()
            );
            for other in &kept {
                assert!(
                    info.rect.is_empty() || !too_close(info.rect.as_urect(), other.rect.as_urect())
                );
            }
        }
    }

    #[test]
    fn a_page_left_empty_is_given_up() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        for character in "Orbit 7".chars() {
            add(&mut set, &mut textures, 24.0, character);
        }
        assert_eq!(set.pages().len(), 1);
        let none: [&TextLayoutInfo; 0] = [];
        assert_eq!(set.retain_glyphs_in(&mut textures, none), 6);
        assert!(set.pages().is_empty());
        assert!(set.is_empty(), "the atlas with only a space left goes too");

        // And text is drawn again from a new one.
        let info = add(&mut set, &mut textures, 24.0, 'O');
        assert_eq!(set.pages().len(), 1);
        assert_eq!(
            &texels(&textures, &info),
            picture(24.0, 'O').data.as_ref().unwrap()
        );
    }

    #[test]
    fn the_unused_glyphs_are_looked_for_when_a_page_fills_or_grows() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        // A new page.
        add(&mut set, &mut textures, 12.0, 'a');
        assert!(set.sweep_due);
        let none: [&TextLayoutInfo; 0] = [];
        set.retain_glyphs_in(&mut textures, none);
        assert!(!set.sweep_due);

        // A few small glyphs in a page with room: nothing to look for.
        for character in "Orbit".chars() {
            add(&mut set, &mut textures, 12.0, character);
        }
        set.sweep_due = false;
        add(&mut set, &mut textures, 12.0, '7');
        assert!(!set.sweep_due);

        // An eighth of the page in new glyphs: a look is due before it grows.
        let size = set.pages()[0].size();
        for (index, character) in ('A'..='Z').enumerate() {
            add(&mut set, &mut textures, 30.0 + index as f32, character);
            if set.sweep_due {
                break;
            }
        }
        assert!(set.sweep_due);
        assert_eq!(
            set.pages()[0].size(),
            size,
            "it was due before the page grew"
        );
    }

    #[test]
    fn a_new_glyph_is_one_listed_write() {
        let mut set = FontAtlasSet::default();
        let mut textures = Assets::<Image>::default();
        let o = add(&mut set, &mut textures, 24.0, 'O');
        add(&mut set, &mut textures, 24.0, ' ');
        let r = add(&mut set, &mut textures, 24.0, 'r');
        let page = &set.pages()[0];
        // The space wrote nothing.
        assert_eq!(page.writes(), 2);
        assert_eq!(
            page.recent_writes(),
            &[o.rect.as_urect(), r.rect.as_urect()][..]
        );
        // The frame after, they are forgotten, and the count goes on.
        set.pages[0].forget_recent_writes();
        let b = add(&mut set, &mut textures, 24.0, 'b');
        assert_eq!(set.pages()[0].writes(), 3);
        assert_eq!(set.pages()[0].recent_writes(), &[b.rect.as_urect()][..]);
    }
}
