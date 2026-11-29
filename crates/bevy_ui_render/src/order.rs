//! The order the UI's items are drawn in.
//!
//! The picture is the stack's: an item is drawn over everything beneath it.
//! But two items that touch no pixel in common can be drawn in either order,
//! and a draw call is saved wherever two items drawn with the same pipeline
//! and texture come one after the other. So the phase is not left in stack
//! order: each item is given the lowest layer above every item beneath it that
//! it overlaps, and within a layer the items are put together by what they are
//! drawn with. Every pair that does overlap keeps its stack order, so not a
//! pixel changes. (The idea of ordering by overlap is GPUI's.)
//!
//! What an item covers and what it is drawn with is its [`UiItemExtent`], a
//! component on its render entity, written when the item is extracted. An
//! item without one (another crate's, drawn by its own function) is not
//! moved, and nothing is moved across it.
//!
//! The order is worked out again only when it must be. A frame whose items
//! are last frame's is given last frame's order; a frame in which some items
//! were replaced by others of the same kind in the same places in the stack
//! (a text that changed) keeps it too if those items still agree with it,
//! which is a test of each against the rest.

use core::mem;

use bevy_asset::UntypedAssetId;
use bevy_ecs::{entity::EntityIndexMap, prelude::*};
use bevy_math::{Affine2, FloatOrd, IVec2, Rect, Vec2};
use bevy_platform::collections::HashMap;
use bevy_render::{
    render_phase::{DrawFunctionId, ViewSortedRenderPhases},
    render_resource::CachedRenderPipelineId,
    sync_world::MainEntity,
    view::RetainedViewEntity,
};
use bevy_ui::CalculatedClip;

use crate::TransparentUi;

/// What an item of the UI's phase covers, and what it can share a draw with.
///
/// A component on the item's render entity. The UI's own items get theirs as
/// they are extracted. An item of another crate that has none is drawn where
/// the stack puts it, and nothing is drawn across it; one that has can be
/// moved among the items it does not overlap, like the UI's own.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiItemExtent {
    /// The first pixel, column and row, that the item can touch.
    pub min: IVec2,
    /// The last pixel that the item can touch. An item whose `max` is less
    /// than its `min` on either axis touches none.
    pub max: IVec2,
    /// What the item is drawn with, besides its draw function and pipeline.
    pub group: UiBatchGroup,
}

/// What an item is drawn with, besides its draw function and pipeline: two
/// items of the same function and pipeline, one after the other, are one draw
/// if their groups agree.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UiBatchGroup {
    /// It agrees with every group (a node without a texture joins the batch
    /// it is next to, whatever that batch's texture is).
    Any,
    /// It agrees with the same asset: a texture, a material.
    Asset(UntypedAssetId),
}

/// How far from a pixel's centre an edge can be and still be taken to cover
/// it: a GPU places a vertex on a grid of at least sixteenths of a pixel.
const SUBPIXEL: f32 = 0.125;

impl UiItemExtent {
    /// An item that touches no pixel.
    pub fn nothing(group: UiBatchGroup) -> Self {
        Self {
            min: IVec2::ZERO,
            max: IVec2::NEG_ONE,
            group,
        }
    }

    /// The extent of a rectangle of `size` centred on the origin of
    /// `transform`, cut by `clip`.
    pub fn of_quad(
        transform: Affine2,
        size: Vec2,
        clip: Option<&CalculatedClip>,
        group: UiBatchGroup,
    ) -> Self {
        Self::of_rect(
            transform,
            Rect::from_center_size(Vec2::ZERO, size),
            clip,
            group,
        )
    }

    /// The extent of `rect`, given in the space `transform` maps to the
    /// target's pixels, cut by `clip`.
    pub fn of_rect(
        transform: Affine2,
        rect: Rect,
        clip: Option<&CalculatedClip>,
        group: UiBatchGroup,
    ) -> Self {
        let (mut min, mut max) = bounds(transform, rect);
        if let Some(clip) = clip {
            let Some(regions) = clip.rects() else {
                return Self::nothing(group);
            };
            for region in regions {
                // What is left of the item lies inside the region, so inside
                // the box around the region. (A region with an edge at
                // infinity cuts nothing on that side: it is left out whole.)
                if region.rect.min.is_finite() && region.rect.max.is_finite() {
                    let (region_min, region_max) =
                        bounds(region.world_to_clip_local.inverse(), region.rect);
                    if region_min.is_finite() && region_max.is_finite() {
                        min = min.max(region_min);
                        max = max.min(region_max);
                    }
                }
            }
        }
        if !(min.is_finite() && max.is_finite()) {
            // Nothing is known of where it is drawn: everywhere.
            return Self {
                min: IVec2::MIN,
                max: IVec2::MAX,
                group,
            };
        }
        // Pixel k has its centre at k + 0.5, and is drawn if the centre is
        // inside.
        Self {
            min: (min - 0.5 - SUBPIXEL).ceil().as_ivec2(),
            max: (max - 0.5 + SUBPIXEL).floor().as_ivec2(),
            group,
        }
    }

    /// Whether the item touches no pixel.
    pub fn is_empty(&self) -> bool {
        self.max.x < self.min.x || self.max.y < self.min.y
    }

    fn rect(&self) -> [i32; 4] {
        [self.min.x, self.min.y, self.max.x, self.max.y]
    }
}

/// Something extracted for the UI's phase that knows what it covers.
pub(crate) trait ExtractedItem {
    fn extent(&self) -> UiItemExtent;
}

/// Spawns the render entity of an extracted item with the item's
/// [`UiItemExtent`] on it, and files the item under it.
pub(crate) trait InsertItem<T> {
    fn insert_item(&mut self, commands: &mut Commands, item: T);
}

impl<T: ExtractedItem> InsertItem<T> for EntityIndexMap<T> {
    fn insert_item(&mut self, commands: &mut Commands, item: T) {
        self.insert(commands.spawn(item.extent()).id(), item);
    }
}

/// The box around `rect` as `transform` places it.
fn bounds(transform: Affine2, rect: Rect) -> (Vec2, Vec2) {
    let corners = [
        rect.min,
        Vec2::new(rect.max.x, rect.min.y),
        rect.max,
        Vec2::new(rect.min.x, rect.max.y),
    ]
    .map(|corner| transform.transform_point2(corner));
    (
        corners[0].min(corners[1]).min(corners[2]).min(corners[3]),
        corners[0].max(corners[1]).max(corners[2]).max(corners[3]),
    )
}

/// An item as the ordering sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OrderItem {
    /// The pixels it can touch: min x, min y, max x, max y. `None`: unknown,
    /// so it stays where it is and nothing crosses it.
    rect: Option<[i32; 4]>,
    /// Its draw function and pipeline, as a number.
    family: u32,
    /// Its group, as a number: 0 is [`UiBatchGroup::Any`].
    group: u32,
}

#[inline]
fn is_empty(rect: [i32; 4]) -> bool {
    rect[2] < rect[0] || rect[3] < rect[1]
}

#[inline]
fn overlaps(a: [i32; 4], b: [i32; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// The side of a cell of the grid the items are found in, in pixels, at least.
const CELL: i64 = 32;
/// How many tests of an item against another the ordering makes for each
/// item, on average, before it gives the run up and leaves it in stack
/// order: a UI in which every item lies over hundreds of others is not one
/// whose draws can be brought together, and is not worth the tests.
const TESTS_PER_ITEM: usize = 256;
/// How many cells a side the grid has at most.
const MAX_CELLS: i64 = 64;
/// An item over more cells than this is kept in a list of its own and tested
/// against every item.
const LARGE: i64 = 24;
/// The numbers a sort key has room for.
const MAX_ITEMS: usize = 1 << 20;
const MAX_FAMILIES: u32 = 1 << 10;
const MAX_GROUPS: u32 = 1 << 14;

/// Buffers the ordering keeps between frames.
#[derive(Default)]
struct OrderScratch {
    layers: Vec<u32>,
    stamps: Vec<u32>,
    cells: Vec<Vec<u32>>,
    large: Vec<u32>,
    keys: Vec<u64>,
}

/// Writes to `order` the indices of `items` (which are in stack order) in
/// the order to draw them in.
///
/// Every two items that overlap are in `order` as they are in `items`,
/// and so is every item with respect to every item of unknown extent.
fn layered_order(items: &[OrderItem], scratch: &mut OrderScratch, order: &mut Vec<u32>) {
    order.clear();
    order.reserve(items.len());
    // What the last item drawn was drawn with: its family, and the last
    // group that was not "any" in the run of that family it ends.
    let mut last: Option<(u32, u32)> = None;
    let mut start = 0;
    while start < items.len() {
        if items[start].rect.is_none() {
            order.push(start as u32);
            last = None;
            start += 1;
            continue;
        }
        let end = items[start..]
            .iter()
            .position(|item| item.rect.is_none())
            .map_or(items.len(), |length| start + length);
        if !order_run(items, start, end, scratch, order, &mut last) {
            // Too much for the ordering: the stack's order is always right.
            order.extend(start as u32..end as u32);
            last = None;
        }
        start = end;
    }
    // The stack's order is always right, and now and then it is no worse.
    if draws(items, order.iter().copied()) >= draws(items, 0..items.len() as u32) {
        order.clear();
        order.extend(0..items.len() as u32);
    }
}

/// How many draws the items make in this order: an item goes on the draw
/// before it if it is of the same family and its group agrees with the draw's
/// (any group agrees, and a draw of items of any group takes the group of the
/// first item that has one).
fn draws(items: &[OrderItem], order: impl Iterator<Item = u32>) -> usize {
    let mut draws = 0;
    let mut batch: Option<(u32, u32)> = None;
    for index in order {
        let item = items[index as usize];
        match batch {
            Some((family, group))
                if item.rect.is_some()
                    && family == item.family
                    && (group == 0 || item.group == 0 || group == item.group) =>
            {
                batch = Some((family, if group == 0 { item.group } else { group }));
            }
            _ => {
                draws += 1;
                batch = item.rect.map(|_| (item.family, item.group));
            }
        }
    }
    draws
}

/// Orders `items[start..end]`, none of which is of unknown extent. Returns
/// false, with nothing written, if the run is more than it is made for.
fn order_run(
    items: &[OrderItem],
    start: usize,
    end: usize,
    scratch: &mut OrderScratch,
    order: &mut Vec<u32>,
    last: &mut Option<(u32, u32)>,
) -> bool {
    let count = end - start;
    if count < 3 {
        // Two items are in the only order that is known to be right, or in
        // an order that saves nothing.
        order.extend(start as u32..end as u32);
        if let Some(item) = items[start..end].last() {
            *last = Some((item.family, item.group));
        }
        return true;
    }
    if count >= MAX_ITEMS {
        return false;
    }
    let rect = |index: usize| items[start + index].rect.unwrap_or([0, 0, -1, -1]);

    // The box around everything, and a grid over it whose cells are about
    // the size of an item.
    let mut all = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    let (mut widths, mut heights, mut drawn) = (0i64, 0i64, 0i64);
    for index in 0..count {
        let rect = rect(index);
        if !is_empty(rect) {
            all = [
                all[0].min(rect[0]),
                all[1].min(rect[1]),
                all[2].max(rect[2]),
                all[3].max(rect[3]),
            ];
            // (An item as large as a screen is not what a cell is sized for.)
            widths += (rect[2] as i64 - rect[0] as i64 + 1).min(16 * CELL);
            heights += (rect[3] as i64 - rect[1] as i64 + 1).min(16 * CELL);
            drawn += 1;
        }
    }
    let (width, height) = (
        (all[2] as i64 - all[0] as i64 + 1).max(1),
        (all[3] as i64 - all[1] as i64 + 1).max(1),
    );
    let columns = (width / (widths / drawn.max(1)).max(CELL)).clamp(1, MAX_CELLS);
    let rows = (height / (heights / drawn.max(1)).max(CELL)).clamp(1, MAX_CELLS);
    let (cell_width, cell_height) = ((width + columns - 1) / columns, (height + rows - 1) / rows);
    let cell_count = (columns * rows) as usize;
    if scratch.cells.len() < cell_count {
        scratch.cells.resize_with(cell_count, Vec::new);
    }
    for cell in &mut scratch.cells[..cell_count] {
        cell.clear();
    }
    scratch.large.clear();
    scratch.layers.clear();
    scratch.layers.resize(count, 0);
    scratch.stamps.clear();
    scratch.stamps.resize(count, 0);

    // An item's layer is one more than the highest layer of the items
    // beneath it that it overlaps.
    let mut tests = 0usize;
    let budget = TESTS_PER_ITEM * count + 4096;
    let mut top_layer = 0;
    for index in 0..count {
        let this = rect(index);
        if is_empty(this) {
            continue;
        }
        let mut layer = 0;
        tests += scratch.large.len();
        for &below in &scratch.large {
            if overlaps(this, rect(below as usize)) {
                layer = layer.max(scratch.layers[below as usize] + 1);
            }
        }
        let column_range = (
            (this[0] as i64 - all[0] as i64) / cell_width,
            (this[2] as i64 - all[0] as i64) / cell_width,
        );
        let row_range = (
            (this[1] as i64 - all[1] as i64) / cell_height,
            (this[3] as i64 - all[1] as i64) / cell_height,
        );
        let stamp = index as u32 + 1;
        for row in row_range.0..=row_range.1 {
            for column in column_range.0..=column_range.1 {
                let cell = &scratch.cells[(row * columns + column) as usize];
                tests += cell.len();
                for &below in cell {
                    // An item is in every cell it touches: test it once.
                    if scratch.stamps[below as usize] != stamp {
                        scratch.stamps[below as usize] = stamp;
                        if overlaps(this, rect(below as usize)) {
                            layer = layer.max(scratch.layers[below as usize] + 1);
                        }
                    }
                }
            }
        }
        if tests > budget {
            return false;
        }
        scratch.layers[index] = layer;
        top_layer = top_layer.max(layer);
        let covered = (column_range.1 - column_range.0 + 1) * (row_range.1 - row_range.0 + 1);
        if covered > LARGE {
            scratch.large.push(index as u32);
        } else {
            for row in row_range.0..=row_range.1 {
                for column in column_range.0..=column_range.1 {
                    scratch.cells[(row * columns + column) as usize].push(index as u32);
                }
            }
        }
    }

    // By layer, then by what they are drawn with, then as the stack has them.
    scratch.keys.clear();
    for index in 0..count {
        let item = &items[start + index];
        if item.family >= MAX_FAMILIES || item.group >= MAX_GROUPS {
            return false;
        }
        scratch.keys.push(
            (scratch.layers[index] as u64) << 44
                | (item.family as u64) << 34
                | (item.group as u64) << 20
                | index as u64,
        );
    }
    scratch.keys.sort_unstable();

    // Layer by layer, beginning each with what the layer before ended with,
    // so that the batch goes on.
    let family_of = |key: u64| ((key >> 34) & (MAX_FAMILIES as u64 - 1)) as u32;
    let group_of = |key: u64| ((key >> 20) & (MAX_GROUPS as u64 - 1)) as u32;
    let mut emit = |keys: &[u64], last: &mut Option<(u32, u32)>| {
        for &key in keys {
            order.push(start as u32 + (key & (MAX_ITEMS as u64 - 1)) as u32);
            let (family, group) = (family_of(key), group_of(key));
            *last = Some(match *last {
                // An item of any group leaves the batch's texture as it was.
                Some((last_family, last_group)) if last_family == family && group == 0 => {
                    (family, last_group)
                }
                _ => (family, group),
            });
        }
    };
    let mut layer_start = 0;
    while layer_start < count {
        let layer = scratch.keys[layer_start] >> 44;
        let layer_end =
            layer_start + scratch.keys[layer_start..].partition_point(|&key| key >> 44 == layer);
        let keys = &scratch.keys[layer_start..layer_end];
        match *last {
            Some((family, group)) => {
                // The family the last item was of, if this layer has any of it.
                let family_start = keys.partition_point(|&key| family_of(key) < family);
                let family_end = keys.partition_point(|&key| family_of(key) <= family);
                let same_family = &keys[family_start..family_end];
                // Of it: the items of any group, then the group the batch is
                // of, then the rest.
                let any_end = same_family.partition_point(|&key| group_of(key) == 0);
                let group_start = same_family.partition_point(|&key| group_of(key) < group);
                let group_end = same_family.partition_point(|&key| group_of(key) <= group);
                emit(&same_family[..any_end], last);
                if group != 0 {
                    emit(&same_family[group_start..group_end], last);
                    emit(&same_family[any_end..group_start], last);
                    emit(&same_family[group_end..], last);
                } else {
                    emit(&same_family[any_end..], last);
                }
                emit(&keys[..family_start], last);
                emit(&keys[family_end..], last);
            }
            None => emit(keys, last),
        }
        layer_start = layer_end;
    }
    true
}

/// Whether `positions` (where in the order each item is) still has item
/// `index` on the right side of every item it overlaps.
fn still_in_order(items: &[OrderItem], positions: &[u32], index: usize) -> bool {
    let Some(this) = items[index].rect else {
        return true;
    };
    if is_empty(this) {
        return true;
    }
    items.iter().enumerate().all(|(other, item)| {
        other == index
            || item.rect.is_none_or(|rect| {
                is_empty(rect)
                    || !overlaps(this, rect)
                    || (other < index) == (positions[other] < positions[index])
            })
    })
}

/// How often the order of the UI's items was kept and how often worked out,
/// since the app began.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UiDrawOrderStats {
    /// Phases whose items were the frame before's: its order was used.
    pub kept: u64,
    /// Phases in which items were replaced by others like them, and the
    /// frame before's order was found to hold for them.
    pub checked: u64,
    /// Phases whose order was worked out.
    pub ordered: u64,
}

/// The order the UI's items were drawn in last frame, for each view.
#[derive(Resource)]
pub struct UiDrawOrder {
    /// Whether the items are ordered by overlap. On by default; off, the
    /// phase is left in the stack's order, as it was before there was this.
    pub by_overlap: bool,
    views: HashMap<RetainedViewEntity, ViewOrder>,
    frame: u32,
    scratch: OrderScratch,
    queued: Vec<Queued>,
    by_stack: Vec<u32>,
    stack_keys: Vec<u64>,
    changed: Vec<u32>,
    taken: Vec<Option<((Entity, MainEntity), TransparentUi)>>,
    families: HashMap<(DrawFunctionId, CachedRenderPipelineId), u32>,
    groups: HashMap<UntypedAssetId, u32>,
    stats: UiDrawOrderStats,
}

impl Default for UiDrawOrder {
    fn default() -> Self {
        Self {
            by_overlap: true,
            views: HashMap::default(),
            frame: 0,
            scratch: OrderScratch::default(),
            queued: Vec::new(),
            by_stack: Vec::new(),
            stack_keys: Vec::new(),
            changed: Vec::new(),
            taken: Vec::new(),
            families: HashMap::default(),
            groups: HashMap::default(),
            stats: UiDrawOrderStats::default(),
        }
    }
}

impl UiDrawOrder {
    /// How often the order was kept, checked and worked out.
    pub fn stats(&self) -> UiDrawOrderStats {
        self.stats
    }
}

/// An item as it was queued: what says that it is the same item, in the same
/// place in the stack, drawn the same way.
type Queued = (Entity, FloatOrd, DrawFunctionId, CachedRenderPipelineId);

#[derive(Default)]
struct ViewOrder {
    /// The frame the view was last seen in.
    frame: u32,
    /// Whether its order was worked out by overlap.
    by_overlap: bool,
    /// The items in the order they were queued in.
    queued: Vec<Queued>,
    /// For each place in the order to draw in, which of `queued` is drawn.
    drawn: Vec<u32>,
    /// The items in stack order.
    stack: Vec<Queued>,
    /// What the items in stack order cover and are drawn with.
    extents: Vec<Option<UiItemExtent>>,
    items: Vec<OrderItem>,
    /// The order to draw in, as indices of `stack`, and where in it each
    /// item of `stack` is.
    order: Vec<u32>,
    positions: Vec<u32>,
}

/// A number that sorts as the sort key does: as [`FloatOrd`] compares, with
/// zero of either sign the same and a NaN before everything.
fn sortable(key: FloatOrd) -> u32 {
    if key.0.is_nan() {
        return 0;
    }
    // Adding zero makes a negative zero positive.
    let bits = (key.0 + 0.0).to_bits();
    if bits & (1 << 31) != 0 {
        !bits
    } else {
        bits | 1 << 31
    }
}

/// How many tests of an item against another the check of a changed frame
/// may make before the order is worked out afresh instead.
const CHECK_BUDGET: usize = 1 << 16;

/// Sorts the UI's phases: by the stack, and then by overlap (see the module).
///
/// It stands where `sort_phase_system::<TransparentUi>` stood.
pub fn sort_ui_phases(
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    extents: Query<&UiItemExtent>,
    mut draw_order: ResMut<UiDrawOrder>,
) {
    let UiDrawOrder {
        by_overlap,
        views,
        frame,
        scratch,
        queued,
        by_stack,
        stack_keys,
        changed,
        taken,
        families,
        groups,
        stats,
    } = &mut *draw_order;
    *frame = frame.wrapping_add(1);

    for (view_key, phase) in phases.iter_mut() {
        let count = phase.items.len();
        if count < 2 {
            continue;
        }
        queued.clear();
        queued.extend(phase.items.values().map(|item| {
            (
                item.entity.0,
                item.sort_key,
                item.draw_function,
                item.pipeline,
            )
        }));
        let view = views.entry(*view_key).or_default();
        view.frame = *frame;
        if view.by_overlap != *by_overlap {
            // The switch was thrown: nothing of the last order holds.
            *view = ViewOrder {
                frame: *frame,
                by_overlap: *by_overlap,
                ..Default::default()
            };
        }

        if *queued != view.queued {
            // The stack's order: by key, and as queued where the keys are equal.
            stack_keys.clear();
            stack_keys.extend(
                queued
                    .iter()
                    .enumerate()
                    .map(|(index, item)| (sortable(item.1) as u64) << 32 | index as u64),
            );
            stack_keys.sort_unstable();
            by_stack.clear();
            by_stack.extend(stack_keys.iter().map(|&key| key as u32));

            // Is it last frame's stack, but for items replaced by others
            // drawn the same way?
            let mut keep = view.stack.len() == count;
            if keep {
                changed.clear();
                for (index, (&now, before)) in by_stack.iter().zip(&view.stack).enumerate() {
                    let now = queued[now as usize];
                    if (now.2, now.3) != (before.2, before.3) {
                        keep = false;
                        break;
                    }
                    if now.0 != before.0 {
                        changed.push(index as u32);
                    }
                }
                keep &= changed.len() * count <= CHECK_BUDGET;
            }
            if keep {
                for &index in changed.iter() {
                    let index = index as usize;
                    let extent = extents
                        .get(queued[by_stack[index] as usize].0)
                        .ok()
                        .copied();
                    // The same kind of thing: of known extent or not, and of
                    // the same group.
                    if extent.map(|extent| extent.group)
                        != view.extents[index].map(|extent| extent.group)
                    {
                        keep = false;
                        break;
                    }
                    view.extents[index] = extent;
                    view.items[index].rect = extent.map(|extent| extent.rect());
                }
            }
            if keep {
                keep = changed
                    .iter()
                    .all(|&index| still_in_order(&view.items, &view.positions, index as usize));
            }

            view.stack.clear();
            view.stack
                .extend(by_stack.iter().map(|&index| queued[index as usize]));
            if keep {
                stats.checked += 1;
            } else {
                stats.ordered += 1;
                families.clear();
                groups.clear();
                view.extents.clear();
                view.items.clear();
                // Most items are drawn the way the item before them is.
                let mut last_family = None;
                let mut last_group = None;
                for item in &view.stack {
                    let extent = extents.get(item.0).ok().copied();
                    let family = match last_family {
                        Some((key, family)) if key == (item.2, item.3) => family,
                        _ => {
                            let next_family = families.len() as u32;
                            let family = *families.entry((item.2, item.3)).or_insert(next_family);
                            last_family = Some(((item.2, item.3), family));
                            family
                        }
                    };
                    let group = match extent.map(|extent| extent.group) {
                        Some(UiBatchGroup::Asset(asset)) => match last_group {
                            Some((key, group)) if key == asset => group,
                            _ => {
                                let next_group = groups.len() as u32 + 1;
                                let group = *groups.entry(asset).or_insert(next_group);
                                last_group = Some((asset, group));
                                group
                            }
                        },
                        Some(UiBatchGroup::Any) | None => 0,
                    };
                    view.extents.push(extent);
                    view.items.push(OrderItem {
                        rect: extent.map(|extent| extent.rect()),
                        family,
                        group,
                    });
                }
                if *by_overlap {
                    layered_order(&view.items, scratch, &mut view.order);
                } else {
                    view.order.clear();
                    view.order.extend(0..count as u32);
                }
                view.positions.clear();
                view.positions.resize(count, 0);
                for (position, &index) in view.order.iter().enumerate() {
                    view.positions[index as usize] = position as u32;
                }
            }
            view.drawn.clear();
            view.drawn
                .extend(view.order.iter().map(|&index| by_stack[index as usize]));
            mem::swap(&mut view.queued, queued);
        } else {
            stats.kept += 1;
        }

        // Put the phase in that order.
        if view
            .drawn
            .iter()
            .enumerate()
            .all(|(position, &index)| position == index as usize)
        {
            continue;
        }
        taken.clear();
        taken.extend(phase.items.drain(..).map(Some));
        for &index in &view.drawn {
            if let Some((key, item)) = taken[index as usize].take() {
                phase.items.insert(key, item);
            }
        }
    }

    views.retain(|_, view| view.frame == *frame);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_asset::AssetId;
    use bevy_ecs::system::RunSystemOnce;
    use bevy_image::Image;
    use bevy_render::render_phase::{PhaseItem, PhaseItemExtraIndex, SortedRenderPhase};
    use bevy_ui::CalculatedClipRect;
    use smallvec::smallvec;

    fn item(rect: [i32; 4], family: u32, group: u32) -> OrderItem {
        OrderItem {
            rect: Some(rect),
            family,
            group,
        }
    }

    const UNKNOWN: OrderItem = OrderItem {
        rect: None,
        family: 9,
        group: 0,
    };

    fn order_of(items: &[OrderItem]) -> Vec<u32> {
        let mut order = Vec::new();
        layered_order(items, &mut OrderScratch::default(), &mut order);
        order
    }

    fn positions_of(order: &[u32]) -> Vec<u32> {
        let mut positions = vec![u32::MAX; order.len()];
        for (position, &index) in order.iter().enumerate() {
            assert_eq!(
                positions[index as usize],
                u32::MAX,
                "an item is drawn twice"
            );
            positions[index as usize] = position as u32;
        }
        positions
    }

    fn draws(items: &[OrderItem], order: &[u32]) -> usize {
        super::draws(items, order.iter().copied())
    }

    /// Fails unless `order` draws every item once, every overlapping pair in
    /// stack order, and nothing on the other side of an item of unknown extent.
    fn assert_same_picture(items: &[OrderItem], order: &[u32]) {
        assert_eq!(order.len(), items.len());
        let positions = positions_of(order);
        for (above, upper) in items.iter().enumerate() {
            for (below, lower) in items[..above].iter().enumerate() {
                let must_keep = match (lower.rect, upper.rect) {
                    (Some(lower), Some(upper)) => {
                        !is_empty(lower) && !is_empty(upper) && overlaps(lower, upper)
                    }
                    _ => true,
                };
                assert!(
                    !must_keep || positions[below] < positions[above],
                    "{lower:?} (item {below}) is beneath {upper:?} (item {above}) and is drawn after it"
                );
            }
        }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, bound: u32) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % bound as u64) as u32
        }
    }

    #[test]
    fn every_overlapping_pair_keeps_its_stack_order() {
        for seed in 0..300 {
            let mut random = Random(seed);
            let count = 3 + random.below(120) as usize;
            let spread = 40 + random.below(600) as i32;
            let items: Vec<OrderItem> = (0..count)
                .map(|_| match random.below(40) {
                    // Now and then an item nothing is known of, an item that
                    // touches no pixel, and one over everything.
                    0 => UNKNOWN,
                    1 => item([5, 5, 4, 9], random.below(3), random.below(4)),
                    2 => item([-10_000, -10_000, 10_000, 10_000], random.below(3), 0),
                    _ => {
                        let (x, y) = (random.below(spread as u32) as i32, random.below(300) as i32);
                        let (w, h) = (random.below(90) as i32, random.below(60) as i32);
                        item([x, y, x + w, y + h], random.below(3), random.below(4))
                    }
                })
                .collect();
            let order = order_of(&items);
            assert_same_picture(&items, &order);
            // And it never makes more draws than the stack's order does.
            let stack: Vec<u32> = (0..count as u32).collect();
            assert!(
                draws(&items, &order) <= draws(&items, &stack),
                "seed {seed}: {} draws where the stack's order makes {}",
                draws(&items, &order),
                draws(&items, &stack)
            );
        }
    }

    /// Panels side by side, each a background, a border, a label, an icon
    /// and a value: five items that lie over one another, of three textures.
    fn panels(count: i32) -> Vec<OrderItem> {
        let mut items = Vec::new();
        for panel in 0..count {
            let x = panel * 100;
            items.push(item([x, 0, x + 89, 59], 0, 0));
            items.push(item([x, 0, x + 89, 59], 0, 0));
            items.push(item([x + 5, 5, x + 60, 20], 0, 1));
            items.push(item([x + 65, 5, x + 85, 25], 0, 2));
            items.push(item([x + 5, 30, x + 60, 50], 0, 1));
        }
        items
    }

    #[test]
    fn items_that_do_not_overlap_are_drawn_together() {
        let items = panels(12);
        let stack: Vec<u32> = (0..items.len() as u32).collect();
        // In stack order every panel is two draws: its icon, and its value
        // (which the next panel's background, border and label go on).
        assert_eq!(draws(&items, &stack), 1 + 12 * 2);
        let order = order_of(&items);
        assert_same_picture(&items, &order);
        // In the order by overlap: everything without a texture and every
        // label and value, then every icon.
        assert_eq!(draws(&items, &order), 2);
    }

    #[test]
    fn a_draw_goes_on_into_the_layer_above() {
        // Three images side by side, of textures 1, 2 and 3, and over the
        // first and the third another of its own texture.
        let items = [
            item([0, 0, 50, 50], 0, 1),
            item([100, 0, 150, 50], 0, 2),
            item([200, 0, 250, 50], 0, 3),
            item([0, 0, 50, 50], 0, 1),
            item([200, 0, 250, 50], 0, 3),
        ];
        // The stack's order is five draws: 1, 2, 3, 1, 3. So would the layers
        // be, each in the same order of textures.
        assert_eq!(draws(&items, &[0, 1, 2, 3, 4]), 5);
        let order = order_of(&items);
        assert_same_picture(&items, &order);
        // The upper layer begins with the texture the lower one ended with:
        // 1, 2, 3 and 3, 1.
        assert_eq!(order, [0, 1, 2, 4, 3]);
        assert_eq!(draws(&items, &order), 4);
    }

    #[test]
    fn nothing_is_drawn_across_an_item_of_unknown_extent() {
        // Texts that do not overlap, with an unknown item between two of them.
        let mut items = vec![
            item([0, 0, 10, 10], 0, 1),
            item([20, 0, 30, 10], 0, 2),
            item([40, 0, 50, 10], 0, 1),
            UNKNOWN,
            item([60, 0, 70, 10], 0, 2),
            item([80, 0, 90, 10], 0, 1),
            item([100, 0, 110, 10], 0, 2),
        ];
        let order = order_of(&items);
        assert_same_picture(&items, &order);
        assert_eq!(order[3], 3, "the unknown item is where it was");
        // Before it: textures 1, 1, 2. After it: 2, 2, 1 or 1, 2, 2.
        assert_eq!(draws(&items, &order), 5);
        // Without it, the six are two draws.
        items.remove(3);
        let order = order_of(&items);
        assert_same_picture(&items, &order);
        assert_eq!(draws(&items, &order), 2);
    }

    #[test]
    fn a_run_too_dense_to_be_worth_ordering_stays_in_stack_order() {
        // Every item over every other: there is nothing to bring together,
        // and finding that out item by item would take a test for every pair.
        let items: Vec<OrderItem> = (0..2000)
            .map(|index| item([0, 0, 100 + index % 7, 100], index as u32 % 2, 0))
            .collect();
        let order = order_of(&items);
        assert_eq!(order, (0..2000).collect::<Vec<u32>>());
        // A dense heap of a size it is made for is still ordered, and rightly.
        let items: Vec<OrderItem> = (0..200)
            .map(|index| item([0, 0, 100 + index % 7, 100], index as u32 % 2, 0))
            .collect();
        assert_same_picture(&items, &order_of(&items));
    }

    #[test]
    fn an_order_is_kept_only_while_a_changed_item_agrees_with_it() {
        let mut items = panels(3);
        let order = order_of(&items);
        // The backgrounds, the borders, every label and value, every icon.
        assert_eq!(order, [0, 5, 10, 1, 6, 11, 2, 4, 7, 9, 12, 14, 3, 8, 13]);
        let positions = positions_of(&order);
        // The first panel's label, wider: still over its own panel only.
        items[2].rect = Some([5, 5, 62, 20]);
        assert!(still_in_order(&items, &positions, 2));
        // Over its panel's value, which the stack draws after it: so does the order.
        items[2].rect = Some([5, 25, 60, 45]);
        assert!(still_in_order(&items, &positions, 2));
        // Over the second panel. The stack draws that panel's background over
        // the label; the order drew every background first.
        items[2].rect = Some([105, 5, 160, 20]);
        assert!(!still_in_order(&items, &positions, 2));
        // The first panel's icon over its value. The stack draws the icon
        // first; the order draws every value before any icon.
        items[2].rect = Some([5, 5, 60, 20]);
        items[3].rect = Some([5, 30, 25, 50]);
        assert!(still_in_order(&items, &positions, 2));
        assert!(!still_in_order(&items, &positions, 3));
        // And the order worked out afresh is right again.
        assert_same_picture(&items, &order_of(&items));
    }

    #[test]
    fn an_extent_is_the_pixels_whose_centres_the_item_covers() {
        let any = UiBatchGroup::Any;
        let at = |x: f32, y: f32| Affine2::from_translation(Vec2::new(x, y));
        // A 10 by 4 rectangle with its corner on a pixel corner covers ten by
        // four pixels.
        let extent = UiItemExtent::of_quad(at(105.0, 52.0), Vec2::new(10.0, 4.0), None, any);
        assert_eq!(
            (extent.min, extent.max),
            (IVec2::new(100, 50), IVec2::new(109, 53))
        );
        // The rectangle to its right begins at the next pixel: they share none.
        let beside = UiItemExtent::of_quad(at(115.0, 52.0), Vec2::new(10.0, 4.0), None, any);
        assert_eq!(beside.min.x, 110);
        assert!(!overlaps(extent.rect(), beside.rect()));
        // Edges that meet at a pixel's centre are both given the pixel: which
        // of the two the GPU gives it to is not for this to say.
        let half = UiItemExtent::of_quad(at(105.5, 52.0), Vec2::new(10.0, 4.0), None, any);
        let beside_half = UiItemExtent::of_quad(at(115.5, 52.0), Vec2::new(10.0, 4.0), None, any);
        assert_eq!((half.max.x, beside_half.min.x), (110, 110));
        assert!(overlaps(half.rect(), beside_half.rect()));
        // So are edges within an eighth of a pixel of it.
        let near = UiItemExtent::of_quad(at(105.4, 52.0), Vec2::new(10.0, 4.0), None, any);
        assert_eq!(near.max.x, 110);
        let far = UiItemExtent::of_quad(at(105.3, 52.0), Vec2::new(10.0, 4.0), None, any);
        assert_eq!(far.max.x, 109);

        // A turned rectangle is taken for the box around it.
        let turned = UiItemExtent::of_quad(
            at(100.0, 100.0) * Affine2::from_angle(core::f32::consts::FRAC_PI_4),
            Vec2::splat(20.0),
            None,
            any,
        );
        assert_eq!(
            (turned.min, turned.max),
            (IVec2::splat(86), IVec2::splat(113))
        );

        // A clip cuts it; a clip that leaves nothing leaves no pixel.
        let clip = |min: Vec2, max: Vec2| {
            CalculatedClip::Rects(smallvec![CalculatedClipRect {
                rect: Rect { min, max },
                world_to_clip_local: Affine2::IDENTITY,
            }])
        };
        let cut = UiItemExtent::of_quad(
            at(105.0, 52.0),
            Vec2::new(10.0, 4.0),
            Some(&clip(Vec2::new(103.0, 0.0), Vec2::new(200.0, 52.0))),
            any,
        );
        assert_eq!(
            (cut.min, cut.max),
            (IVec2::new(103, 50), IVec2::new(109, 51))
        );
        let gone = UiItemExtent::of_quad(
            at(105.0, 52.0),
            Vec2::new(10.0, 4.0),
            Some(&clip(Vec2::new(300.0, 0.0), Vec2::new(400.0, 52.0))),
            any,
        );
        assert!(gone.is_empty());
        assert!(UiItemExtent::of_quad(
            at(0.0, 0.0),
            Vec2::ONE,
            Some(&CalculatedClip::FullyClipped),
            any
        )
        .is_empty());
        // A clip with an edge at infinity is not used to cut.
        let open = UiItemExtent::of_quad(
            at(105.0, 52.0),
            Vec2::new(10.0, 4.0),
            Some(&clip(
                Vec2::new(103.0, f32::NEG_INFINITY),
                Vec2::new(200.0, f32::INFINITY),
            )),
            any,
        );
        assert_eq!(open, extent);
        // An item placed nowhere that can be told is taken to be everywhere.
        let lost = UiItemExtent::of_quad(at(f32::NAN, 0.0), Vec2::ONE, None, any);
        assert!(overlaps(lost.rect(), extent.rect()));
    }

    /// A render world with one UI phase, to queue items in and sort.
    struct Phase {
        world: World,
        view: RetainedViewEntity,
    }

    impl Phase {
        fn new() -> Self {
            let mut world = World::new();
            let view = RetainedViewEntity::new(MainEntity::from(Entity::PLACEHOLDER), None, 0);
            let mut phases = ViewSortedRenderPhases::<TransparentUi>::default();
            phases.insert(view, SortedRenderPhase::default());
            world.insert_resource(phases);
            world.init_resource::<UiDrawOrder>();
            Self { world, view }
        }

        /// Spawns an item's render entity: a rectangle of a texture (0: none).
        fn spawn(&mut self, rect: [i32; 4], texture: u128) -> Entity {
            let group = if texture == 0 {
                UiBatchGroup::Any
            } else {
                UiBatchGroup::Asset(
                    AssetId::<Image>::Uuid {
                        uuid: bevy_asset::uuid::Uuid::from_u128(texture),
                    }
                    .untyped(),
                )
            };
            self.world
                .spawn(UiItemExtent {
                    min: IVec2::new(rect[0], rect[1]),
                    max: IVec2::new(rect[2], rect[3]),
                    group,
                })
                .id()
        }

        /// A frame: queues the items (in the order given, each with its place
        /// in the stack), sorts, and returns the phase's order.
        fn frame(&mut self, items: &[(Entity, f32)]) -> Vec<Entity> {
            let mut phases = self
                .world
                .resource_mut::<ViewSortedRenderPhases<TransparentUi>>();
            let phase = phases.get_mut(&self.view).unwrap();
            phase.items.clear();
            for &(entity, sort_key) in items {
                phase.add_transient(TransparentUi {
                    sort_key: FloatOrd(sort_key),
                    entity: (entity, MainEntity::from(Entity::PLACEHOLDER)),
                    pipeline: CachedRenderPipelineId::new(0),
                    draw_function: DrawFunctionId(0),
                    batch_range: 0..0,
                    extra_index: PhaseItemExtraIndex::None,
                    indexed: true,
                });
            }
            self.world.run_system_once(sort_ui_phases).unwrap();
            let phases = self
                .world
                .resource::<ViewSortedRenderPhases<TransparentUi>>();
            phases[&self.view]
                .items
                .values()
                .map(PhaseItem::entity)
                .collect()
        }

        fn stats(&self) -> UiDrawOrderStats {
            self.world.resource::<UiDrawOrder>().stats()
        }
    }

    #[test]
    fn a_sort_key_sorts_as_float_ord_does() {
        let keys = [
            f32::NAN,
            f32::NEG_INFINITY,
            -1.0e9,
            -3.06,
            -0.1,
            -f32::MIN_POSITIVE,
            -0.0,
            0.0,
            f32::MIN_POSITIVE,
            0.01,
            0.06,
            1.0,
            1.04,
            16_777_216.0,
            f32::INFINITY,
            -f32::NAN,
        ];
        for a in keys {
            for b in keys {
                assert_eq!(
                    sortable(FloatOrd(a)).cmp(&sortable(FloatOrd(b))),
                    FloatOrd(a).cmp(&FloatOrd(b)),
                    "{a} and {b}"
                );
            }
        }
    }

    #[test]
    fn the_phase_is_sorted_by_the_stack_and_then_by_overlap() {
        let mut phase = Phase::new();
        // Two panels: a background, an icon over it, a text over it.
        let background = [
            phase.spawn([0, 0, 89, 59], 0),
            phase.spawn([100, 0, 189, 59], 0),
        ];
        let icon = [
            phase.spawn([5, 5, 25, 25], 2),
            phase.spawn([105, 5, 125, 25], 2),
        ];
        let text = [
            phase.spawn([30, 5, 80, 25], 1),
            phase.spawn([130, 5, 180, 25], 1),
        ];
        // Queued in no order at all.
        let queued = [
            (text[1], 5.06),
            (background[0], 1.0),
            (icon[1], 4.04),
            (text[0], 3.06),
            (background[1], 2.0),
            (icon[0], 1.04),
        ];
        let order = phase.frame(&queued);
        // The backgrounds, then the icons together and the texts together,
        // where the stack has icon, text, background, icon, text.
        assert_eq!(&order[..2], &background);
        let (first, second) = (&order[2..4], &order[4..]);
        assert!(
            (first == icon && second == text) || (first == text && second == icon),
            "{order:?}"
        );
        assert_eq!(
            phase.stats(),
            UiDrawOrderStats {
                ordered: 1,
                ..Default::default()
            }
        );

        // The same items the frame after: the same order, not worked out again.
        assert_eq!(phase.frame(&queued), order);
        assert_eq!(phase.stats().kept, 1);
        // Queued in another order (the extraction's maps were shuffled):
        // the same stack, so the same order.
        let mut shuffled = queued;
        shuffled.reverse();
        assert_eq!(phase.frame(&shuffled), order);
        assert_eq!((phase.stats().checked, phase.stats().ordered), (1, 1));

        // The first text changed (a new render entity, wider): it still lies
        // over its panel only, and the order is kept with it in the old one's place.
        let wider = phase.spawn([30, 5, 88, 25], 1);
        let mut changed = queued;
        changed[3].0 = wider;
        let kept = phase.frame(&changed);
        let expected: Vec<Entity> = order
            .iter()
            .map(|&entity| if entity == text[0] { wider } else { entity })
            .collect();
        assert_eq!(kept, expected);
        assert_eq!((phase.stats().checked, phase.stats().ordered), (2, 1));

        // It changed again and now lies over the second panel's icon, which the
        // stack draws after it. If the kept order draws icons before texts
        // that is still right; if it draws texts before icons it is too. Either
        // way the picture must be the stack's: the text before that icon.
        let across = phase.spawn([30, 5, 110, 25], 1);
        changed[3].0 = across;
        let after = phase.frame(&changed);
        let position = |entity| after.iter().position(|&other| other == entity).unwrap();
        assert!(position(across) < position(icon[1]), "{after:?}");
        assert!(position(background[1]) < position(across), "{after:?}");

        // With the ordering switched off the phase is in the stack's order,
        // and switched on again it is ordered again.
        phase.world.resource_mut::<UiDrawOrder>().by_overlap = false;
        assert_eq!(
            phase.frame(&queued),
            [
                background[0],
                icon[0],
                background[1],
                text[0],
                icon[1],
                text[1]
            ]
        );
        phase.world.resource_mut::<UiDrawOrder>().by_overlap = true;
        assert_eq!(phase.frame(&queued), order);

        // An item with no extent (another crate's) is where the stack puts
        // it, and nothing is drawn across it.
        let foreign = phase.world.spawn_empty().id();
        let mut with_foreign = queued.to_vec();
        with_foreign.push((foreign, 2.5));
        let order = phase.frame(&with_foreign);
        let position = |entity| order.iter().position(|&other| other == entity).unwrap();
        for below in [background[0], icon[0], background[1]] {
            assert!(position(below) < position(foreign), "{order:?}");
        }
        for above in [text[0], icon[1], text[1]] {
            assert!(position(foreign) < position(above), "{order:?}");
        }
    }
}
