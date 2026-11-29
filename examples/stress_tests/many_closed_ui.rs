//! UI stress test shaped like a game that keeps its screens built and closes
//! the ones not in use: many root trees, most of their nodes beneath a hidden
//! root or a `Display::None` panel, a few nodes moving and a text changing
//! every frame, and one large screen opened and closed on a switch.
//!
//! It runs without a window (the UI camera draws to an image), for a fixed
//! number of frames, and prints the mean frame time, the archetype count and,
//! built with `--features trace,debug` (the spans, and their systems' names), the
//! mean time of every system: in steady
//! frames, and in the frames the large screen opens and closes. It also
//! prints what the UI pass drew in the last frame (items and draws) and what
//! the font atlases hold (textures, glyphs, and bytes in the main world and on
//! the GPU).
//!
//! ```text
//! cargo run --release --features trace,debug --example many_closed_ui -- --toggle 60
//! ```

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

use argh::FromArgs;
use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    camera::RenderTarget,
    log::{
        tracing::{
            field::{Field, Visit},
            span::{Attributes, Id},
            Subscriber,
        },
        tracing_subscriber::{layer::Context, registry::LookupSpan, Layer},
        BoxedLayer, LogPlugin,
    },
    math::Affine2,
    prelude::*,
    render::{
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{Extent3d, TextureDimension, TextureFormat},
    },
    ui::{ComputedNode, ExternalLayout, SkipClosedSubtrees, UiGlobalTransform},
    window::ExitCondition,
    winit::WinitPlugin,
};

#[path = "../helpers/ui_stats.rs"]
mod ui_stats;
use ui_stats::{SharedUiStats, UiStatsPlugin};

#[derive(FromArgs, Resource, Clone)]
/// `many_closed_ui` UI benchmark: many root trees, most of them closed
struct Args {
    /// how many root trees besides the large screen
    #[argh(option, default = "500")]
    roots: usize,

    /// how many UI nodes in all, the large screen's included
    #[argh(option, default = "6000")]
    nodes: usize,

    /// how many nodes the large screen has
    #[argh(option, default = "900")]
    screen: usize,

    /// the share of the root trees that are closed, in percent
    #[argh(option, default = "80")]
    closed: usize,

    /// open or close the large screen every this many frames (0: it stays closed)
    #[argh(option, default = "0")]
    toggle: usize,

    /// close the large screen with `Display::None` on its panel instead of hiding its root
    #[argh(switch)]
    toggle_display: bool,

    /// how many nodes move every frame
    #[argh(option, default = "17")]
    moving: usize,

    /// how many frames to measure
    #[argh(option, default = "600")]
    frames: usize,

    /// how many frames to run before measuring
    #[argh(option, default = "120")]
    warmup: usize,

    /// lay the closed trees and the large screen out with bevy_ui instead of marking them `ExternalLayout`
    #[argh(switch)]
    no_external: bool,

    /// turn `SkipClosedSubtrees` off
    #[argh(switch)]
    no_skip: bool,
}

/// Which kind of frame is running: what the span times are filed under.
static FRAME_KIND: AtomicUsize = AtomicUsize::new(WARMUP);
const STEADY: usize = 0;
const OPENS: usize = 1;
const CLOSES: usize = 2;
const AFTER_CLOSE: usize = 3;
const WARMUP: usize = 4;
const KINDS: [&str; 4] = ["steady", "opens", "closes", "after_close"];

/// Time spent in each system's span, by frame kind: nanoseconds and runs.
static SPAN_TIMES: Mutex<Vec<(String, [(u64, u64); 4])>> = Mutex::new(Vec::new());

/// Sums the time spent inside every system's span (they exist with the
/// `trace` feature).
struct SpanTimes;

struct SystemSpan(usize);
struct Entered(Instant);

struct NameVisitor(Option<String>);

impl Visit for NameVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "name" {
            self.0 = Some(value.to_string());
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn core::fmt::Debug) {
        if field.name() == "name" && self.0.is_none() {
            self.0 = Some(format!("{value:?}"));
        }
    }
}

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for SpanTimes {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let kind = attrs.metadata().name();
        if kind != "system" && kind != "system_commands" {
            return;
        }
        let mut visitor = NameVisitor(None);
        attrs.record(&mut visitor);
        let (Some(name), Some(span)) = (visitor.0, ctx.span(id)) else {
            return;
        };
        let name = if kind == "system" {
            name
        } else {
            format!("commands of {name}")
        };
        let mut times = SPAN_TIMES.lock().unwrap();
        times.push((name, [(0, 0); 4]));
        span.extensions_mut().insert(SystemSpan(times.len() - 1));
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            let mut extensions = span.extensions_mut();
            if extensions.get_mut::<SystemSpan>().is_some() {
                extensions.replace(Entered(Instant::now()));
            }
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        let extensions = span.extensions();
        let (Some(SystemSpan(index)), Some(Entered(entered))) =
            (extensions.get::<SystemSpan>(), extensions.get::<Entered>())
        else {
            return;
        };
        let kind = FRAME_KIND.load(Ordering::Relaxed);
        if kind == WARMUP {
            return;
        }
        let nanos = entered.elapsed().as_nanos() as u64;
        let mut times = SPAN_TIMES.lock().unwrap();
        let (total, runs) = &mut times[*index].1[kind];
        *total += nanos;
        *runs += 1;
    }
}

fn span_times(_app: &mut App) -> Option<BoxedLayer> {
    Some(Box::new(SpanTimes))
}

/// The frame being run.
#[derive(Resource, Default)]
struct Frame(usize);

/// The nodes moved every frame.
#[derive(Component)]
struct Moving(f32);

/// The text rewritten every frame.
#[derive(Component)]
struct Ticker;

/// The large screen: its root and its panel.
#[derive(Resource)]
struct Screen {
    root: Entity,
    panel: Entity,
}

/// Something else a node carries: one of three, in any combination.
#[derive(Component)]
struct Kind<const N: usize>;

/// On a panel: the nodes beneath it.
#[derive(Component)]
struct Holds(Vec<Entity>);

/// A node of a tree laid out by this example instead of bevy_ui: where it goes.
#[derive(Component)]
struct Placed {
    center: Vec2,
    size: Vec2,
}

const TARGET: UVec2 = UVec2::new(1280, 720);

fn main() {
    let args: Args = argh::from_env();
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(LogPlugin {
                custom_layer: span_times,
                ..default()
            })
            .disable::<WinitPlugin>()
            // The render world's systems run inside `App::update`, so a frame's
            // time is all of its work.
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins(UiStatsPlugin)
    .insert_resource(SkipClosedSubtrees(!args.no_skip))
    .insert_resource(args.clone())
    .init_resource::<Frame>()
    .add_systems(Startup, setup)
    .add_systems(Update, (move_nodes, tick_text, toggle_screen))
    .add_systems(
        PostUpdate,
        place_external_nodes.in_set(bevy::ui::UiSystems::Layout),
    );

    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let mut times: [Vec<Duration>; 4] = Default::default();
    let mut previous = WARMUP;
    for frame in 0..args.warmup + args.frames {
        app.world_mut().resource_mut::<Frame>().0 = frame;
        let kind = if frame < args.warmup {
            WARMUP
        } else if args.toggle > 0 && frame % args.toggle == 0 {
            if (frame / args.toggle) % 2 == 1 {
                OPENS
            } else {
                CLOSES
            }
        } else if previous == CLOSES {
            AFTER_CLOSE
        } else {
            STEADY
        };
        FRAME_KIND.store(kind, Ordering::Relaxed);
        let start = Instant::now();
        app.update();
        if kind != WARMUP {
            times[kind].push(start.elapsed());
        }
        previous = kind;
    }
    FRAME_KIND.store(WARMUP, Ordering::Relaxed);

    let world = app.world_mut();
    let nodes = world.query::<&Node>().iter(world).count();
    let roots = world
        .query_filtered::<(), (With<Node>, Without<ChildOf>)>()
        .iter(world)
        .count();
    let shown = world
        .query::<(&ComputedNode, &InheritedVisibility)>()
        .iter(world)
        .filter(|(node, visibility)| !node.is_empty() && visibility.get())
        .count();
    let node_id = world.component_id::<Node>().unwrap();
    let ui_archetypes = world
        .archetypes()
        .iter()
        .filter(|archetype| archetype.contains(node_id))
        .count();
    println!(
        "nodes {nodes} shown {shown} roots {roots} archetypes {} ui_archetypes {ui_archetypes}",
        world.archetypes().len(),
    );
    let stats = world.resource::<SharedUiStats>().0.lock().unwrap().clone();
    println!(
        "ui items {} draws {} font_textures {} {:?} atlases {} glyphs {} main_bytes {} gpu_bytes {}",
        stats.items(),
        stats.draws(),
        stats.pages.len(),
        stats.page_sizes,
        stats.atlases,
        stats.glyphs,
        stats.main_bytes,
        stats.gpu_bytes,
    );
    for (kind, times) in times.iter().enumerate() {
        if times.is_empty() {
            continue;
        }
        let mut sorted: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
        sorted.sort_by(f64::total_cmp);
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        println!(
            "frame {} n {} mean_ms {mean:.4} median_ms {:.4}",
            KINDS[kind],
            sorted.len(),
            sorted[sorted.len() / 2],
        );
    }
    // A system has a span in each schedule it is in: sum them by name.
    let mut by_name: HashMap<String, [(u64, u64); 4]> = HashMap::new();
    for (name, kinds) in SPAN_TIMES.lock().unwrap().iter() {
        let sums = by_name.entry(name.clone()).or_default();
        for (sum, (nanos, runs)) in sums.iter_mut().zip(kinds) {
            sum.0 += nanos;
            sum.1 += runs;
        }
    }
    let mut names: Vec<&String> = by_name.keys().collect();
    names.sort();
    for name in names {
        for (kind, (nanos, _)) in by_name[name].iter().enumerate() {
            let frames = times[kind].len();
            if frames == 0 || *nanos == 0 {
                continue;
            }
            // Mean microseconds a frame of this kind.
            println!(
                "span\t{}\t{name}\t{:.3}",
                KINDS[kind],
                *nanos as f64 / 1e3 / frames as f64
            );
        }
    }
}

fn setup(mut commands: Commands, mut images: ResMut<Assets<Image>>, args: Res<Args>) {
    let target = images.add(Image::new_target_texture(
        TARGET.x,
        TARGET.y,
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    // With no window there is no default UI camera: this one is named.
    commands.spawn((
        Camera2d,
        RenderTarget::Image(target.into()),
        IsDefaultUiCamera,
    ));
    let icon = images.add(Image::new_fill(
        Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[255, 255, 255, 255],
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));

    let per_root = (args.nodes.saturating_sub(args.screen) / args.roots.max(1)).max(3);
    let open_roots = args.roots * (100 - args.closed.min(100)) / 100;
    let mut moving = args.moving;
    let mut ticker = true;
    for index in 0..args.roots {
        let open = index < open_roots;
        // The open trees are a HUD's: bevy_ui lays them out, some of their
        // nodes move and one of their texts changes. The closed ones are
        // screens: half behind a hidden root, half beneath a collapsed panel.
        let external = !open && !args.no_external;
        let origin = Vec2::new(
            (index % 25) as f32 * 50.0,
            (index / 25 % 14) as f32 * 50.0 + 10.0,
        );
        let (root, panel) = tree(&mut commands, per_root, origin, external, &icon, index);
        if open {
            if moving > 0 {
                moving -= 1;
                commands.spawn((cell(0), Moving(index as f32), ChildOf(panel)));
            }
            if ticker {
                ticker = false;
                commands.spawn((Text::new("0"), Ticker, ChildOf(panel)));
            }
        } else if index % 2 == 0 {
            commands.entity(root).insert(Visibility::Hidden);
        } else {
            commands.entity(panel).insert(Node {
                display: Display::None,
                ..panel_node()
            });
        }
    }
    let (root, panel) = tree(
        &mut commands,
        args.screen,
        Vec2::new(40.0, 40.0),
        !args.no_external,
        &icon,
        args.roots,
    );
    commands.entity(root).insert(GlobalZIndex(10));
    commands.insert_resource(Screen { root, panel });
}

fn panel_node() -> Node {
    Node {
        flex_wrap: FlexWrap::Wrap,
        width: Val::Percent(100.0),
        height: Val::Percent(100.0),
        ..default()
    }
}

fn cell(seed: usize) -> impl Bundle {
    (
        Node {
            width: Val::Px(40.0),
            height: Val::Px(14.0),
            border: UiRect::all(Val::Px(1.0)),
            ..default()
        },
        BackgroundColor(Color::srgb(0.1, 0.1 + (seed % 7) as f32 * 0.1, 0.3)),
        BorderColor::all(Color::WHITE),
        Placed {
            center: Vec2::new(
                60.0 + (seed % 28) as f32 * 42.0,
                60.0 + (seed / 28 % 40) as f32 * 16.0,
            ),
            size: Vec2::new(40.0, 14.0),
        },
    )
}

/// A tree of `count` nodes: a root, a panel, and cells of which two in five
/// hold a text and one in five an image. Returns the root and the panel.
fn tree(
    commands: &mut Commands,
    count: usize,
    origin: Vec2,
    external: bool,
    icon: &Handle<Image>,
    seed: usize,
) -> (Entity, Entity) {
    let root = commands
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(origin.x),
                top: Val::Px(origin.y),
                width: Val::Px(if count > 100 { 1200.0 } else { 48.0 }),
                height: Val::Px(if count > 100 { 640.0 } else { 48.0 }),
                ..default()
            },
            Placed {
                center: origin + 24.0,
                size: Vec2::splat(48.0),
            },
        ))
        .id();
    let panel = commands
        .spawn((
            panel_node(),
            Placed {
                center: origin + 24.0,
                size: Vec2::splat(48.0),
            },
            ChildOf(root),
        ))
        .id();
    let mut made = vec![root, panel];
    let mut left = count.saturating_sub(2);
    let mut index = 0;
    while left > 0 {
        let holder = commands.spawn((cell(seed + index), ChildOf(panel))).id();
        made.push(holder);
        left -= 1;
        if left > 0 && index % 5 < 2 {
            let text = commands.spawn((
                Text::new(format!("Item {}", seed + index)),
                TextFont::from_font_size(9.0),
                Placed {
                    center: Vec2::new(
                        60.0 + ((seed + index) % 28) as f32 * 42.0,
                        60.0 + ((seed + index) / 28 % 40) as f32 * 16.0,
                    ),
                    size: Vec2::new(36.0, 10.0),
                },
                ChildOf(holder),
            ));
            made.push(text.id());
            left -= 1;
        } else if left > 0 && index % 5 == 2 {
            let image = commands.spawn((
                ImageNode::new(icon.clone()),
                Node {
                    width: Val::Px(8.0),
                    height: Val::Px(8.0),
                    ..default()
                },
                Placed {
                    center: Vec2::new(
                        60.0 + ((seed + index) % 28) as f32 * 42.0,
                        60.0 + ((seed + index) / 28 % 40) as f32 * 16.0,
                    ),
                    size: Vec2::splat(8.0),
                },
                ChildOf(holder),
            ));
            made.push(image.id());
            left -= 1;
        }
        index += 1;
    }
    commands.entity(panel).insert(Holds(made[2..].to_vec()));
    for (index, entity) in made.into_iter().enumerate() {
        let mut entity = commands.entity(entity);
        if external {
            entity.insert(ExternalLayout);
        }
        // A game's nodes differ in what else they carry, and every
        // combination is an archetype.
        match (seed * 7 + index) % 8 {
            1 => entity.insert(Kind::<0>),
            2 => entity.insert(Kind::<1>),
            3 => entity.insert((Kind::<0>, Kind::<1>)),
            4 => entity.insert(Kind::<2>),
            5 => entity.insert((Kind::<0>, Kind::<2>)),
            6 => entity.insert((Kind::<1>, Kind::<2>)),
            7 => entity.insert((Kind::<0>, Kind::<1>, Kind::<2>)),
            _ => &mut entity,
        };
    }
    (root, panel)
}

/// Stands in for the layout that owns the `ExternalLayout` trees. It writes
/// a new node's geometry once, and when a panel collapses or opens, the sizes
/// of what the panel holds: nothing beneath a `Display::None` node has a
/// size, which is how the UI's renderer knows not to draw it.
fn place_external_nodes(
    mut nodes: Query<(&Placed, &mut ComputedNode, &mut UiGlobalTransform), With<ExternalLayout>>,
    added: Query<Entity, Added<ExternalLayout>>,
    panels: Query<(&Node, &Holds), (Changed<Node>, With<ExternalLayout>)>,
) {
    for entity in &added {
        if let Ok((placed, mut computed, mut transform)) = nodes.get_mut(entity) {
            computed.size = placed.size;
            computed.unrounded_size = placed.size;
            computed.inverse_scale_factor = 1.0;
            *transform = Affine2::from_translation(placed.center).into();
        }
    }
    for (panel, holds) in &panels {
        for &entity in &holds.0 {
            if let Ok((placed, mut computed, _)) = nodes.get_mut(entity) {
                let size = if panel.display == Display::None {
                    Vec2::ZERO
                } else {
                    placed.size
                };
                if computed.size != size {
                    computed.size = size;
                    computed.unrounded_size = size;
                }
            }
        }
    }
}

fn move_nodes(mut nodes: Query<(&mut Node, &Moving)>, frame: Res<Frame>) {
    for (mut node, phase) in &mut nodes {
        node.left = Val::Px(((frame.0 as f32 * 0.1 + phase.0).sin() + 1.0) * 4.0);
    }
}

fn tick_text(mut texts: Query<&mut Text, With<Ticker>>, frame: Res<Frame>) {
    for mut text in &mut texts {
        text.0 = frame.0.to_string();
    }
}

fn toggle_screen(
    screen: Res<Screen>,
    args: Res<Args>,
    frame: Res<Frame>,
    mut nodes: Query<&mut Node>,
    mut visibilities: Query<&mut Visibility>,
) {
    let open = args.toggle > 0 && (frame.0 / args.toggle) % 2 == 1;
    if args.toggle_display {
        let display = if open { Display::Flex } else { Display::None };
        if let Ok(mut node) = nodes.get_mut(screen.panel)
            && node.display != display
        {
            node.display = display;
        }
    } else {
        let visibility = if open {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
        if let Ok(mut current) = visibilities.get_mut(screen.root)
            && *current != visibility
        {
            *current = visibility;
        }
    }
}
