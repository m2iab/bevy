//! Draws fixed scenes of UI and text off screen and writes the pixels to
//! files, so that two builds of the engine can be compared byte for byte.
//!
//! Every scene is built from a seed and nothing else: no clock, no window,
//! no file but the fonts in `assets/fonts`. A scene is drawn in steps (as it
//! is built, after some of it changed, after nothing changed but a text that
//! gained glyphs frame by frame, after the scale factor changed, and after it
//! went through four more values and came back), and each step's picture of each camera is written to
//! `<out>/<scene>-seed<seed>-x<scale>-step<step>-cam<camera>.rgba` as raw
//! RGBA8, with a hash of it printed. Build the example at two commits, run
//! both with the same arguments and different `--out`, and compare the
//! directories with `diff -r` (or `cmp`).
//!
//! It also prints, for every step, the UI's items and draws and what the
//! font atlases hold.
//!
//! ```text
//! cargo run --release --example ui_proof -- --scene overlap --seed 7 --scale 1.7727 --out /tmp/new
//! ```
//!
//! Where a glyph lies in a font atlas is not part of a scene, and a picture
//! depends on it a little: the GPU works out a texel's place from the
//! glyph's place in its texture with rounding, so the same glyph drawn from
//! another place in another texture can differ by a level in a channel where
//! its edge is blended. `--prefill` lays out texts nobody sees first, which
//! moves the scene's glyphs in the atlases and nothing else: two runs of one
//! build with and without it show how much that is. (A text with
//! `FontSmoothing::None` whose pixels fall exactly between texels can jump a
//! whole texel: `--half-pixel` builds one.) The scene `one` has a single
//! face at a single size, for comparing builds that place its glyphs alike.
//!
//! Scenes: `one` (texts of one face and size, in UI and `Text2d`), `text` (UI text: sizes, faces, weights, alpha, shadows, clipping,
//! a rotated and scaled node, spans and decorations, an editable text),
//! `text2d` (`Text2d` with shadows, transforms and sprites), `overlap`
//! (random overlapping rectangles, borders, texts, images, gradients,
//! shadows, nine-slices and UI materials under clipping parents and z
//! indices, on two cameras) and `hud` (panels with a border, a label, a
//! value, an icon and a bar, some gradients and a material ring).

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use argh::FromArgs;
use bevy::{
    app::PluginsState,
    asset::RenderAssetUsages,
    camera::{ImageRenderTarget, RenderTarget},
    image::TextureAtlasLayout,
    prelude::*,
    reflect::TypePath,
    render::{
        gpu_readback::{Readback, ReadbackComplete},
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{AsBindGroup, Extent3d, TextureDimension, TextureFormat, TextureUsages},
        RenderPlugin,
    },
    shader::{Shader, ShaderRef},
    sprite::{Anchor, Text2dShadow},
    text::{
        EditableText, FontHinting, FontSmoothing, Strikethrough, TextBackgroundColor, Underline,
    },
    ui::{widget::NodeImageMode, UiSystems},
    window::ExitCondition,
    winit::WinitPlugin,
};

#[path = "../helpers/ui_stats.rs"]
mod ui_stats;
use ui_stats::{SharedUiStats, UiStatsPlugin};

#[derive(FromArgs, Resource, Clone)]
/// draws fixed UI scenes off screen and writes the pixels
struct Args {
    /// the scene: text, text2d, overlap or hud
    #[argh(option, default = "String::from(\"text\")")]
    scene: String,

    /// the seed of the scene
    #[argh(option, default = "1")]
    seed: u64,

    /// the scale factor of the first camera's target
    #[argh(option, default = "1.0")]
    scale: f32,

    /// how many nodes the overlap scene scatters on its first camera
    #[argh(option, default = "260")]
    count: usize,

    /// the directory the pictures are written to (none: only the hashes are printed)
    #[argh(option)]
    out: Option<String>,

    /// add a line of colour glyphs from this font file to the text scenes
    #[argh(option)]
    emoji: Option<String>,

    /// lay out texts nobody sees before the scene is built, so that the scene's
    /// glyphs lie elsewhere in the font atlases
    #[argh(switch)]
    prefill: bool,

    /// put the text2d scene's unsmoothed text half a pixel off the pixel grid
    #[argh(switch)]
    half_pixel: bool,
}

/// The physical size of the first camera's target, and of the second's.
const TARGETS: [UVec2; 2] = [UVec2::new(1280, 768), UVec2::new(640, 384)];
/// The logical area every scene keeps to: the first target at a scale factor of 2.
const AREA: Vec2 = Vec2::new(640.0, 384.0);

/// A small generator of its own, so that a scene does not depend on a crate's version.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// In `0.0..1.0`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }

    /// In `0..count`.
    fn pick(&mut self, count: usize) -> usize {
        (self.next() % count as u64) as usize
    }

    /// A colour that lets what is beneath it through.
    fn color(&mut self) -> Color {
        Color::srgba(
            self.unit(),
            self.unit(),
            self.unit(),
            self.range(0.25, 0.95),
        )
    }
}

/// What the scenes are made of.
#[derive(Resource, Clone)]
struct Kit {
    cameras: [Entity; 2],
    sans: Handle<Font>,
    mono: Handle<Font>,
    variable: Handle<Font>,
    emoji: Option<Handle<Font>>,
    images: Vec<Handle<Image>>,
    frame: Handle<Image>,
    sheet: Handle<Image>,
    sheet_layout: Handle<TextureAtlasLayout>,
    rings: Vec<Handle<Ring>>,
}

impl Kit {
    fn font(&self, index: usize) -> Handle<Font> {
        match index % 3 {
            0 => self.sans.clone(),
            1 => self.mono.clone(),
            _ => Handle::default(),
        }
    }
}

/// A ring, drawn by a UI material.
#[derive(AsBindGroup, Asset, TypePath, Debug, Clone)]
struct Ring {
    #[uniform(0)]
    color: Vec4,
}

const RING_SHADER: Handle<Shader> =
    bevy::asset::uuid_handle!("6f2c1a55-7d0b-4a8e-9b53-3f0f6d1c2e77");

impl UiMaterial for Ring {
    fn fragment_shader() -> ShaderRef {
        RING_SHADER.into()
    }
}

const RING_SOURCE: &str = "
import bevy_ui_render::ui_vertex_output::UiVertexOutput;

@group(1) @binding(0) var<uniform> color: vec4<f32>;

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let d = length(in.uv - vec2(0.5)) * 2.0;
    let a = smoothstep(0.55, 0.62, d) * (1.0 - smoothstep(0.9, 0.97, d));
    return vec4(color.rgb, color.a * a);
}
";

/// A text the second step rewrites.
#[derive(Component)]
struct Rewritten;

/// A text that gains a few glyphs a frame before the third step.
#[derive(Component)]
struct Trickled;

/// A node the second step moves.
#[derive(Component)]
struct Moved;

/// The pictures read back from the GPU, by camera.
#[derive(Resource, Default, Clone)]
struct Pictures(Arc<Mutex<[Option<Vec<u8>>; 2]>>);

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
            // A picture must not depend on when a pipeline finished compiling.
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .disable::<WinitPlugin>()
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins((UiMaterialPlugin::<Ring>::default(), UiStatsPlugin))
    .insert_resource(ClearColor(Color::srgb(0.02, 0.03, 0.05)))
    .insert_resource(args.clone())
    .init_resource::<Pictures>();

    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let kit = make_kit(app.world_mut(), &args);
    // The fonts reach the text system a frame after they are added.
    run(&mut app, 3);

    let world = app.world_mut();
    let mut rng = Rng(args.seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x5DEE_CE66);
    if args.prefill {
        prefill(world, &kit, args.scale, args.seed);
        // Laid out before the scene exists, or the scene's texts could be
        // the first to be laid out and their glyphs lie where they always do.
        run(&mut app, 2);
    }
    let world = app.world_mut();
    let two_cameras = match args.scene.as_str() {
        "one" => {
            scene_one(world, &kit);
            false
        }
        "text" => {
            scene_text(world, &kit);
            false
        }
        "text2d" => {
            scene_text2d(world, &kit, args.half_pixel);
            false
        }
        "overlap" => {
            scene_overlap(world, &kit, &mut rng, args.count);
            true
        }
        "hud" => {
            scene_hud(world, &kit);
            false
        }
        other => panic!("no scene named {other}"),
    };
    let cameras = if two_cameras { 2 } else { 1 };

    // As built.
    run(&mut app, 6);
    capture(&mut app, &args, 0, cameras);

    // Some of it changed.
    change(app.world_mut(), &kit, &args, &mut rng);
    run(&mut app, 6);
    capture(&mut app, &args, 1, cameras);

    // Nothing changed, but for a text that gains a few glyphs in each of
    // several frames (the text scenes have one).
    for frame in 0..8u32 {
        let world = app.world_mut();
        let mut texts = world.query_filtered::<&mut Text, With<Trickled>>();
        for mut text in texts.iter_mut(world) {
            trickle(&mut text.0, frame);
        }
        let mut texts = world.query_filtered::<&mut Text2d, With<Trickled>>();
        for mut text in texts.iter_mut(world) {
            trickle(&mut text.0, frame);
        }
        app.update();
    }
    run(&mut app, 3);
    capture(&mut app, &args, 2, cameras);

    // The scale factor changed.
    set_scale(app.world_mut(), &kit, args.scale * 1.25);
    run(&mut app, 6);
    capture(&mut app, &args, 3, cameras);

    // The scale factor went through four more values and came back to the first.
    for factor in [1.1, 1.3, 0.8, 1.6] {
        set_scale(app.world_mut(), &kit, args.scale * factor);
        run(&mut app, 3);
    }
    set_scale(app.world_mut(), &kit, args.scale);
    run(&mut app, 6);
    capture(&mut app, &args, 4, cameras);
}

/// Three more letters of the Greek and Cyrillic alphabets.
fn trickle(text: &mut String, frame: u32) {
    for index in 0..3 {
        let letter = if frame % 2 == 0 { 0x3B1 } else { 0x431 } + frame / 2 * 3 + index;
        text.push(char::from_u32(letter).unwrap());
    }
}

/// A camera reads its target's scale factor again when the target image
/// changes, so the image is touched too.
fn set_scale(world: &mut World, kit: &Kit, scale: f32) {
    let mut target = world.get_mut::<RenderTarget>(kit.cameras[0]).unwrap();
    if let RenderTarget::Image(image) = &mut *target {
        image.scale_factor = scale;
    }
    let target = world.resource::<Targets>().0[0].clone();
    if let Some(mut image) = world.resource_mut::<Assets<Image>>().get_mut(&target) {
        // Only a write is a change.
        let _: &mut Image = &mut image;
    }
}

fn run(app: &mut App, frames: usize) {
    for _ in 0..frames {
        app.update();
    }
}

/// Reads the cameras' targets back, writes them and prints what the frame held.
fn capture(app: &mut App, args: &Args, step: usize, cameras: usize) {
    let pictures = app.world().resource::<Pictures>().clone();
    *pictures.0.lock().unwrap() = [None, None];
    let targets = app.world().resource::<Targets>().0.clone();
    // A readback spawned here would be cleared by a one-shot's cleanup before
    // it was ever seen, so these read every frame until they are despawned.
    let mut readers = Vec::new();
    for (camera, target) in targets.iter().enumerate().take(cameras) {
        let pictures = pictures.clone();
        let reader = app
            .world_mut()
            .spawn(Readback::texture(target.clone()))
            .observe(move |event: On<ReadbackComplete>| {
                pictures.0.lock().unwrap()[camera] = Some(event.data.clone());
            })
            .id();
        readers.push(reader);
    }
    let mut frames = 0;
    while pictures.0.lock().unwrap()[..cameras]
        .iter()
        .any(Option::is_none)
    {
        app.update();
        frames += 1;
        assert!(frames < 200, "the pictures never came back");
    }
    for reader in readers {
        app.world_mut().despawn(reader);
    }
    // Whatever was still on its way belongs to the same picture: let it land.
    run(app, 2);
    let stats = app
        .world()
        .resource::<SharedUiStats>()
        .0
        .lock()
        .unwrap()
        .clone();
    println!(
        "step {step} ui views {:?} items {} draws {} font pages {} {:?} atlases {} glyphs {} main_bytes {} gpu_bytes {}",
        stats.views,
        stats.items(),
        stats.draws(),
        stats.pages.len(),
        stats.page_sizes,
        stats.atlases,
        stats.glyphs,
        stats.main_bytes,
        stats.gpu_bytes,
    );
    let pictures = pictures.0.lock().unwrap();
    for (camera, picture) in pictures.iter().enumerate().take(cameras) {
        let picture = picture.as_ref().unwrap();
        assert_eq!(
            picture.len(),
            (TARGETS[camera].x * TARGETS[camera].y * 4) as usize,
            "the picture has padding the example does not expect"
        );
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for byte in picture {
            hash = (hash ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        let name = format!(
            "{}-seed{}-x{}-step{step}-cam{camera}",
            args.scene, args.seed, args.scale
        );
        println!("picture {name} {hash:016x}");
        if let Some(out) = &args.out {
            let directory = PathBuf::from(out);
            std::fs::create_dir_all(&directory).unwrap();
            std::fs::write(directory.join(format!("{name}.rgba")), picture).unwrap();
        }
    }
}

/// The images the cameras draw to.
#[derive(Resource)]
struct Targets([Handle<Image>; 2]);

fn font_bytes(name: &str) -> Vec<u8> {
    let root = std::env::var("BEVY_ASSET_ROOT")
        .or_else(|_| std::env::var("CARGO_MANIFEST_DIR"))
        .unwrap_or_else(|_| String::from("."));
    let path = PathBuf::from(root).join("assets/fonts").join(name);
    std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// A square image with a pattern and soft edges, so that what is beneath shows.
fn pattern(kind: usize, size: u32) -> Image {
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let (u, v) = (x as f32 / size as f32, y as f32 / size as f32);
            let wave = match kind % 5 {
                0 => ((u * 9.0).sin() * (v * 7.0).cos()).abs(),
                1 => (u + v) * 0.5,
                2 => ((x / 4 + y / 4) % 2) as f32,
                3 => 1.0 - ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() * 1.6,
                _ => ((x * 7 + y * 13) % 17) as f32 / 16.0,
            }
            .clamp(0.0, 1.0);
            let alpha = match kind % 3 {
                0 => 1.0,
                1 => 0.35 + 0.65 * v,
                _ => (1.0 - ((u - 0.5).abs().max((v - 0.5).abs()) * 2.0).powi(4)).clamp(0.0, 1.0),
            };
            data.extend_from_slice(&[
                (wave * 255.0) as u8,
                (255.0 - wave * 200.0) as u8,
                ((kind * 53) % 256) as u8,
                (alpha * 255.0) as u8,
            ]);
        }
    }
    Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn make_kit(world: &mut World, args: &Args) -> Kit {
    let mut fonts = world.resource_mut::<Assets<Font>>();
    let sans = fonts.add(Font::from_bytes(font_bytes("FiraSans-Bold.ttf")));
    let mono = fonts.add(Font::from_bytes(font_bytes("FiraMono-Medium.ttf")));
    let variable = fonts.add(Font::from_bytes(font_bytes("MonaSans-VariableFont.ttf")));
    let emoji = args.emoji.as_ref().map(|path| {
        let bytes = std::fs::read(path).unwrap_or_else(|error| panic!("{path}: {error}"));
        fonts.add(Font::from_bytes(bytes))
    });

    world
        .resource_mut::<Assets<Shader>>()
        .insert(
            &RING_SHADER,
            Shader::from_wesl(RING_SOURCE, "ui_proof/ring.wesl"),
        )
        .unwrap();
    let mut rings = world.resource_mut::<Assets<Ring>>();
    let rings = vec![
        rings.add(Ring {
            color: Vec4::new(0.2, 0.9, 1.0, 0.8),
        }),
        rings.add(Ring {
            color: Vec4::new(1.0, 0.5, 0.1, 0.6),
        }),
    ];

    let sheet_layout =
        world
            .resource_mut::<Assets<TextureAtlasLayout>>()
            .add(TextureAtlasLayout::from_grid(
                UVec2::splat(32),
                4,
                1,
                None,
                None,
            ));

    let mut images = world.resource_mut::<Assets<Image>>();
    let patterns = (0..5).map(|kind| images.add(pattern(kind, 48))).collect();
    let frame = images.add(pattern(7, 24));
    // Four icons in a row.
    let mut sheet = pattern(3, 128);
    sheet.resize(Extent3d {
        width: 128,
        height: 32,
        depth_or_array_layers: 1,
    });
    let sheet = images.add(sheet);
    let targets = [0, 1].map(|index| {
        let mut target = Image::new_target_texture(
            TARGETS[index].x,
            TARGETS[index].y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        target.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(target)
    });

    let first = world
        .spawn((
            Camera2d,
            RenderTarget::Image(ImageRenderTarget {
                handle: targets[0].clone(),
                scale_factor: args.scale,
            }),
            IsDefaultUiCamera,
        ))
        .id();
    let second = world
        .spawn((
            Camera2d,
            Camera {
                order: 1,
                ..default()
            },
            RenderTarget::Image(targets[1].clone().into()),
        ))
        .id();
    world.insert_resource(Targets(targets));

    let kit = Kit {
        cameras: [first, second],
        sans,
        mono,
        variable,
        emoji,
        images: patterns,
        frame,
        sheet,
        sheet_layout,
        rings,
    };
    world.insert_resource(kit.clone());
    kit
}

fn at(left: f32, top: f32) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(left),
        top: px(top),
        ..default()
    }
}

fn sized(left: f32, top: f32, width: f32, height: f32) -> Node {
    Node {
        width: px(width),
        height: px(height),
        ..at(left, top)
    }
}

const PANGRAM: &str = "Sphinx of black quartz, judge my vow 0123456789";

fn scene_text(world: &mut World, kit: &Kit) {
    let root = world
        .spawn((
            Node {
                width: percent(100),
                height: percent(100),
                ..default()
            },
            BackgroundColor(Color::srgb(0.07, 0.08, 0.12)),
            UiTargetCamera(kit.cameras[0]),
        ))
        .id();

    // Many sizes, three faces, some of them letting the background through.
    let small = [
        7.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 16.0, 18.0, 20.0, 24.0,
    ];
    let large = [28.0, 32.0, 40.0, 48.0, 64.0];
    for (column, sizes) in [&small[..], &large[..]].into_iter().enumerate() {
        let mut top = 2.0;
        for (index, size) in sizes.iter().enumerate() {
            let color = Color::srgba(
                1.0 - index as f32 * 0.05,
                0.6 + (index % 3) as f32 * 0.2,
                0.4 + (index % 5) as f32 * 0.15,
                if index % 4 == 1 { 0.5 } else { 1.0 },
            );
            let mut text = world.spawn((
                Text::new(format!("{size} {PANGRAM}")),
                TextFont {
                    font: kit.font(index + column).into(),
                    font_size: FontSize::Px(*size),
                    ..default()
                },
                TextColor(color),
                TextLayout::no_wrap(),
                // Not every text begins on a whole pixel.
                at(4.0 + column as f32 * 300.0 + index as f32 * 0.3, top),
                ChildOf(root),
            ));
            if index % 3 == 0 {
                text.insert(Rewritten);
            }
            top += size * 1.2 + 1.0;
        }
    }

    // Two weights of a variable face.
    for (index, weight) in [300, 800].into_iter().enumerate() {
        world.spawn((
            Text::new(format!("Weight {weight}: {PANGRAM}")),
            TextFont {
                font: kit.variable.clone().into(),
                font_size: FontSize::Px(15.0 + index as f32 * 6.0),
                weight: FontWeight(weight),
                ..default()
            },
            TextLayout::no_wrap(),
            at(4.0, 222.0 + index as f32 * 20.0),
            ChildOf(root),
        ));
    }

    // Shadows.
    world.spawn((
        Text::new("Shadowed text"),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(26.0),
            ..default()
        },
        TextColor(Color::srgba(1.0, 0.9, 0.3, 0.9)),
        TextShadow {
            offset: Vec2::new(2.5, 2.0),
            color: Color::srgba(0.0, 0.0, 0.0, 0.7),
        },
        Rewritten,
        at(4.0, 268.0),
        ChildOf(root),
    ));

    // A text cut by its parent on both axes.
    let clip = world
        .spawn((
            Node {
                overflow: Overflow::clip(),
                ..sized(4.5, 302.0, 118.0, 27.5)
            },
            BackgroundColor(Color::srgb(0.2, 0.1, 0.3)),
            ChildOf(root),
        ))
        .id();
    world.spawn((
        Text::new("Clipped text that is too long\nand a second line of it"),
        TextFont {
            font: kit.mono.clone().into(),
            font_size: FontSize::Px(17.0),
            ..default()
        },
        TextLayout::no_wrap(),
        at(-6.0, -4.0),
        ChildOf(clip),
    ));

    // A node turned and stretched, its text with it.
    let turned = world
        .spawn((
            sized(170.0, 300.0, 120.0, 30.0),
            BackgroundColor(Color::srgba(0.1, 0.5, 0.4, 0.6)),
            UiTransform {
                rotation: Rot2::radians(0.35),
                scale: Vec2::new(1.3, 0.9),
                ..default()
            },
            ChildOf(root),
        ))
        .id();
    world.spawn((
        Text::new("Turned 42"),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(19.0),
            ..default()
        },
        TextShadow::default(),
        ChildOf(turned),
    ));

    // No smoothing.
    world.spawn((
        Text::new("No smoothing 0123"),
        TextFont {
            font: kit.mono.clone().into(),
            font_size: FontSize::Px(16.0),
            font_smoothing: FontSmoothing::None,
            ..default()
        },
        at(4.0, 336.0),
        ChildOf(root),
    ));

    // A text that grows by a few glyphs a frame.
    world.spawn((
        Text::new("Trickle "),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(13.0),
            ..default()
        },
        Trickled,
        at(330.0, 250.0),
        ChildOf(root),
    ));

    // Spans of their own colour, face and size, and decorations.
    let spans = world
        .spawn((
            Text::new("Spans: "),
            TextFont {
                font: kit.sans.clone().into(),
                font_size: FontSize::Px(14.0),
                ..default()
            },
            at(4.0, 358.0),
            ChildOf(root),
        ))
        .id();
    world.spawn((
        TextSpan::new("red "),
        TextColor(Color::srgba(1.0, 0.2, 0.2, 0.8)),
        TextFont {
            font: kit.mono.clone().into(),
            font_size: FontSize::Px(18.0),
            ..default()
        },
        Underline,
        ChildOf(spans),
    ));
    world.spawn((
        TextSpan::new("struck"),
        TextColor(Color::srgb(0.4, 0.8, 1.0)),
        TextBackgroundColor(Color::srgba(1.0, 1.0, 1.0, 0.15)),
        Strikethrough,
        ChildOf(spans),
    ));

    // A text that can be edited (nothing edits it).
    world.spawn((
        EditableText::new("Editable 3.14"),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(15.0),
            ..default()
        },
        BackgroundColor(Color::srgb(0.15, 0.15, 0.2)),
        sized(180.0, 356.0, 130.0, 22.0),
        ChildOf(root),
    ));

    if let Some(emoji) = &kit.emoji {
        world.spawn((
            Text::new("\u{1F600}\u{1F680}\u{2764}\u{1F308} colour"),
            TextFont {
                font: FontSource::List(vec![emoji.clone().into(), kit.sans.clone().into()]),
                font_size: FontSize::Px(30.0),
                ..default()
            },
            TextColor(Color::srgba(0.3, 1.0, 0.5, 0.8)),
            at(300.0, 196.0),
            ChildOf(root),
        ));
    }
}

/// Texts of every face and size the scenes use, far outside the picture and
/// written with other letters first: they take the first places in the font
/// atlases, a share of a 512 by 512 texture for each face and size that the
/// seed sets, so the scene's glyphs lie elsewhere (and somewhere else for
/// another seed).
fn prefill(world: &mut World, kit: &Kit, scale: f32, seed: u64) {
    let root = world
        .spawn((
            Node {
                width: percent(100),
                height: percent(100),
                ..default()
            },
            UiTargetCamera(kit.cameras[0]),
        ))
        .id();
    // Letters the scenes do not use, then the ones they do: Latin with marks,
    // Greek and Cyrillic.
    let mut letters: Vec<char> = (0x100u32..0x180)
        .chain(0x391..0x3CA)
        .chain(0x410..0x450)
        .chain(0xC0..0x100)
        .chain(0x21..0x7F)
        .filter_map(char::from_u32)
        .collect();
    letters.rotate_left((seed as usize * 37) % 200);
    let sizes = [
        7.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0,
        23.0, 24.0, 26.0, 28.0, 30.0, 32.0, 36.0, 40.0, 44.0, 48.0, 56.0, 60.0, 64.0, 72.0, 90.0,
        96.0,
    ];
    for size in sizes {
        // A glyph takes about a third of the square of its size.
        let pixels = size * scale;
        let share = 0.2 + (seed % 7) as f32 * 0.13;
        let count = ((share * 660_000.0 / (pixels * pixels)) as usize).clamp(4, letters.len());
        let text: String = letters[..count].iter().collect();
        for font in [
            kit.sans.clone(),
            kit.mono.clone(),
            kit.variable.clone(),
            Handle::default(),
        ] {
            for font_smoothing in [FontSmoothing::AntiAliased, FontSmoothing::None] {
                for hinting in [FontHinting::Enabled, FontHinting::Disabled] {
                    world.spawn((
                        Text::new(text.clone()),
                        TextFont {
                            font: font.clone().into(),
                            font_size: FontSize::Px(size),
                            font_smoothing,
                            ..default()
                        },
                        hinting,
                        TextLayout::no_wrap(),
                        at(-9000.0, -9000.0),
                        ChildOf(root),
                    ));
                }
            }
        }
    }
}

/// One face at one size, wherever text is drawn: so that a build that puts
/// the glyphs in the same places in a texture of the same size must give the
/// same picture to the byte.
fn scene_one(world: &mut World, kit: &Kit) {
    let font = TextFont {
        font: kit.sans.clone().into(),
        font_size: FontSize::Px(18.0),
        ..default()
    };
    let root = world
        .spawn((
            Node {
                width: percent(100),
                height: percent(100),
                ..default()
            },
            UiTargetCamera(kit.cameras[0]),
        ))
        .id();
    for index in 0..8 {
        let mut text = world.spawn((
            Text::new(format!("{index} {PANGRAM}")),
            font.clone(),
            TextColor(Color::srgba(
                1.0 - index as f32 * 0.1,
                0.5 + index as f32 * 0.06,
                0.3 + (index % 3) as f32 * 0.3,
                if index % 2 == 0 { 1.0 } else { 0.5 },
            )),
            TextLayout::no_wrap(),
            at(3.0 + index as f32 * 7.3, 2.0 + index as f32 * 23.0),
            ChildOf(root),
        ));
        if index % 3 == 1 {
            text.insert(TextShadow {
                offset: Vec2::new(1.5, 2.0),
                color: Color::srgba(0.0, 0.0, 0.0, 0.7),
            });
        }
        if index % 4 == 0 {
            text.insert(Rewritten);
        }
    }
    let clip = world
        .spawn((
            Node {
                overflow: Overflow::clip(),
                ..sized(4.5, 200.0, 118.0, 27.5)
            },
            BackgroundColor(Color::srgb(0.2, 0.1, 0.3)),
            ChildOf(root),
        ))
        .id();
    world.spawn((
        Text::new("Clipped text that is too long\nand a second line of it"),
        font.clone(),
        TextLayout::no_wrap(),
        at(-6.0, -4.0),
        ChildOf(clip),
    ));
    let turned = world
        .spawn((
            sized(170.0, 200.0, 120.0, 30.0),
            BackgroundColor(Color::srgba(0.1, 0.5, 0.4, 0.6)),
            UiTransform {
                rotation: Rot2::radians(0.35),
                scale: Vec2::new(1.3, 0.9),
                ..default()
            },
            ChildOf(root),
        ))
        .id();
    world.spawn((
        Text::new("Turned 42"),
        font.clone(),
        TextShadow::default(),
        ChildOf(turned),
    ));
    world.spawn((
        Text::new("Trickle "),
        font.clone(),
        Trickled,
        at(330.0, 250.0),
        ChildOf(root),
    ));
    // The same face and size in `Text2d`, which the sprite renderer draws.
    world.spawn((
        Text2d::new("Text2d 0123 quartz"),
        font.clone(),
        TextColor(Color::srgba(0.9, 0.8, 1.0, 0.8)),
        Text2dShadow::default(),
        // Hinted, as the UI's text is: the same glyphs, not a second set.
        FontHinting::Enabled,
        Transform::from_xyz(-60.0, -70.0, 1.0),
    ));
    world.spawn((
        Text2d::new("Turned vow"),
        font,
        FontHinting::Enabled,
        Transform::from_xyz(100.3, -110.0, 2.0)
            .with_rotation(Quat::from_rotation_z(-0.2))
            .with_scale(Vec3::new(1.2, 0.9, 1.0)),
    ));
}

fn scene_text2d(world: &mut World, kit: &Kit, half_pixel: bool) {
    // Sprites the texts lie over and under.
    for index in 0..4 {
        world.spawn((
            Sprite {
                image: kit.images[index].clone(),
                custom_size: Some(Vec2::new(150.0, 90.0)),
                color: Color::srgba(1.0, 1.0, 1.0, 0.7),
                ..default()
            },
            Transform::from_xyz(-220.0 + index as f32 * 150.0, 20.0, index as f32 * 2.0),
        ));
    }
    let sizes = [9.0, 12.0, 14.0, 18.0, 24.0, 32.0, 48.0];
    for (index, size) in sizes.into_iter().enumerate() {
        let mut text = world.spawn((
            Text2d::new(format!("{size} {PANGRAM}")),
            TextFont {
                font: kit.font(index).into(),
                font_size: FontSize::Px(size),
                ..default()
            },
            TextColor(Color::srgba(
                0.5 + index as f32 * 0.07,
                1.0 - index as f32 * 0.1,
                0.9,
                if index % 2 == 0 { 1.0 } else { 0.55 },
            )),
            Transform::from_xyz(
                -40.0 + index as f32 * 3.3,
                170.0 - index as f32 * 34.0,
                1.0 + index as f32,
            ),
        ));
        if index % 2 == 0 {
            text.insert(Text2dShadow::default());
        }
        if index % 3 == 0 {
            text.insert(Rewritten);
        }
    }
    world.spawn((
        Text2d::new("Turned and scaled"),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(22.0),
            ..default()
        },
        TextBackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.5)),
        Text2dShadow {
            offset: Vec2::new(3.0, -3.0),
            color: Color::srgba(0.0, 0.0, 0.0, 0.6),
        },
        Transform::from_xyz(-150.0, -120.0, 20.0)
            .with_rotation(Quat::from_rotation_z(0.3))
            .with_scale(Vec3::new(1.4, 0.8, 1.0)),
    ));
    world.spawn((
        Text2d::new("No smoothing 0123"),
        TextFont {
            font: kit.mono.clone().into(),
            font_size: FontSize::Px(16.0),
            font_smoothing: FontSmoothing::None,
            ..default()
        },
        // Nearest sampling: on the pixel grid a pixel is the middle of a
        // texel, and half a pixel off it a pixel is the line between two.
        Anchor::TOP_LEFT,
        Transform::from_xyz(if half_pixel { 140.5 } else { 140.0 }, -150.0, 21.0),
    ));
    world.spawn((
        Text2d::new("Weight 800"),
        TextFont {
            font: kit.variable.clone().into(),
            font_size: FontSize::Px(28.0),
            weight: FontWeight(800),
            ..default()
        },
        Underline,
        Transform::from_xyz(150.0, -100.0, 22.0),
    ));
    world.spawn((
        Text2d::new("Trickle "),
        TextFont {
            font: kit.sans.clone().into(),
            font_size: FontSize::Px(13.0),
            ..default()
        },
        Trickled,
        Transform::from_xyz(-180.0, 60.0, 24.0),
    ));
    if let Some(emoji) = &kit.emoji {
        world.spawn((
            Text2d::new("\u{1F600}\u{1F680} colour"),
            TextFont {
                font: FontSource::List(vec![emoji.clone().into(), kit.sans.clone().into()]),
                font_size: FontSize::Px(30.0),
                ..default()
            },
            TextColor(Color::srgba(1.0, 0.6, 0.6, 0.8)),
            Transform::from_xyz(-120.0, -60.0, 23.0),
        ));
    }
}

fn scene_overlap(world: &mut World, kit: &Kit, rng: &mut Rng, count: usize) {
    for (index, camera) in kit.cameras.into_iter().enumerate() {
        let root = world
            .spawn((
                Node {
                    width: percent(100),
                    height: percent(100),
                    ..default()
                },
                UiTargetCamera(camera),
            ))
            .id();
        let count = if index == 0 { count } else { count / 4 };
        for _ in 0..count {
            scatter(world, kit, rng, root, AREA, 0);
        }
    }
}

/// Spawns one random thing beneath `parent`, somewhere in `area` and partly out of it.
fn scatter(world: &mut World, kit: &Kit, rng: &mut Rng, parent: Entity, area: Vec2, depth: usize) {
    let size = Vec2::new(rng.range(8.0, 150.0), rng.range(8.0, 110.0));
    let position = Vec2::new(
        rng.range(-20.0, area.x - 10.0),
        rng.range(-20.0, area.y - 10.0),
    );
    let mut node = sized(position.x, position.y, size.x, size.y);
    let kind = rng.pick(if depth < 2 { 12 } else { 11 });
    if kind < 3 || kind == 10 {
        // A rectangle, with a border and round corners more often than not.
        if rng.pick(3) > 0 {
            node.border = UiRect::all(px(rng.range(1.0, 6.0)));
            node.border_radius = BorderRadius::all(px(rng.range(0.0, 20.0)));
        }
    }
    let entity = world.spawn((node, ChildOf(parent))).id();
    let mut entity = world.entity_mut(entity);
    match kind {
        0..=2 => {
            entity.insert((BackgroundColor(rng.color()), BorderColor::all(rng.color())));
        }
        3 | 4 => {
            let size = [9.0, 12.0, 14.0, 20.0, 28.0][rng.pick(5)];
            entity.insert((
                Text::new(
                    ["Shields 87%", "Orbit 12.5 km", "JUMP", "Fuel low", "0:42"][rng.pick(5)],
                ),
                TextFont {
                    font: kit.font(rng.pick(3)).into(),
                    font_size: FontSize::Px(size),
                    ..default()
                },
                TextColor(rng.color()),
                Node {
                    width: auto(),
                    height: auto(),
                    ..at(position.x, position.y)
                },
            ));
            if rng.pick(3) == 0 {
                entity.insert(TextShadow {
                    offset: Vec2::splat(1.5),
                    color: Color::srgba(0.0, 0.0, 0.0, 0.6),
                });
            }
        }
        5 => {
            entity.insert(ImageNode {
                image: kit.images[rng.pick(kit.images.len())].clone(),
                color: rng.color(),
                ..default()
            });
        }
        6 => {
            let stops = vec![rng.color().into(), rng.color().into(), rng.color().into()];
            let gradient = match rng.pick(3) {
                0 => BackgroundGradient::from(LinearGradient {
                    angle: rng.range(0.0, 6.0),
                    stops,
                    ..default()
                }),
                1 => BackgroundGradient::from(RadialGradient { stops, ..default() }),
                _ => BackgroundGradient::from(ConicGradient {
                    stops: stops
                        .into_iter()
                        .map(|stop: ColorStop| AngularColorStop::auto(stop.color))
                        .collect(),
                    ..default()
                }),
            };
            entity.insert(gradient);
            if rng.pick(2) == 0 {
                entity.insert(BorderGradient::from(LinearGradient {
                    angle: 1.0,
                    stops: vec![rng.color().into(), rng.color().into()],
                    ..default()
                }));
                let mut node = entity.get_mut::<Node>().unwrap();
                node.border = UiRect::all(px(4.0));
                node.border_radius = BorderRadius::all(px(9.0));
            }
        }
        7 => {
            entity.insert((
                BackgroundColor(rng.color()),
                BoxShadow(vec![ShadowStyle {
                    color: Color::srgba(0.0, 0.0, 0.0, 0.6),
                    x_offset: px(3.0),
                    y_offset: px(4.0),
                    spread_radius: px(rng.range(0.0, 4.0)),
                    blur_radius: px(rng.range(0.0, 9.0)),
                }]),
            ));
            entity.get_mut::<Node>().unwrap().border_radius = BorderRadius::all(px(6.0));
        }
        8 => {
            entity.insert(ImageNode {
                image: kit.frame.clone(),
                color: rng.color(),
                image_mode: NodeImageMode::Sliced(TextureSlicer {
                    border: BorderRect::all(7.0),
                    ..default()
                }),
                ..default()
            });
        }
        9 => {
            entity.insert(MaterialNode(kit.rings[rng.pick(kit.rings.len())].clone()));
        }
        10 => {
            entity.insert((
                BackgroundColor(rng.color()),
                BorderColor::all(rng.color()),
                UiTransform {
                    rotation: Rot2::radians(rng.range(-1.2, 1.2)),
                    scale: Vec2::new(rng.range(0.7, 1.4), rng.range(0.7, 1.4)),
                    ..default()
                },
            ));
        }
        _ => {
            // A parent that cuts its children.
            entity.insert(BackgroundColor(rng.color()));
            entity.get_mut::<Node>().unwrap().overflow = Overflow::clip();
            let id = entity.id();
            for _ in 0..3 + rng.pick(5) {
                scatter(world, kit, rng, id, size * 1.4, depth + 1);
            }
            entity = world.entity_mut(id);
        }
    }
    if rng.pick(6) == 0 {
        entity.insert(ZIndex(rng.pick(7) as i32 - 3));
    }
    if rng.pick(25) == 0 {
        entity.insert(GlobalZIndex(rng.pick(5) as i32 - 2));
    }
    if rng.pick(12) == 0 {
        entity.insert(Outline {
            width: px(2.0),
            offset: px(1.0),
            color: rng.color(),
        });
    }
    if rng.pick(9) == 0 {
        entity.insert(Moved);
    }
}

fn scene_hud(world: &mut World, kit: &Kit) {
    let root = world
        .spawn((
            Node {
                width: percent(100),
                height: percent(100),
                ..default()
            },
            UiTargetCamera(kit.cameras[0]),
        ))
        .id();
    for index in 0..12 {
        let (column, row) = (index % 4, index / 4);
        let panel = world
            .spawn((
                Node {
                    border: UiRect::all(px(2.0)),
                    border_radius: BorderRadius::all(px(6.0)),
                    ..sized(
                        8.0 + column as f32 * 156.0,
                        8.0 + row as f32 * 122.0,
                        148.0,
                        112.0,
                    )
                },
                BackgroundColor(Color::srgba(0.05, 0.1, 0.18, 0.75)),
                BorderColor::all(Color::srgba(0.2, 0.8, 1.0, 0.9)),
                ChildOf(root),
            ))
            .id();
        world.spawn((
            Text::new(["SHIELD", "HULL", "ENERGY", "ORBIT"][index % 4]),
            TextFont {
                font: kit.sans.clone().into(),
                font_size: FontSize::Px(14.0),
                ..default()
            },
            TextColor(Color::srgb(0.6, 0.85, 1.0)),
            at(8.0, 6.0),
            ChildOf(panel),
        ));
        let mut value = world.spawn((
            Text::new(format!("{}%", 37 + index * 5)),
            TextFont {
                font: kit.mono.clone().into(),
                font_size: FontSize::Px(20.0),
                ..default()
            },
            at(8.0, 28.0),
            ChildOf(panel),
        ));
        if index % 2 == 0 {
            value.insert(Rewritten);
        }
        world.spawn((
            ImageNode::from_atlas_image(
                kit.sheet.clone(),
                TextureAtlas {
                    layout: kit.sheet_layout.clone(),
                    index: index % 4,
                },
            ),
            sized(108.0, 8.0, 28.0, 28.0),
            ChildOf(panel),
        ));
        let bar = world
            .spawn((
                sized(8.0, 84.0, 128.0, 10.0),
                BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
                ChildOf(panel),
            ))
            .id();
        let mut fill = world.spawn((
            Node {
                width: percent(30.0 + index as f32 * 5.0),
                height: percent(100),
                ..default()
            },
            ChildOf(bar),
        ));
        if index % 4 == 3 {
            fill.insert(BackgroundGradient::from(LinearGradient {
                angle: 1.5708,
                stops: vec![
                    Color::srgb(0.1, 0.8, 0.3).into(),
                    Color::srgb(0.9, 0.9, 0.1).into(),
                ],
                ..default()
            }));
        } else {
            fill.insert(BackgroundColor(Color::srgb(0.1, 0.8, 0.3)));
        }
        if index == 5 {
            world.spawn((
                sized(84.0, 40.0, 40.0, 40.0),
                MaterialNode(kit.rings[0].clone()),
                Moved,
                ChildOf(panel),
            ));
        }
    }
}

/// The second step: texts are rewritten with glyphs no text had, texts of new
/// sizes arrive, and some nodes move and change colour and order.
fn change(world: &mut World, kit: &Kit, args: &Args, rng: &mut Rng) {
    let mut texts = world.query_filtered::<&mut Text, With<Rewritten>>();
    for mut text in texts.iter_mut(world) {
        text.0 = format!("Чж {} \u{00C5}\u{00E9}\u{00F1}\u{00DF}?", text.0);
    }
    let mut texts = world.query_filtered::<&mut Text2d, With<Rewritten>>();
    for mut text in texts.iter_mut(world) {
        text.0 = format!("Чж {} \u{00C5}\u{00E9}\u{00F1}\u{00DF}?", text.0);
    }
    let mut moved =
        world.query_filtered::<(&mut Node, Option<&mut BackgroundColor>), With<Moved>>();
    for (mut node, color) in moved.iter_mut(world) {
        if let Val::Px(left) = node.left {
            node.left = px(left + 13.5);
        }
        if let Some(mut color) = color {
            color.0 = rng.color();
        }
    }
    let mut ordered = world.query::<&mut ZIndex>();
    for mut z_index in ordered.iter_mut(world) {
        if rng.pick(2) == 0 {
            z_index.0 = -z_index.0;
        }
    }
    match args.scene.as_str() {
        "text" => {
            let root = world
                .spawn((
                    Node {
                        width: percent(100),
                        height: percent(100),
                        ..default()
                    },
                    UiTargetCamera(kit.cameras[0]),
                ))
                .id();
            // New sizes, enough of them that the atlases must find room.
            let sizes = [
                15.0, 17.0, 19.0, 21.0, 23.0, 26.0, 30.0, 36.0, 44.0, 56.0, 72.0, 96.0,
            ];
            let mut top = 4.0;
            for (index, size) in sizes.into_iter().enumerate() {
                world.spawn((
                    Text::new(format!(
                        "{size} Grumpy wizards \u{00AB}make\u{00BB} toxic brew, \u{2116} 7&8 @#%"
                    )),
                    TextFont {
                        font: kit.font(index).into(),
                        font_size: FontSize::Px(size),
                        ..default()
                    },
                    TextColor(Color::srgba(0.9, 0.95, 1.0, 0.45)),
                    TextLayout::no_wrap(),
                    at(340.0 - index as f32 * 20.0, top),
                    ChildOf(root),
                ));
                top += size * 0.8;
            }
        }
        "text2d" => {
            for (index, size) in [16.0, 20.0, 36.0, 60.0, 90.0].into_iter().enumerate() {
                world.spawn((
                    Text2d::new(format!("{size} Grumpy wizards \u{00AB}make\u{00BB} @#%")),
                    TextFont {
                        font: kit.font(index + 1).into(),
                        font_size: FontSize::Px(size),
                        ..default()
                    },
                    TextColor(Color::srgba(1.0, 1.0, 0.8, 0.5)),
                    Transform::from_xyz(60.0, 150.0 - index as f32 * 60.0, 30.0 + index as f32),
                ));
            }
        }
        _ => {}
    }
}

// The layout set is named so that the example fails to build, not to run, if
// the UI's schedule is renamed.
const _: UiSystems = UiSystems::Layout;
