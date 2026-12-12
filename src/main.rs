#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use eframe::egui::{self, Color32, FontId, Sense, Stroke, Vec2};
use rdev::{Button, EventType, Key};
use serde::{Deserialize, Serialize};

const SETTINGS_KEY: &str = "keyrific-settings";
const OVERLAY_ID: &str = "keyrific-overlay";

/// How long a released keycap keeps glowing on the full keyboard view.
const FLASH_FOR: Duration = Duration::from_millis(800);
/// A key that has not repeated / changed for this long is treated as released
/// (protects against a missed release event leaving a keycap stuck lit).
const STUCK_KEY_FOR: Duration = Duration::from_secs(8);
const STATS_WINDOW: Duration = Duration::from_secs(60);

fn default_fade_ms() -> u32 {
    1_400
}
fn default_max_recent() -> usize {
    14
}
fn default_scale() -> f32 {
    1.0
}
fn default_background_opacity() -> f32 {
    0.55
}

// ---------------------------------------------------------------------------
// Settings (persisted)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
enum ViewMode {
    /// A full on-screen keyboard, recent-keys strip on top, mouse below it.
    FullKeyboard,
    /// The original strip: recent keys, mouse in its own column on the right.
    Compact,
    /// Recent keys only, no mouse drawing.
    KeysOnly,
}

impl Default for ViewMode {
    fn default() -> Self {
        ViewMode::FullKeyboard
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
enum KeyboardLayout {
    /// Function row + navigation cluster + numpad.
    Full,
    /// Function row + navigation cluster, no numpad (tenkeyless).
    Tkl,
}

impl Default for KeyboardLayout {
    fn default() -> Self {
        KeyboardLayout::Full
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Settings {
    pressed_color: [u8; 3],
    idle_color: [u8; 3],
    overlay_visible: bool,
    overlay_position: Option<[f32; 2]>,
    view_mode: ViewMode,
    keyboard_layout: KeyboardLayout,
    show_mouse: bool,
    show_stats: bool,
    show_background: bool,
    background_opacity: f32,
    scale: f32,
    fade_ms: u32,
    max_recent: usize,
    show_mouse_pos: bool,
    hotkey_enabled: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pressed_color: [70, 205, 255],
            idle_color: [135, 150, 172],
            overlay_visible: true,
            overlay_position: None,
            view_mode: ViewMode::FullKeyboard,
            keyboard_layout: KeyboardLayout::Full,
            show_mouse: true,
            show_stats: true,
            show_background: true,
            background_opacity: default_background_opacity(),
            scale: default_scale(),
            fade_ms: default_fade_ms(),
            max_recent: default_max_recent(),
            show_mouse_pos: false,
            hotkey_enabled: true,
        }
    }
}

impl Settings {
    fn sanitize(&mut self) {
        self.scale = self.scale.clamp(0.8, 1.5);
        self.fade_ms = self.fade_ms.clamp(300, 4_000);
        self.max_recent = self.max_recent.clamp(4, 30);
        self.background_opacity = self.background_opacity.clamp(0.0, 0.9);
        if let Some(pos) = &mut self.overlay_position {
            if !pos[0].is_finite() {
                pos[0] = 8.0;
            }
            if !pos[1].is_finite() {
                pos[1] = 28.0;
            }
        }
    }
}

/// Display-relevant slice of the settings, handed to the input listener and
/// the overlay renderer through the shared runtime state.
#[derive(Clone)]
struct OverlayConfig {
    pressed_color: [u8; 3],
    idle_color: [u8; 3],
    view_mode: ViewMode,
    keyboard_layout: KeyboardLayout,
    show_mouse: bool,
    show_stats: bool,
    show_background: bool,
    background_opacity: f32,
    scale: f32,
    fade_ms: u32,
    max_recent: usize,
    show_mouse_pos: bool,
}

impl OverlayConfig {
    fn fade(&self) -> Duration {
        Duration::from_millis(self.fade_ms as u64)
    }
}

impl From<&Settings> for OverlayConfig {
    fn from(s: &Settings) -> Self {
        Self {
            pressed_color: s.pressed_color,
            idle_color: s.idle_color,
            view_mode: s.view_mode,
            keyboard_layout: s.keyboard_layout,
            show_mouse: s.show_mouse,
            show_stats: s.show_stats,
            show_background: s.show_background,
            background_opacity: s.background_opacity,
            scale: s.scale,
            fade_ms: s.fade_ms,
            max_recent: s.max_recent,
            show_mouse_pos: s.show_mouse_pos,
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime state (shared between listener thread, settings and overlay)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct VisualKey {
    id: String,
    label: String,
    pressed: bool,
    last_change: Instant,
}

struct RuntimeState {
    config: OverlayConfig,
    /// Recently pressed keys, oldest first / most recent last.
    keys: Vec<VisualKey>,
    /// Physical keys currently held: id -> last press/repeat time.
    held: HashMap<String, Instant>,
    /// Physical keys released recently, for the fade-out glow.
    released_flash: HashMap<String, Instant>,
    mouse_buttons: [bool; 5],
    // Session-only statistics (never persisted: keystrokes are not saved).
    key_presses: u64,
    click_counts: [u64; 5],
    key_times: VecDeque<Instant>,
    click_times: VecDeque<Instant>,
    wheel_net: i64,
    wheel_total: u64,
    /// (vertical sign, horizontal sign, time) of the last wheel event.
    wheel_last: Option<(i32, i32, Instant)>,
    mouse_pos: (f64, f64),
    mouse_pos_seen: bool,
    last_combo: String,
    started_at: Instant,
    overlay_closed: bool,
    listener_running: bool,
    toggle_requested: bool,
}

impl RuntimeState {
    fn new(settings: &Settings) -> Self {
        Self {
            config: OverlayConfig::from(settings),
            keys: Vec::new(),
            held: HashMap::new(),
            released_flash: HashMap::new(),
            mouse_buttons: [false; 5],
            key_presses: 0,
            click_counts: [0; 5],
            key_times: VecDeque::new(),
            click_times: VecDeque::new(),
            wheel_net: 0,
            wheel_total: 0,
            wheel_last: None,
            mouse_pos: (0.0, 0.0),
            mouse_pos_seen: false,
            last_combo: String::new(),
            started_at: Instant::now(),
            overlay_closed: false,
            listener_running: true,
            toggle_requested: false,
        }
    }

    /// Drop stuck keys, expired flashes and out-of-window stat timestamps.
    fn sweep(&mut self, now: Instant) {
        let stuck: Vec<String> = self
            .held
            .iter()
            .filter(|(_, seen)| now.duration_since(**seen) > STUCK_KEY_FOR)
            .map(|(id, _)| id.clone())
            .collect();
        for id in stuck {
            self.held.remove(&id);
            self.released_flash.insert(id.clone(), now);
            if let Some(key) = self.keys.iter_mut().find(|k| &k.id == &id) {
                key.pressed = false;
                key.last_change = now;
            }
        }
        self.released_flash
            .retain(|_, at| now.duration_since(*at) < FLASH_FOR);
        while self
            .key_times
            .front()
            .is_some_and(|t| now.duration_since(*t) > STATS_WINDOW)
        {
            self.key_times.pop_front();
        }
        while self
            .click_times
            .front()
            .is_some_and(|t| now.duration_since(*t) > STATS_WINDOW)
        {
            self.click_times.pop_front();
        }
    }

    fn snapshot(&mut self) -> OverlaySnapshot {
        let now = Instant::now();
        self.sweep(now);
        let fade = self.config.fade();
        self.keys
            .retain(|k| k.pressed || now.duration_since(k.last_change) < fade);
        OverlaySnapshot {
            config: self.config.clone(),
            keys: self.keys.clone(),
            held: self.held.keys().cloned().collect(),
            released_flash: self.released_flash.clone(),
            mouse_buttons: self.mouse_buttons,
            click_counts: self.click_counts,
            key_presses: self.key_presses,
            keys_per_min: self.key_times.len() as u64,
            clicks_per_min: self.click_times.len() as u64,
            wheel_net: self.wheel_net,
            wheel_total: self.wheel_total,
            wheel_last: self.wheel_last,
            mouse_pos: self.mouse_pos,
            mouse_pos_seen: self.mouse_pos_seen,
            last_combo: self.last_combo.clone(),
            uptime_secs: now.duration_since(self.started_at).as_secs(),
        }
    }

    fn reset_stats(&mut self) {
        self.key_presses = 0;
        self.click_counts = [0; 5];
        self.key_times.clear();
        self.click_times.clear();
        self.wheel_net = 0;
        self.wheel_total = 0;
        self.wheel_last = None;
        self.last_combo.clear();
        self.started_at = Instant::now();
    }
}

#[derive(Clone)]
struct OverlaySnapshot {
    config: OverlayConfig,
    keys: Vec<VisualKey>,
    held: HashSet<String>,
    released_flash: HashMap<String, Instant>,
    mouse_buttons: [bool; 5],
    click_counts: [u64; 5],
    key_presses: u64,
    keys_per_min: u64,
    clicks_per_min: u64,
    wheel_net: i64,
    wheel_total: u64,
    wheel_last: Option<(i32, i32, Instant)>,
    mouse_pos: (f64, f64),
    mouse_pos_seen: bool,
    last_combo: String,
    uptime_secs: u64,
}

impl OverlaySnapshot {
    fn clicks_total(&self) -> u64 {
        self.click_counts.iter().sum()
    }

    fn stats_line(&self) -> String {
        format!(
            "{} keys · {} clicks · wheel {} · {}/min keys · {}",
            self.key_presses,
            self.clicks_total(),
            self.wheel_net,
            self.keys_per_min,
            format_uptime(self.uptime_secs),
        )
    }
}

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// Flags read by the hot input thread; kept out of the mutex so mouse-move
/// events stay cheap when position tracking is off.
struct InputFlags {
    track_mouse_move: AtomicBool,
    hotkey_enabled: AtomicBool,
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

struct KeyrificApp {
    settings: Settings,
    state: Arc<Mutex<RuntimeState>>,
    flags: Arc<InputFlags>,
}

impl KeyrificApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut settings: Settings = cc
            .storage
            .and_then(|storage| eframe::get_value(storage, SETTINGS_KEY))
            .unwrap_or_default();
        settings.sanitize();

        let flags = Arc::new(InputFlags {
            track_mouse_move: AtomicBool::new(settings.show_mouse_pos),
            hotkey_enabled: AtomicBool::new(settings.hotkey_enabled),
        });
        let state = Arc::new(Mutex::new(RuntimeState::new(&settings)));
        start_input_listener(state.clone(), flags.clone(), cc.egui_ctx.clone());

        Self {
            settings,
            state,
            flags,
        }
    }

    fn show_settings(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.heading(egui::RichText::new("KEYRIFIC").size(25.0).strong());
        ui.label("A small, transparent display for your keyboard and mouse.");
        ui.add_space(12.0);

        let snap = match self.state.lock() {
            Ok(mut state) => Some(state.snapshot()),
            Err(_) => None,
        };
        let listener_running = snap.is_some();

        ui.horizontal(|ui| {
            let status_color = if listener_running {
                Color32::from_rgb(100, 220, 150)
            } else {
                Color32::from_rgb(255, 115, 115)
            };
            ui.painter().circle_filled(
                ui.cursor().left_top() + egui::vec2(5.0, 10.0),
                4.0,
                status_color,
            );
            ui.add_space(14.0);
            ui.label(if listener_running {
                "Listening for keys and mouse buttons"
            } else {
                "Input listener stopped"
            });
        });
        ui.add_space(12.0);

        // --- Display -------------------------------------------------------
        ui.label(egui::RichText::new("DISPLAY").small().strong());
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.settings.overlay_visible,
                "Show the on-screen display",
            );
            if ui.button("Clear displayed keys").clicked() {
                if let Ok(mut state) = self.state.lock() {
                    state.keys.clear();
                    state.held.clear();
                    state.released_flash.clear();
                }
            }
        });
        ui.add_space(4.0);
        ui.radio_value(
            &mut self.settings.view_mode,
            ViewMode::FullKeyboard,
            "Full keyboard + mouse below it",
        );
        ui.radio_value(
            &mut self.settings.view_mode,
            ViewMode::Compact,
            "Compact strip + mouse on the side",
        );
        ui.radio_value(
            &mut self.settings.view_mode,
            ViewMode::KeysOnly,
            "Recent keys only (no mouse)",
        );
        if self.settings.view_mode == ViewMode::FullKeyboard {
            ui.horizontal(|ui| {
                ui.label("Keyboard size:");
                ui.radio_value(
                    &mut self.settings.keyboard_layout,
                    KeyboardLayout::Full,
                    "Full (with numpad)",
                );
                ui.radio_value(
                    &mut self.settings.keyboard_layout,
                    KeyboardLayout::Tkl,
                    "Tenkeyless",
                );
            });
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut self.settings.show_mouse, "Show mouse");
            ui.checkbox(&mut self.settings.show_stats, "Show stats line");
            ui.checkbox(&mut self.settings.show_background, "Panel background");
        });
        ui.horizontal(|ui| {
            ui.checkbox(
                &mut self.settings.show_mouse_pos,
                "Track mouse position (X/Y readout)",
            );
        });
        ui.checkbox(
            &mut self.settings.hotkey_enabled,
            "Hotkey Ctrl+Alt+K toggles the overlay",
        );
        ui.small(
            "In full-keyboard view the mouse sits in its own lane below the \
             keyboard, so it can never cover any keys.",
        );
        ui.add_space(8.0);

        // --- Overlay position ----------------------------------------------
        ui.label(egui::RichText::new("OVERLAY POSITION").small().strong());
        let monitor = ui
            .ctx()
            .input(|input| input.viewport().monitor_size)
            .unwrap_or_else(|| Vec2::new(1920.0, 1080.0));
        let overlay_size = nominal_overlay_size(&OverlayConfig::from(&self.settings));
        let mut position = self
            .settings
            .overlay_position
            .unwrap_or([(monitor.x - overlay_size.x - 22.0).max(8.0), 28.0]);
        let mut moved = false;
        moved |= ui
            .add(
                egui::Slider::new(&mut position[0], 0.0..=(monitor.x - overlay_size.x).max(0.0))
                    .text("Horizontal"),
            )
            .changed();
        moved |= ui
            .add(
                egui::Slider::new(
                    &mut position[1],
                    0.0..=(monitor.y - overlay_size.y).max(0.0),
                )
                .text("Vertical"),
            )
            .changed();
        if moved {
            self.settings.overlay_position = Some(position);
        }
        ui.horizontal(|ui| {
            ui.small("Clicks pass through the transparent overlay.");
            if ui.button("Reset to top-right").clicked() {
                self.settings.overlay_position = None;
            }
        });
        ui.add_space(8.0);

        // --- Size & timing ---------------------------------------------------
        ui.label(egui::RichText::new("SIZE & TIMING").small().strong());
        ui.add(
            egui::Slider::new(&mut self.settings.scale, 0.8..=1.5)
                .text("Overlay scale")
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
        );
        let mut fade_s = self.settings.fade_ms as f32 / 1000.0;
        if ui
            .add(
                egui::Slider::new(&mut fade_s, 0.3..=4.0)
                    .text("Recent-key fade (s)")
                    .custom_formatter(|v, _| format!("{v:.1}s")),
            )
            .changed()
        {
            self.settings.fade_ms = (fade_s * 1000.0).round() as u32;
        }
        ui.add(
            egui::Slider::new(&mut self.settings.max_recent, 4..=30)
                .text("Recent keys to keep"),
        );
        if self.settings.show_background {
            ui.add(
                egui::Slider::new(&mut self.settings.background_opacity, 0.0..=0.9)
                    .text("Background darkness")
                    .custom_formatter(|v, _| format!("{:.0}%", v * 100.0)),
            );
        }
        ui.add_space(8.0);
        ui.separator();
        ui.add_space(6.0);

        // --- Colors ----------------------------------------------------------
        ui.label(egui::RichText::new("OUTLINE COLORS").small().strong());
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.label("Presets:");
            for (name, pressed, idle) in COLOR_THEMES {
                let label = egui::RichText::new(*name)
                    .color(Color32::from_rgb(pressed[0], pressed[1], pressed[2]));
                if ui.button(label).clicked() {
                    self.settings.pressed_color = *pressed;
                    self.settings.idle_color = *idle;
                }
            }
        });
        ui.add_space(6.0);
        ui.columns(2, |columns| {
            color_picker_panel(&mut columns[0], "Pressed", &mut self.settings.pressed_color);
            color_picker_panel(&mut columns[1], "Idle", &mut self.settings.idle_color);
        });
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("Reset colors").clicked() {
                let defaults = Settings::default();
                self.settings.pressed_color = defaults.pressed_color;
                self.settings.idle_color = defaults.idle_color;
            }
        });
        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);

        // --- Session stats ---------------------------------------------------
        ui.label(egui::RichText::new("THIS SESSION").small().strong());
        ui.add_space(4.0);
        if let Some(snap) = &snap {
            ui.label(format!("Key presses: {}", snap.key_presses));
            ui.label(format!(
                "Clicks: L {} · R {} · Middle {} · Side {} / {}",
                snap.click_counts[0],
                snap.click_counts[1],
                snap.click_counts[2],
                snap.click_counts[3],
                snap.click_counts[4],
            ));
            ui.label(format!(
                "Wheel: {} ticks (net {:+})",
                snap.wheel_total, snap.wheel_net
            ));
            ui.label(format!(
                "{}/min keys · {}/min clicks · uptime {}",
                snap.keys_per_min,
                snap.clicks_per_min,
                format_uptime(snap.uptime_secs),
            ));
            if !snap.last_combo.is_empty() {
                ui.label(format!("Last key combo: {}", snap.last_combo));
            }
            if self.settings.show_mouse_pos && snap.mouse_pos_seen {
                ui.label(format!(
                    "Mouse position: {}, {}",
                    snap.mouse_pos.0.round() as i64,
                    snap.mouse_pos.1.round() as i64,
                ));
            }
        } else {
            ui.label("Statistics unavailable (listener stopped).");
        }
        ui.horizontal(|ui| {
            if ui.button("Reset statistics").clicked() {
                if let Ok(mut state) = self.state.lock() {
                    state.reset_stats();
                }
            }
            if let Some(snap) = &snap {
                if ui.button("Copy statistics").clicked() {
                    ui.ctx().copy_text(format_stats_text(snap));
                }
            }
        });
        ui.add_space(10.0);
        ui.separator();
        ui.label(
            egui::RichText::new(
                "The key display is temporary. Key presses are not recorded or saved; \
                 these counters only live while the app runs.",
            )
            .small()
            .color(Color32::from_gray(170)),
        );
    }

    fn show_overlay(&mut self, ctx: &egui::Context) {
        let config = OverlayConfig::from(&self.settings);
        let (desired, current_keys) = match self.state.lock() {
            Ok(mut state) => {
                let snap = state.snapshot();
                (desired_overlay_size(&snap.config, &snap.keys), snap.keys.len())
            }
            Err(_) => (nominal_overlay_size(&config), 0),
        };
        let _ = current_keys;

        let monitor_size = ctx.input(|input| input.viewport().monitor_size);
        let initial_position = self.settings.overlay_position.unwrap_or_else(|| {
            let width = monitor_size.map_or(1_440.0, |size| size.x);
            [(width - desired.x - 22.0).max(8.0), 28.0]
        });
        let clamped = clamp_position(initial_position, desired, monitor_size);

        let builder = egui::ViewportBuilder::default()
            .with_title("Keyrific Overlay")
            .with_position(clamped)
            .with_inner_size([desired.x, desired.y])
            .with_min_inner_size([160.0, 80.0])
            .with_resizable(false)
            .with_decorations(false)
            .with_transparent(true)
            .with_always_on_top()
            .with_mouse_passthrough(true)
            .with_taskbar(false)
            .with_has_shadow(false);

        let state = self.state.clone();
        ctx.show_viewport_deferred(
            egui::ViewportId::from_hash_of(OVERLAY_ID),
            builder,
            move |overlay_ui, _class| show_overlay_ui(overlay_ui, &state),
        );
    }
}

fn clamp_position(pos: [f32; 2], size: Vec2, monitor: Option<Vec2>) -> egui::Pos2 {
    let monitor = monitor.unwrap_or(Vec2::new(1920.0, 1080.0));
    let max_x = (monitor.x - size.x).max(0.0);
    let max_y = (monitor.y - size.y).max(0.0);
    egui::pos2(pos[0].clamp(0.0, max_x), pos[1].clamp(0.0, max_y))
}

impl eframe::App for KeyrificApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Push current settings to the shared state / listener flags and
        // honor a toggle hotkey request coming from the listener thread.
        self.flags
            .track_mouse_move
            .store(self.settings.show_mouse_pos, Ordering::Relaxed);
        self.flags
            .hotkey_enabled
            .store(self.settings.hotkey_enabled, Ordering::Relaxed);
        if let Ok(mut state) = self.state.lock() {
            if state.toggle_requested {
                state.toggle_requested = false;
                self.settings.overlay_visible = !self.settings.overlay_visible;
            }
            if state.overlay_closed {
                self.settings.overlay_visible = false;
                state.overlay_closed = false;
            }
            state.config = OverlayConfig::from(&self.settings);
        }

        egui::Frame::central_panel(ui.style()).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.show_settings(ui));
        });
        if self.settings.overlay_visible {
            self.show_overlay(&ctx);
        }
        ctx.request_repaint_after(Duration::from_millis(100));
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, SETTINGS_KEY, &self.settings);
    }

    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }
}

// ---------------------------------------------------------------------------
// Overlay rendering
// ---------------------------------------------------------------------------

const COLOR_THEMES: &[(&str, [u8; 3], [u8; 3])] = &[
    ("Cyber", [70, 205, 255], [135, 150, 172]),
    ("Magenta", [255, 80, 200], [175, 145, 185]),
    ("Amber", [255, 180, 60], [185, 165, 140]),
    ("Toxic", [120, 255, 120], [145, 185, 150]),
    ("Violet", [170, 120, 255], [155, 145, 185]),
    ("Mono", [240, 240, 240], [140, 140, 140]),
];

fn format_stats_text(snap: &OverlaySnapshot) -> String {
    format!(
        "Keyrific session statistics\n\
         Key presses: {}\n\
         Clicks: L {} · R {} · Middle {} · Side {} / {}\n\
         Wheel ticks: {} (net {:+})\n\
         {}/min keys · {}/min clicks\n\
         Uptime: {}\n\
         Last combo: {}",
        snap.key_presses,
        snap.click_counts[0],
        snap.click_counts[1],
        snap.click_counts[2],
        snap.click_counts[3],
        snap.click_counts[4],
        snap.wheel_total,
        snap.wheel_net,
        snap.keys_per_min,
        snap.clicks_per_min,
        format_uptime(snap.uptime_secs),
        if snap.last_combo.is_empty() {
            "-"
        } else {
            &snap.last_combo
        },
    )
}

fn show_stats_height(config: &OverlayConfig) -> f32 {
    if config.show_stats {
        22.0 * config.scale
    } else {
        0.0
    }
}

/// Width reserved for the mouse when it is shown beside the keys (compact
/// mode only; in full-keyboard mode it gets its own lane below).
fn mouse_column_width(config: &OverlayConfig) -> f32 {
    if config.view_mode == ViewMode::Compact && config.show_mouse {
        122.0 * config.scale
    } else {
        0.0
    }
}

fn chip_width(label: &str, scale: f32) -> f32 {
    ((label.chars().count() as f32 * 8.5 + 20.0) * scale).clamp(42.0 * scale, 112.0 * scale)
}

fn chip_height(scale: f32) -> f32 {
    34.0 * scale
}

/// Split key indices into rows that fit `avail_w`.
fn chip_rows(keys: &[VisualKey], avail_w: f32, scale: f32) -> Vec<Vec<usize>> {
    let gap = 6.0 * scale;
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut row: Vec<usize> = Vec::new();
    let mut x = 0.0;
    for (i, key) in keys.iter().enumerate() {
        let w = chip_width(&key.label, scale);
        if !row.is_empty() && x + w > avail_w {
            rows.push(std::mem::take(&mut row));
            x = 0.0;
        }
        x += w + gap;
        row.push(i);
    }
    if !row.is_empty() {
        rows.push(row);
    }
    rows
}

fn desired_overlay_size(config: &OverlayConfig, keys: &[VisualKey]) -> Vec2 {
    let s = config.scale;
    let pad = 12.0 * s;
    match config.view_mode {
        ViewMode::FullKeyboard => {
            let (kb_w, kb_h) = keyboard_size(config.keyboard_layout, s);
            let width = kb_w + pad * 2.0;
            let rows = chip_rows(keys, width - pad * 2.0, s).len().max(1);
            let mut height = pad; // top padding
            height += 15.0 * s; // "RECENT" label
            height += 4.0 * s;
            height += rows as f32 * (chip_height(s) + 5.0 * s);
            height += 8.0 * s;
            height += kb_h;
            if config.show_mouse {
                height += 10.0 * s + 102.0 * s; // lane below the keyboard
            }
            height += show_stats_height(config);
            height += pad;
            Vec2::new(width, height)
        }
        ViewMode::Compact | ViewMode::KeysOnly => {
            let width = 840.0 * s;
            let keys_w = width - pad * 2.0 - mouse_column_width(config);
            let rows = chip_rows(keys, keys_w.max(1.0), s).len().max(1);
            let mut height = pad;
            height += 15.0 * s;
            height += 4.0 * s;
            height += rows as f32 * (chip_height(s) + 5.0 * s);
            height += show_stats_height(config);
            height += pad;
            Vec2::new(width, height.max(150.0 * s))
        }
    }
}

/// Size used for the position sliders before any keys have been pressed:
/// assumes a full recent-key strip.
fn nominal_overlay_size(config: &OverlayConfig) -> Vec2 {
    let filler: Vec<VisualKey> = (0..config.max_recent)
        .map(|_| VisualKey {
            id: String::new(),
            label: "8888".to_string(),
            pressed: false,
            last_change: Instant::now(),
        })
        .collect();
    desired_overlay_size(config, &filler)
}

fn show_overlay_ui(ui: &mut egui::Ui, state: &Arc<Mutex<RuntimeState>>) {
    let ctx = ui.ctx().clone();
    ctx.request_repaint_after(Duration::from_millis(65));

    let snap = match state.lock() {
        Ok(mut state) => {
            if ctx.input(|input| input.viewport().close_requested()) {
                state.overlay_closed = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
            state.snapshot()
        }
        Err(_) => return,
    };

    let pressed_color = Color32::from_rgb(
        snap.config.pressed_color[0],
        snap.config.pressed_color[1],
        snap.config.pressed_color[2],
    );
    let idle_color = Color32::from_rgb(
        snap.config.idle_color[0],
        snap.config.idle_color[1],
        snap.config.idle_color[2],
    );
    let desired = desired_overlay_size(&snap.config, &snap.keys);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    if (rect.width() - desired.x).abs() > 2.0 || (rect.height() - desired.y).abs() > 2.0 {
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(desired));
    }

    let painter = ui.painter();
    if snap.config.show_background {
        let alpha = (snap.config.background_opacity * 255.0) as u8;
        painter.rect_filled(
            rect.shrink(0.5),
            egui::CornerRadius::same((10.0 * snap.config.scale) as u8),
            Color32::from_rgba_unmultiplied(10, 12, 18, alpha),
        );
        painter.rect_stroke(
            rect.shrink(0.5),
            egui::CornerRadius::same((10.0 * snap.config.scale) as u8),
            Stroke::new(1.0, idle_color.gamma_multiply(0.35)),
            egui::StrokeKind::Inside,
        );
    }

    let inner = rect.shrink(12.0 * snap.config.scale);
    match snap.config.view_mode {
        ViewMode::FullKeyboard => draw_full_overlay(&painter, inner, &snap, pressed_color, idle_color),
        ViewMode::Compact | ViewMode::KeysOnly => {
            draw_compact_overlay(&painter, inner, &snap, pressed_color, idle_color)
        }
    }
}

fn draw_text(
    painter: &egui::Painter,
    pos: egui::Pos2,
    align: egui::Align2,
    text: &str,
    size: f32,
    color: Color32,
) {
    painter.text(pos, align, text, FontId::proportional(size), color);
}

fn draw_recent_chips(
    painter: &egui::Painter,
    origin: egui::Pos2,
    avail_w: f32,
    keys: &[VisualKey],
    now: Instant,
    fade: Duration,
    scale: f32,
    pressed_color: Color32,
    idle_color: Color32,
) -> f32 {
    let s = scale;
    let rows = chip_rows(keys, avail_w.max(1.0), s);
    let rows_to_draw = rows.len().max(1);
    let mut y = origin.y;
    for (r, row) in rows.iter().enumerate() {
        let mut x = origin.x;
        for &idx in row {
            let key = &keys[idx];
            let w = chip_width(&key.label, s);
            let h = chip_height(s);
            let rect = egui::Rect::from_min_size(egui::pos2(x, y), Vec2::new(w, h));
            let alpha = if key.pressed {
                255
            } else {
                let remaining =
                    fade.saturating_sub(now.duration_since(key.last_change)).as_secs_f32()
                        / fade.as_secs_f32().max(0.001);
                (remaining.clamp(0.0, 1.0) * 255.0) as u8
            };
            let base = if key.pressed {
                pressed_color
            } else {
                idle_color
            };
            let outline = Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha);
            if key.pressed {
                painter.rect_filled(
                    rect.shrink(2.0),
                    egui::CornerRadius::same((7.0 * s) as u8),
                    Color32::from_rgba_unmultiplied(
                        pressed_color.r(),
                        pressed_color.g(),
                        pressed_color.b(),
                        (alpha as f32 * 0.20) as u8,
                    ),
                );
            }
            painter.rect_stroke(
                rect.shrink(1.0),
                egui::CornerRadius::same((7.0 * s) as u8),
                Stroke::new(2.0 * s, outline),
                egui::StrokeKind::Inside,
            );
            draw_text(
                painter,
                rect.center(),
                egui::Align2::CENTER_CENTER,
                &key.label,
                13.0 * s,
                Color32::from_rgba_unmultiplied(238, 242, 249, alpha),
            );
            x += w + 6.0 * s;
        }
        let _ = r;
        y += chip_height(s) + 5.0 * s;
    }
    if rows.is_empty() {
        draw_text(
            painter,
            egui::pos2(origin.x, y + chip_height(s) / 2.0),
            egui::Align2::LEFT_CENTER,
            "—",
            13.0 * s,
            idle_color.gamma_multiply(0.6),
        );
        y += chip_height(s) + 5.0 * s;
    }
    let _ = rows_to_draw;
    y - origin.y
}

fn draw_stats_line(
    painter: &egui::Painter,
    area: egui::Rect,
    snap: &OverlaySnapshot,
    idle_color: Color32,
) {
    let s = snap.config.scale;
    let text_color = idle_color.gamma_multiply(0.85);
    let mut left = snap.stats_line();
    if snap.config.show_mouse_pos && snap.mouse_pos_seen {
        left.push_str(&format!(
            " · mouse {}, {}",
            snap.mouse_pos.0.round() as i64,
            snap.mouse_pos.1.round() as i64,
        ));
    }
    draw_text(
        painter,
        egui::pos2(area.left(), area.center().y),
        egui::Align2::LEFT_CENTER,
        &left,
        11.5 * s,
        text_color,
    );
    if !snap.last_combo.is_empty() {
        draw_text(
            painter,
            egui::pos2(area.right(), area.center().y),
            egui::Align2::RIGHT_CENTER,
            &snap.last_combo,
            11.5 * s,
            text_color,
        );
    }
}

fn draw_full_overlay(
    painter: &egui::Painter,
    inner: egui::Rect,
    snap: &OverlaySnapshot,
    pressed_color: Color32,
    idle_color: Color32,
) {
    let s = snap.config.scale;
    let now = Instant::now();
    let mut y = inner.top();

    draw_text(
        painter,
        egui::pos2(inner.left(), y),
        egui::Align2::LEFT_TOP,
        "RECENT",
        10.5 * s,
        idle_color,
    );
    y += 19.0 * s;
    let used = draw_recent_chips(
        painter,
        egui::pos2(inner.left(), y),
        inner.width(),
        &snap.keys,
        now,
        snap.config.fade(),
        s,
        pressed_color,
        idle_color,
    );
    y += used + 8.0 * s;

    // The keyboard occupies its own rows; the mouse lane below starts
    // strictly after the last keyboard row, so overlap is impossible.
    let (kb_w, _) = keyboard_size(snap.config.keyboard_layout, s);
    let kb_x = inner.left() + ((inner.width() - kb_w) / 2.0).max(0.0);
    let kb_h = draw_keyboard(
        painter,
        egui::pos2(kb_x, y),
        snap,
        pressed_color,
        idle_color,
    );
    y += kb_h;

    if snap.config.show_mouse {
        y += 10.0 * s;
        let lane_h = 102.0 * s;
        let mouse_w = 92.0 * s;
        let mouse_x = inner.right() - mouse_w;
        // Info text on the left of the lane.
        let info_x = inner.left();
        let info_w = (mouse_x - info_x - 12.0 * s).max(0.0);
        let mut text_y = y + 8.0 * s;
        let line = |painter: &egui::Painter, y: f32, text: &str| {
            draw_text(
                painter,
                egui::pos2(info_x, y),
                egui::Align2::LEFT_TOP,
                text,
                12.0 * s,
                idle_color.gamma_multiply(0.9),
            );
        };
        if !snap.last_combo.is_empty() {
            line(painter, text_y, &format!("Last combo: {}", snap.last_combo));
            text_y += 17.0 * s;
        }
        if snap.config.show_mouse_pos && snap.mouse_pos_seen {
            line(
                painter,
                text_y,
                &format!(
                    "Mouse: {}, {}",
                    snap.mouse_pos.0.round() as i64,
                    snap.mouse_pos.1.round() as i64,
                ),
            );
            text_y += 17.0 * s;
        }
        line(
            painter,
            text_y,
            &format!(
                "Wheel: {} ticks (net {:+})",
                snap.wheel_total, snap.wheel_net
            ),
        );
        let _ = info_w;
        let mouse_center = egui::pos2(
            mouse_x + mouse_w / 2.0,
            y + lane_h / 2.0,
        );
        draw_mouse(painter, mouse_center, s, snap, pressed_color, idle_color);
        draw_text(
            painter,
            egui::pos2(inner.right(), y + lane_h - 2.0 * s),
            egui::Align2::RIGHT_TOP,
            "MOUSE (below keyboard)",
            9.5 * s,
            idle_color.gamma_multiply(0.7),
        );
        y += lane_h;
    }

    if snap.config.show_stats {
        let stats_rect = egui::Rect::from_min_size(
            egui::pos2(inner.left(), y),
            Vec2::new(inner.width(), 22.0 * s),
        );
        draw_stats_line(painter, stats_rect, snap, idle_color);
    }
}

fn draw_compact_overlay(
    painter: &egui::Painter,
    inner: egui::Rect,
    snap: &OverlaySnapshot,
    pressed_color: Color32,
    idle_color: Color32,
) {
    let s = snap.config.scale;
    let now = Instant::now();
    let mouse_col = mouse_column_width(&snap.config);
    // Keys get a strictly bounded area; the mouse column starts after it.
    let keys_w = inner.width() - mouse_col;
    let keys_area = egui::Rect::from_min_size(
        inner.min,
        Vec2::new(keys_w.max(1.0), inner.height()),
    );

    draw_text(
        painter,
        egui::pos2(keys_area.left(), keys_area.top()),
        egui::Align2::LEFT_TOP,
        "KEYS",
        10.5 * s,
        idle_color,
    );
    let chips_origin = egui::pos2(keys_area.left(), keys_area.top() + 19.0 * s);
    let chips_used = draw_recent_chips(
        painter,
        chips_origin,
        keys_w - 12.0 * s,
        &snap.keys,
        now,
        snap.config.fade(),
        s,
        pressed_color,
        idle_color,
    );

    if mouse_col > 0.0 {
        let divider_x = keys_area.right() + 6.0 * s;
        painter.line_segment(
            [
                egui::pos2(divider_x, inner.top()),
                egui::pos2(divider_x, inner.bottom()),
            ],
            Stroke::new(1.0, idle_color.gamma_multiply(0.35)),
        );
        let col = egui::Rect::from_min_size(
            egui::pos2(divider_x + 6.0 * s, inner.top()),
            Vec2::new(mouse_col - 12.0 * s, inner.height()),
        );
        draw_text(
            painter,
            egui::pos2(col.center().x, col.top()),
            egui::Align2::CENTER_TOP,
            "MOUSE",
            10.5 * s,
            idle_color,
        );
        let mouse_center = egui::pos2(col.center().x, col.top() + 19.0 * s + 52.0 * s);
        draw_mouse(painter, mouse_center, s, snap, pressed_color, idle_color);
    }

    if snap.config.show_stats {
        let stats_y = (chips_origin.y + chips_used).max(inner.bottom() - 22.0 * s);
        let stats_rect = egui::Rect::from_min_size(
            egui::pos2(keys_area.left(), stats_y),
            Vec2::new(keys_w - 12.0 * s, 22.0 * s),
        );
        draw_stats_line(painter, stats_rect, snap, idle_color);
    }
}

// ---------------------------------------------------------------------------
// Full keyboard view
// ---------------------------------------------------------------------------

struct KbKey {
    id: &'static str,
    label: &'static str,
    units: f32,
}

fn k(id: &'static str, label: &'static str, units: f32) -> KbKey {
    KbKey { id, label, units }
}
fn gap(units: f32) -> KbKey {
    KbKey {
        id: "",
        label: "",
        units,
    }
}
fn key1(id: &'static str, label: &'static str) -> KbKey {
    k(id, label, 1.0)
}

fn keyboard_rows(layout: KeyboardLayout) -> Vec<Vec<KbKey>> {
    let numpad = layout == KeyboardLayout::Full;

    // Function row (18 units over main + nav, then blank over the numpad).
    let mut f_row = vec![key1("Escape", "ESC"), gap(0.5)];
    for (id, label) in [
        ("F1", "F1"), ("F2", "F2"), ("F3", "F3"), ("F4", "F4"),
    ] {
        f_row.push(key1(id, label));
    }
    f_row.push(gap(0.5));
    for (id, label) in [
        ("F5", "F5"), ("F6", "F6"), ("F7", "F7"), ("F8", "F8"),
    ] {
        f_row.push(key1(id, label));
    }
    f_row.push(gap(0.5));
    for (id, label) in [
        ("F9", "F9"), ("F10", "F10"), ("F11", "F11"), ("F12", "F12"),
    ] {
        f_row.push(key1(id, label));
    }
    f_row.push(gap(0.5));
    for (id, label) in [
        ("PrintScreen", "PRT"),
        ("ScrollLock", "SCR"),
        ("Pause", "PAU"),
    ] {
        f_row.push(key1(id, label));
    }
    f_row.push(gap(if numpad { 5.0 } else { 0.5 }));

    let nav: [&[(&str, &str)]; 2] = [
        &[("Insert", "INS"), ("Home", "HOME"), ("PageUp", "PGUP")],
        &[("Delete", "DEL"), ("End", "END"), ("PageDown", "PGDN")],
    ];

    let mut rows = vec![f_row];

    // Number row.
    let mut row = vec![key1("BackQuote", "`")];
    for (id, label) in [
        ("Num1", "1"), ("Num2", "2"), ("Num3", "3"), ("Num4", "4"), ("Num5", "5"),
        ("Num6", "6"), ("Num7", "7"), ("Num8", "8"), ("Num9", "9"), ("Num0", "0"),
    ] {
        row.push(key1(id, label));
    }
    row.push(key1("Minus", "-"));
    row.push(key1("Equal", "="));
    row.push(k("Backspace", "BKSP", 2.0));
    row.push(gap(0.5));
    for &(id, label) in nav[0] {
        row.push(key1(id, label));
    }
    if numpad {
        row.push(gap(0.5));
        for (id, label) in [
            ("NumLock", "NUM"),
            ("KpDivide", "/"),
            ("KpMultiply", "*"),
            ("KpMinus", "-"),
        ] {
            row.push(key1(id, label));
        }
    }
    rows.push(row);

    // QWERTY row.
    let mut row = vec![k("Tab", "TAB", 1.5)];
    for (id, label) in [
        ("KeyQ", "Q"), ("KeyW", "W"), ("KeyE", "E"), ("KeyR", "R"), ("KeyT", "T"),
        ("KeyY", "Y"), ("KeyU", "U"), ("KeyI", "I"), ("KeyO", "O"), ("KeyP", "P"),
    ] {
        row.push(key1(id, label));
    }
    row.push(key1("LeftBracket", "["));
    row.push(key1("RightBracket", "]"));
    row.push(k("BackSlash", "\\", 1.5));
    row.push(gap(0.5));
    for &(id, label) in nav[1] {
        row.push(key1(id, label));
    }
    if numpad {
        row.push(gap(0.5));
        for (id, label) in [("Kp7", "7"), ("Kp8", "8"), ("Kp9", "9"), ("KpPlus", "+")] {
            row.push(key1(id, label));
        }
    }
    rows.push(row);

    // Home row.
    let mut row = vec![k("CapsLock", "CAPS", 1.75)];
    for (id, label) in [
        ("KeyA", "A"), ("KeyS", "S"), ("KeyD", "D"), ("KeyF", "F"), ("KeyG", "G"),
        ("KeyH", "H"), ("KeyJ", "J"), ("KeyK", "K"), ("KeyL", "L"),
    ] {
        row.push(key1(id, label));
    }
    row.push(key1("SemiColon", ";"));
    row.push(key1("Quote", "'"));
    row.push(k("Return", "ENTER", 2.25));
    row.push(gap(0.5));
    row.push(gap(3.0)); // empty nav space
    if numpad {
        row.push(gap(0.5));
        for (id, label) in [("Kp4", "4"), ("Kp5", "5"), ("Kp6", "6")] {
            row.push(key1(id, label));
        }
        row.push(gap(1.0));
    }
    rows.push(row);

    // Bottom letter row.
    let mut row = vec![k("ShiftLeft", "SHIFT", 2.25)];
    for (id, label) in [
        ("KeyZ", "Z"), ("KeyX", "X"), ("KeyC", "C"), ("KeyV", "V"), ("KeyB", "B"),
        ("KeyN", "N"), ("KeyM", "M"),
    ] {
        row.push(key1(id, label));
    }
    row.push(key1("Comma", ","));
    row.push(key1("Dot", "."));
    row.push(key1("Slash", "/"));
    row.push(k("ShiftRight", "SHIFT", 2.75));
    row.push(gap(0.5));
    row.push(gap(1.0));
    row.push(key1("UpArrow", "^"));
    row.push(gap(1.0));
    if numpad {
        row.push(gap(0.5));
        for (id, label) in [("Kp1", "1"), ("Kp2", "2"), ("Kp3", "3"), ("KpReturn", "ENT")] {
            row.push(key1(id, label));
        }
    }
    rows.push(row);

    // Space row.
    let mut row = vec![
        k("ControlLeft", "CTRL", 1.25),
        k("MetaLeft", "WIN", 1.25),
        k("Alt", "ALT", 1.25),
        k("Space", "SPACE", 6.25),
        k("AltGr", "ALTGR", 1.25),
        k("MetaRight", "WIN", 1.25),
        k("Function", "FN", 1.25),
        k("ControlRight", "CTRL", 1.25),
    ];
    row.push(gap(0.5));
    for (id, label) in [
        ("LeftArrow", "<"),
        ("DownArrow", "v"),
        ("RightArrow", ">"),
    ] {
        row.push(key1(id, label));
    }
    if numpad {
        row.push(gap(0.5));
        row.push(k("Kp0", "0", 2.0));
        row.push(key1("KpDelete", "."));
        row.push(gap(1.0));
    }
    rows.push(row);

    rows
}

fn kb_pitch(scale: f32) -> (f32, f32, f32) {
    // (pitch_x, pitch_y, gap) per 1-unit key.
    (41.0 * scale, 40.0 * scale, 4.0 * scale)
}

fn keyboard_size(layout: KeyboardLayout, scale: f32) -> (f32, f32) {
    let (px, py, gap) = kb_pitch(scale);
    let rows = keyboard_rows(layout);
    let units = rows
        .iter()
        .map(|r| r.iter().map(|key| key.units).sum::<f32>())
        .fold(0.0f32, f32::max);
    let height = rows.len() as f32 * py - gap;
    (units * px - gap, height)
}

fn draw_keyboard(
    painter: &egui::Painter,
    origin: egui::Pos2,
    snap: &OverlaySnapshot,
    pressed_color: Color32,
    idle_color: Color32,
) -> f32 {
    let s = snap.config.scale;
    let (px, py, gap_px) = kb_pitch(s);
    let now = Instant::now();
    let rows = keyboard_rows(snap.config.keyboard_layout);
    let key_h = py - gap_px;

    for (row_idx, row) in rows.iter().enumerate() {
        let y = origin.y + row_idx as f32 * py;
        let mut x = origin.x;
        for key in row {
            let w = key.units * px - gap_px;
            if !key.id.is_empty() {
                let rect = egui::Rect::from_min_size(egui::pos2(x, y), Vec2::new(w, key_h));
                let is_held = snap.held.contains(key.id);
                let flash_alpha = snap
                    .released_flash
                    .get(key.id)
                    .map(|at| {
                        let age = now.duration_since(*at).as_secs_f32();
                        (1.0 - age / FLASH_FOR.as_secs_f32()).clamp(0.0, 1.0)
                    })
                    .unwrap_or(0.0);
                let base = if is_held {
                    pressed_color
                } else {
                    idle_color
                };
                let fill_alpha = if is_held {
                    0.30
                } else {
                    flash_alpha * 0.35
                };
                if fill_alpha > 0.01 {
                    painter.rect_filled(
                        rect.shrink(1.0),
                        egui::CornerRadius::same((5.0 * s) as u8),
                        Color32::from_rgba_unmultiplied(
                            base.r(),
                            base.g(),
                            base.b(),
                            (255.0 * fill_alpha) as u8,
                        ),
                    );
                }
                let stroke = if is_held || flash_alpha > 0.01 {
                    Color32::from_rgba_unmultiplied(
                        base.r(),
                        base.g(),
                        base.b(),
                        if is_held {
                            255
                        } else {
                            (255.0 * (0.35 + 0.65 * flash_alpha)) as u8
                        },
                    )
                } else {
                    base.gamma_multiply(0.75)
                };
                painter.rect_stroke(
                    rect.shrink(1.0),
                    egui::CornerRadius::same((5.0 * s) as u8),
                    Stroke::new(if is_held { 2.0 * s } else { 1.2 * s }, stroke),
                    egui::StrokeKind::Inside,
                );
                let label = key.label;
                let font = if row_idx == 0 {
                    10.0 * s
                } else if label.chars().count() <= 3 {
                    12.0 * s
                } else {
                    10.5 * s
                };
                let text_color = if key.id == "Space" {
                    idle_color.gamma_multiply(0.45)
                } else if is_held {
                    Color32::from_rgb(240, 246, 255)
                } else {
                    idle_color.gamma_multiply(0.9)
                };
                draw_text(
                    painter,
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    label,
                    font,
                    text_color,
                );
            }
            x += key.units * px;
        }
    }
    rows.len() as f32 * py - gap_px
}

// ---------------------------------------------------------------------------
// Mouse drawing (pure painter: caller owns the rectangle, so the mouse can
// never be painted over the keys)
// ---------------------------------------------------------------------------

fn draw_mouse(
    painter: &egui::Painter,
    center: egui::Pos2,
    s: f32,
    snap: &OverlaySnapshot,
    pressed_color: Color32,
    idle_color: Color32,
) {
    let buttons = snap.mouse_buttons;
    let body = egui::Rect::from_center_size(center, Vec2::new(62.0 * s, 92.0 * s));
    let radius = egui::CornerRadius::same((27.0 * s) as u8);

    painter.rect_stroke(
        body,
        radius,
        Stroke::new(2.0 * s, idle_color),
        egui::StrokeKind::Inside,
    );

    let split_y = body.top() + 38.0 * s;
    let divider = body.center().x;
    let left_button = egui::Rect::from_min_max(
        body.left_top() + Vec2::new(2.0 * s, 2.0 * s),
        egui::pos2(divider - 1.0 * s, split_y),
    );
    let right_button = egui::Rect::from_min_max(
        egui::pos2(divider + 1.0 * s, body.top() + 2.0 * s),
        egui::pos2(body.right() - 2.0 * s, split_y),
    );
    let button_color = |idx: usize| {
        if buttons[idx] {
            pressed_color
        } else {
            idle_color
        }
    };

    for (rect, idx, label) in [
        (left_button, 0usize, "L"),
        (right_button, 1usize, "R"),
    ] {
        if buttons[idx] {
            painter.rect_filled(
                rect,
                egui::CornerRadius::same((16.0 * s) as u8),
                button_color(idx).gamma_multiply(0.22),
            );
        }
        painter.rect_stroke(
            rect,
            egui::CornerRadius::same((16.0 * s) as u8),
            Stroke::new(1.5 * s, button_color(idx)),
            egui::StrokeKind::Inside,
        );
        draw_text(
            painter,
            egui::pos2(rect.center().x, rect.center().y + 9.0 * s),
            egui::Align2::CENTER_CENTER,
            label,
            10.0 * s,
            button_color(idx).gamma_multiply(0.9),
        );
    }
    painter.line_segment(
        [
            egui::pos2(divider, body.top() + 2.0 * s),
            egui::pos2(divider, split_y),
        ],
        Stroke::new(1.0 * s, idle_color.gamma_multiply(0.8)),
    );

    // Scroll wheel: shifts its tick mark in the scroll direction briefly.
    let wheel_rect = egui::Rect::from_center_size(
        egui::pos2(center.x, split_y + 15.0 * s),
        Vec2::new(9.0 * s, 21.0 * s),
    );
    let (wheel_dir, wheel_alpha) = match &snap.wheel_last {
        Some((dy, _, at)) => {
            let age = Instant::now().duration_since(*at).as_secs_f32();
            let a = (1.0 - age / 0.6).clamp(0.0, 1.0);
            (*dy, a)
        }
        None => (0, 0.0),
    };
    let wheel_color = button_color(2);
    if buttons[2] {
        painter.rect_filled(
            wheel_rect,
            egui::CornerRadius::same((4.0 * s) as u8),
            wheel_color.gamma_multiply(0.35),
        );
    }
    painter.rect_stroke(
        wheel_rect,
        egui::CornerRadius::same((4.0 * s) as u8),
        Stroke::new(1.5 * s, wheel_color),
        egui::StrokeKind::Inside,
    );
    let tick_offset = wheel_dir as f32 * 4.0 * s * wheel_alpha;
    let tick_y = wheel_rect.center().y + tick_offset;
    painter.line_segment(
        [
            egui::pos2(wheel_rect.left() + 2.0 * s, tick_y),
            egui::pos2(wheel_rect.right() - 2.0 * s, tick_y),
        ],
        Stroke::new(
            1.5 * s,
            if wheel_alpha > 0.05 {
                pressed_color
            } else {
                wheel_color
            },
        ),
    );

    // Side buttons (4 / 5) on the left flank.
    for (idx, offset) in [3usize, 4usize].into_iter().zip([50.0f32, 65.0f32]) {
        let side = egui::Rect::from_center_size(
            egui::pos2(body.left() - 3.0 * s, body.top() + offset * s),
            Vec2::new(6.0 * s, 11.0 * s),
        );
        painter.rect_filled(side, egui::CornerRadius::same((2.0 * s) as u8), button_color(idx));
        draw_text(
            painter,
            egui::pos2(side.left() - 3.0 * s, side.center().y),
            egui::Align2::RIGHT_CENTER,
            &format!("{}", idx + 1),
            9.0 * s,
            button_color(idx).gamma_multiply(0.85),
        );
    }
}

// ---------------------------------------------------------------------------
// Input listener
// ---------------------------------------------------------------------------

fn start_input_listener(
    state: Arc<Mutex<RuntimeState>>,
    flags: Arc<InputFlags>,
    repaint_ctx: egui::Context,
) {
    thread::spawn(move || {
        let state_for_events = state.clone();
        let callback_ctx = repaint_ctx.clone();
        let mut last_move_repaint = Instant::now();
        let result = rdev::listen(move |event| {
            let now = Instant::now();
            let mut relevant = true;
            match event.event_type {
                EventType::KeyPress(key) => {
                    if let Ok(mut state) = state_for_events.lock() {
                        let is_repeat = state.held.contains_key(&format!("{key:?}"));
                        on_key_press(&mut state, key, event.name.as_deref(), now);
                        // Ctrl+Alt+K toggles the overlay.
                        if key == Key::KeyK
                            && !is_repeat
                            && flags.hotkey_enabled.load(Ordering::Relaxed)
                            && (state.held.contains_key("ControlLeft")
                                || state.held.contains_key("ControlRight"))
                            && (state.held.contains_key("Alt")
                                || state.held.contains_key("AltGr"))
                        {
                            state.toggle_requested = true;
                        }
                    }
                }
                EventType::KeyRelease(key) => {
                    if let Ok(mut state) = state_for_events.lock() {
                        on_key_release(&mut state, key, now);
                    }
                }
                EventType::ButtonPress(button) => {
                    if let Ok(mut state) = state_for_events.lock() {
                        if let Some(idx) = mouse_button_index(button) {
                            if !state.mouse_buttons[idx] {
                                state.click_counts[idx] += 1;
                                state.click_times.push_back(now);
                            }
                            state.mouse_buttons[idx] = true;
                        }
                    }
                }
                EventType::ButtonRelease(button) => {
                    if let Ok(mut state) = state_for_events.lock() {
                        if let Some(idx) = mouse_button_index(button) {
                            state.mouse_buttons[idx] = false;
                        }
                    }
                }
                EventType::Wheel { delta_x, delta_y } => {
                    if let Ok(mut state) = state_for_events.lock() {
                        if delta_y != 0 {
                            state.wheel_net += delta_y.signum();
                            state.wheel_total += 1;
                        }
                        if delta_x != 0 || delta_y != 0 {
                            state.wheel_last =
                                Some((delta_y.signum() as i32, delta_x.signum() as i32, now));
                        }
                    }
                }
                EventType::MouseMove { x, y } => {
                    // Cheap early-out when tracking is off: no lock, no repaint.
                    if flags.track_mouse_move.load(Ordering::Relaxed) {
                        if let Ok(mut state) = state_for_events.lock() {
                            state.mouse_pos = (x, y);
                            state.mouse_pos_seen = true;
                        }
                        if now.duration_since(last_move_repaint) >= Duration::from_millis(33) {
                            last_move_repaint = now;
                            callback_ctx.request_repaint();
                        }
                    }
                    relevant = false;
                }
            }
            if relevant {
                callback_ctx.request_repaint();
            }
        });

        if let Ok(mut state) = state.lock() {
            state.listener_running = false;
        }
        if let Err(error) = result {
            eprintln!("Keyrific input listener error: {error:?}");
        }
        repaint_ctx.request_repaint();
    });
}

fn on_key_press(
    state: &mut RuntimeState,
    key: Key,
    event_name: Option<&str>,
    now: Instant,
) {
    let id = format!("{key:?}");
    let label = key_label(key, event_name);
    let is_repeat = state.held.contains_key(&id);
    state.held.insert(id.clone(), now);
    state.released_flash.remove(&id);

    if is_repeat {
        if let Some(existing) = state.keys.iter_mut().find(|k| k.id == id) {
            existing.pressed = true;
            existing.last_change = now;
        }
        return;
    }

    state.key_presses += 1;
    state.key_times.push_back(now);
    if !is_modifier(&id) {
        state.last_combo = build_combo(state, &label);
    }

    // Most-recent-last ordering: a fresh press moves the keycap to the end.
    if let Some(pos) = state.keys.iter().position(|k| k.id == id) {
        state.keys.remove(pos);
    }
    let max = state.config.max_recent.max(1);
    if state.keys.len() >= max {
        if let Some(pos) = state.keys.iter().position(|k| !k.pressed) {
            state.keys.remove(pos);
        } else {
            state.keys.remove(0);
        }
    }
    state.keys.push(VisualKey {
        id,
        label,
        pressed: true,
        last_change: now,
    });
}

fn on_key_release(state: &mut RuntimeState, key: Key, now: Instant) {
    let id = format!("{key:?}");
    state.held.remove(&id);
    state.released_flash.insert(id.clone(), now);
    if let Some(existing) = state.keys.iter_mut().find(|k| k.id == id) {
        existing.pressed = false;
        existing.last_change = now;
    }
}

fn is_modifier(id: &str) -> bool {
    matches!(
        id,
        "ControlLeft"
            | "ControlRight"
            | "ShiftLeft"
            | "ShiftRight"
            | "Alt"
            | "AltGr"
            | "MetaLeft"
            | "MetaRight"
            | "CapsLock"
            | "Function"
    )
}

fn build_combo(state: &RuntimeState, last_label: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if state.held.contains_key("ControlLeft") || state.held.contains_key("ControlRight") {
        parts.push("Ctrl");
    }
    if state.held.contains_key("Alt") || state.held.contains_key("AltGr") {
        parts.push("Alt");
    }
    if state.held.contains_key("ShiftLeft") || state.held.contains_key("ShiftRight") {
        parts.push("Shift");
    }
    if state.held.contains_key("MetaLeft") || state.held.contains_key("MetaRight") {
        parts.push("Win");
    }
    parts.push(last_label);
    parts.join("+")
}

/// Label for the recent-keys strip. Prefers the character the OS actually
/// produced (`Event.name`, layout/shift aware) for single printable
/// characters, and falls back to a friendly name for special keys.
fn key_label(key: Key, event_name: Option<&str>) -> String {
    use Key::*;
    let special = match key {
        Alt => Some("ALT"),
        AltGr => Some("ALT GR"),
        Backspace => Some("BACK"),
        CapsLock => Some("CAPS"),
        ControlLeft | ControlRight => Some("CTRL"),
        Delete => Some("DEL"),
        DownArrow => Some("v"),
        End => Some("END"),
        Escape => Some("ESC"),
        F1 => Some("F1"),
        F2 => Some("F2"),
        F3 => Some("F3"),
        F4 => Some("F4"),
        F5 => Some("F5"),
        F6 => Some("F6"),
        F7 => Some("F7"),
        F8 => Some("F8"),
        F9 => Some("F9"),
        F10 => Some("F10"),
        F11 => Some("F11"),
        F12 => Some("F12"),
        Home => Some("HOME"),
        LeftArrow => Some("<"),
        MetaLeft | MetaRight => Some("WIN"),
        PageDown => Some("PGDN"),
        PageUp => Some("PGUP"),
        Return | KpReturn => Some("ENTER"),
        RightArrow => Some(">"),
        ShiftLeft | ShiftRight => Some("SHIFT"),
        Space => Some("SPACE"),
        Tab => Some("TAB"),
        UpArrow => Some("^"),
        PrintScreen => Some("PRTSC"),
        ScrollLock => Some("SCRLK"),
        Pause => Some("PAUSE"),
        NumLock => Some("NUMLK"),
        Insert => Some("INS"),
        KpMinus => Some("NUM -"),
        KpPlus => Some("NUM +"),
        KpMultiply => Some("NUM *"),
        KpDivide => Some("NUM /"),
        KpDelete => Some("NUM ."),
        Function => Some("FN"),
        _ => None,
    };
    if let Some(label) = special {
        return label.to_string();
    }
    if let Some(name) = event_name {
        let mut chars = name.chars();
        if let (Some(c), None) = (chars.next(), chars.next()) {
            if !c.is_control() && c != ' ' {
                return c.to_uppercase().collect();
            }
        }
    }
    match key {
        BackQuote => "`".into(),
        Num1 | Kp1 => "1".into(),
        Num2 | Kp2 => "2".into(),
        Num3 | Kp3 => "3".into(),
        Num4 | Kp4 => "4".into(),
        Num5 | Kp5 => "5".into(),
        Num6 | Kp6 => "6".into(),
        Num7 | Kp7 => "7".into(),
        Num8 | Kp8 => "8".into(),
        Num9 | Kp9 => "9".into(),
        Num0 | Kp0 => "0".into(),
        Minus => "-".into(),
        Equal => "=".into(),
        LeftBracket => "[".into(),
        RightBracket => "]".into(),
        SemiColon => ";".into(),
        Quote => "'".into(),
        BackSlash | IntlBackslash => "\\".into(),
        Comma => ",".into(),
        Dot => ".".into(),
        Slash => "/".into(),
        KeyQ => "Q".into(),
        KeyW => "W".into(),
        KeyE => "E".into(),
        KeyR => "R".into(),
        KeyT => "T".into(),
        KeyY => "Y".into(),
        KeyU => "U".into(),
        KeyI => "I".into(),
        KeyO => "O".into(),
        KeyP => "P".into(),
        KeyA => "A".into(),
        KeyS => "S".into(),
        KeyD => "D".into(),
        KeyF => "F".into(),
        KeyG => "G".into(),
        KeyH => "H".into(),
        KeyJ => "J".into(),
        KeyK => "K".into(),
        KeyL => "L".into(),
        KeyZ => "Z".into(),
        KeyX => "X".into(),
        KeyC => "C".into(),
        KeyV => "V".into(),
        KeyB => "B".into(),
        KeyN => "N".into(),
        KeyM => "M".into(),
        Unknown(n) => format!("UK{n}"),
        _ => format!("{key:?}").to_uppercase(),
    }
}

fn mouse_button_index(button: Button) -> Option<usize> {
    match button {
        Button::Left => Some(0),
        Button::Right => Some(1),
        Button::Middle => Some(2),
        Button::Unknown(1) => Some(3),
        Button::Unknown(2) => Some(4),
        Button::Unknown(_) => None,
    }
}

// ---------------------------------------------------------------------------
// Color picker (unchanged behavior)
// ---------------------------------------------------------------------------

fn color_picker_panel(ui: &mut egui::Ui, title: &str, color: &mut [u8; 3]) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_min_width(250.0);
        ui.vertical_centered(|ui| {
            ui.label(egui::RichText::new(title).strong());
            ui.add_space(4.0);
            let mut hsv = rgb_to_hsv(*color);
            color_wheel(ui, &mut hsv);
            ui.add_space(1.0);
            ui.horizontal(|ui| {
                ui.label("Brightness");
                ui.add(egui::Slider::new(&mut hsv.2, 0.2..=1.0).show_value(false));
                ui.label(format!("{}%", (hsv.2 * 100.0).round() as u32));
            });
            *color = hsv_to_rgb(hsv.0, hsv.1, hsv.2);
            ui.label(
                egui::RichText::new(format!("#{:02X}{:02X}{:02X}", color[0], color[1], color[2]))
                    .monospace()
                    .small()
                    .color(Color32::from_gray(175)),
            );
        });
    });
}

fn color_wheel(ui: &mut egui::Ui, hsv: &mut (f32, f32, f32)) {
    let size = Vec2::splat(144.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::click_and_drag());
    let center = rect.center();
    let radius = rect.width() * 0.47;
    let segments = 90;
    let center_gray = (hsv.2 * 255.0) as u8;
    let center_color = Color32::from_rgb(center_gray, center_gray, center_gray);
    let mut mesh = egui::Mesh::default();

    for segment in 0..segments {
        let hue0 = segment as f32 / segments as f32;
        let hue1 = (segment + 1) as f32 / segments as f32;
        let a0 = hue0 * std::f32::consts::TAU;
        let a1 = hue1 * std::f32::consts::TAU;
        let p0 = center + Vec2::new(a0.cos(), a0.sin()) * radius;
        let p1 = center + Vec2::new(a1.cos(), a1.sin()) * radius;
        let color0_rgb = hsv_to_rgb(hue0, 1.0, hsv.2);
        let color1_rgb = hsv_to_rgb(hue1, 1.0, hsv.2);
        let i0 = mesh.vertices.len() as u32;
        mesh.vertices.push(egui::epaint::Vertex {
            pos: center,
            uv: egui::epaint::WHITE_UV,
            color: center_color,
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: p0,
            uv: egui::epaint::WHITE_UV,
            color: Color32::from_rgb(color0_rgb[0], color0_rgb[1], color0_rgb[2]),
        });
        mesh.vertices.push(egui::epaint::Vertex {
            pos: p1,
            uv: egui::epaint::WHITE_UV,
            color: Color32::from_rgb(color1_rgb[0], color1_rgb[1], color1_rgb[2]),
        });
        mesh.add_triangle(i0, i0 + 1, i0 + 2);
    }
    ui.painter().add(egui::Shape::mesh(mesh));
    ui.painter()
        .circle_stroke(center, radius, Stroke::new(1.0, Color32::from_gray(210)));

    if response.dragged() || response.clicked() {
        if let Some(pointer) = response.interact_pointer_pos() {
            let delta = pointer - center;
            if delta.length() <= radius + 5.0 {
                hsv.0 = (delta.y.atan2(delta.x) / std::f32::consts::TAU).rem_euclid(1.0);
                hsv.1 = (delta.length() / radius).clamp(0.0, 1.0);
            }
        }
    }

    let angle = hsv.0 * std::f32::consts::TAU;
    let marker = center + Vec2::new(angle.cos(), angle.sin()) * radius * hsv.1;
    ui.painter().circle_filled(marker, 5.0, Color32::WHITE);
    ui.painter()
        .circle_stroke(marker, 5.0, Stroke::new(1.5, Color32::BLACK));
}

fn rgb_to_hsv(rgb: [u8; 3]) -> (f32, f32, f32) {
    let r = rgb[0] as f32 / 255.0;
    let g = rgb[1] as f32 / 255.0;
    let b = rgb[2] as f32 / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta <= f32::EPSILON {
        0.0
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0) / 6.0
    } else if max == g {
        ((b - r) / delta + 2.0) / 6.0
    } else {
        ((r - g) / delta + 4.0) / 6.0
    };
    let saturation = if max <= f32::EPSILON {
        0.0
    } else {
        delta / max
    };
    (hue, saturation, max)
}

fn hsv_to_rgb(hue: f32, saturation: f32, value: f32) -> [u8; 3] {
    let sector = (hue.rem_euclid(1.0) * 6.0).floor();
    let fraction = hue.rem_euclid(1.0) * 6.0 - sector;
    let p = value * (1.0 - saturation);
    let q = value * (1.0 - fraction * saturation);
    let t = value * (1.0 - (1.0 - fraction) * saturation);
    let (r, g, b) = match sector as u8 {
        0 => (value, t, p),
        1 => (q, value, p),
        2 => (p, value, t),
        3 => (p, q, value),
        4 => (t, p, value),
        _ => (value, p, q),
    };
    [
        (r * 255.0).round() as u8,
        (g * 255.0).round() as u8,
        (b * 255.0).round() as u8,
    ]
}

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Keyrific")
            .with_inner_size([720.0, 700.0])
            .with_min_inner_size([640.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Keyrific",
        options,
        Box::new(|cc| {
            // Force the dark theme every run; without this the persisted
            // egui state ("follow system") can override set_visuals.
            cc.egui_ctx.set_theme(egui::ThemePreference::Dark);
            cc.egui_ctx.set_visuals(egui::Visuals::dark());
            Ok(Box::new(KeyrificApp::new(cc)))
        }),
    )
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> RuntimeState {
        RuntimeState::new(&Settings::default())
    }

    #[test]
    fn hsv_roundtrip() {
        for rgb in [[70u8, 205, 255], [255, 0, 0], [0, 128, 64], [10, 10, 10]] {
            let hsv = rgb_to_hsv(rgb);
            let back = hsv_to_rgb(hsv.0, hsv.1, hsv.2);
            for i in 0..3 {
                assert!((back[i] as i32 - rgb[i] as i32).abs() <= 1, "{rgb:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn labels_special_keys() {
        assert_eq!(key_label(Key::KpMinus, None), "NUM -");
        assert_eq!(key_label(Key::KpMultiply, None), "NUM *");
        assert_eq!(key_label(Key::Return, None), "ENTER");
        assert_eq!(key_label(Key::Backspace, None), "BACK");
        assert_eq!(key_label(Key::Space, Some(" ")), "SPACE");
        assert_eq!(key_label(Key::LeftArrow, None), "<");
        assert_eq!(key_label(Key::F12, None), "F12");
    }

    #[test]
    fn labels_use_os_character_when_printable() {
        assert_eq!(key_label(Key::KeyA, Some("a")), "A");
        assert_eq!(key_label(Key::KeyA, Some("A")), "A");
        assert_eq!(key_label(Key::Num1, Some("!")), "!");
        assert_eq!(key_label(Key::KeyA, None), "A");
        assert_eq!(key_label(Key::KeyA, Some("\t")), "A");
    }

    #[test]
    fn keyboard_rows_have_consistent_width() {
        for layout in [KeyboardLayout::Full, KeyboardLayout::Tkl] {
            let rows = keyboard_rows(layout);
            let widths: Vec<f32> = rows
                .iter()
                .map(|r| r.iter().map(|k| k.units).sum())
                .collect();
            let first = widths[0];
            for w in &widths {
                assert!((w - first).abs() < 0.01, "{layout:?}: {w} != {first}");
            }
        }
    }

    #[test]
    fn keyboard_layout_ids_are_real_keys() {
        let all_keys = [
            Key::Alt, Key::AltGr, Key::Backspace, Key::CapsLock, Key::ControlLeft,
            Key::ControlRight, Key::Delete, Key::DownArrow, Key::End, Key::Escape,
            Key::F1, Key::F2, Key::F3, Key::F4, Key::F5, Key::F6, Key::F7, Key::F8,
            Key::F9, Key::F10, Key::F11, Key::F12, Key::Home, Key::LeftArrow,
            Key::MetaLeft, Key::MetaRight, Key::PageDown, Key::PageUp, Key::Return,
            Key::RightArrow, Key::ShiftLeft, Key::ShiftRight, Key::Space, Key::Tab,
            Key::UpArrow, Key::PrintScreen, Key::ScrollLock, Key::Pause, Key::NumLock,
            Key::BackQuote, Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5,
            Key::Num6, Key::Num7, Key::Num8, Key::Num9, Key::Num0, Key::Minus,
            Key::Equal, Key::KeyQ, Key::KeyW, Key::KeyE, Key::KeyR, Key::KeyT,
            Key::KeyY, Key::KeyU, Key::KeyI, Key::KeyO, Key::KeyP, Key::LeftBracket,
            Key::RightBracket, Key::KeyA, Key::KeyS, Key::KeyD, Key::KeyF, Key::KeyG,
            Key::KeyH, Key::KeyJ, Key::KeyK, Key::KeyL, Key::SemiColon, Key::Quote,
            Key::BackSlash, Key::IntlBackslash, Key::KeyZ, Key::KeyX, Key::KeyC,
            Key::KeyV, Key::KeyB, Key::KeyN, Key::KeyM, Key::Comma, Key::Dot,
            Key::Slash, Key::Insert, Key::KpReturn, Key::KpMinus, Key::KpPlus,
            Key::KpMultiply, Key::KpDivide, Key::Kp0, Key::Kp1, Key::Kp2, Key::Kp3,
            Key::Kp4, Key::Kp5, Key::Kp6, Key::Kp7, Key::Kp8, Key::Kp9, Key::KpDelete,
            Key::Function,
        ];
        let valid: HashSet<String> = all_keys.iter().map(|k| format!("{k:?}")).collect();
        for layout in [KeyboardLayout::Full, KeyboardLayout::Tkl] {
            for row in keyboard_rows(layout) {
                for key in row {
                    if !key.id.is_empty() {
                        assert!(valid.contains(key.id), "bad layout id {}", key.id);
                    }
                }
            }
        }
    }

    #[test]
    fn fresh_press_moves_keycap_to_end_and_counts_once() {
        let mut st = state();
        let now = Instant::now();
        on_key_press(&mut st, Key::KeyA, Some("a"), now);
        on_key_press(&mut st, Key::KeyB, Some("b"), now);
        // Auto-repeat of A must not count or reorder.
        on_key_press(&mut st, Key::KeyA, Some("a"), now);
        assert_eq!(st.key_presses, 2);
        assert_eq!(st.keys.last().unwrap().label, "B");
        // Release + fresh press of A moves it to the end.
        on_key_release(&mut st, Key::KeyA, now);
        on_key_press(&mut st, Key::KeyA, Some("a"), now);
        assert_eq!(st.key_presses, 3);
        assert_eq!(st.keys.last().unwrap().label, "A");
        assert_eq!(st.keys.iter().filter(|k| k.label == "A").count(), 1);
    }

    #[test]
    fn combo_includes_held_modifiers() {
        let mut st = state();
        let now = Instant::now();
        on_key_press(&mut st, Key::ControlLeft, None, now);
        on_key_press(&mut st, Key::ShiftLeft, None, now);
        on_key_press(&mut st, Key::KeyK, Some("k"), now);
        assert_eq!(st.last_combo, "Ctrl+Shift+K");
    }

    #[test]
    fn stuck_key_is_swept() {
        let mut st = state();
        let t0 = Instant::now();
        on_key_press(&mut st, Key::KeyA, Some("a"), t0);
        st.sweep(t0 + STUCK_KEY_FOR + Duration::from_secs(1));
        assert!(st.held.is_empty());
        assert!(!st.keys[0].pressed);
    }

    #[test]
    fn chip_rows_wrap() {
        let keys: Vec<VisualKey> = ["A", "B", "C", "D", "E"]
            .iter()
            .map(|l| VisualKey {
                id: l.to_string(),
                label: l.to_string(),
                pressed: false,
                last_change: Instant::now(),
            })
            .collect();
        // Each chip is ~42px at scale 1, so 100px fits two per row.
        assert_eq!(chip_rows(&keys, 100.0, 1.0).len(), 3);
        assert_eq!(chip_rows(&keys, 10_000.0, 1.0).len(), 1);
    }

    #[test]
    fn sanitize_clamps() {
        let mut s = Settings {
            scale: 99.0,
            fade_ms: 1,
            max_recent: 10_000,
            background_opacity: -1.0,
            ..Settings::default()
        };
        s.sanitize();
        assert_eq!(s.scale, 1.5);
        assert_eq!(s.fade_ms, 300);
        assert_eq!(s.max_recent, 30);
        assert_eq!(s.background_opacity, 0.0);
    }

    #[test]
    fn defaults_fill_new_settings_fields() {
        // Settings persisted by the previous version lack the new fields;
        // the container-level `#[serde(default)]` fills any missing field
        // from `Settings::default()`, so old saves keep loading.
        let s = Settings::default();
        assert_eq!(s.pressed_color, [70, 205, 255]);
        assert_eq!(s.view_mode, ViewMode::FullKeyboard);
        assert_eq!(s.fade_ms, default_fade_ms());
        assert_eq!(s.max_recent, default_max_recent());
        assert!(s.show_mouse);
        assert!(s.hotkey_enabled);
    }
}
