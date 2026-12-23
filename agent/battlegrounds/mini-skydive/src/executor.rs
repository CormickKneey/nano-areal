//! Pointer-level execution of [`LegalAction`]s (port of the pure parts of
//! `executor.py`): [`Point`], [`Command`] (`ExecutorCommand`), the
//! 1280×720-based [`BoardGeometry`], [`normalized_to_pixel`], [`bezier_path`],
//! [`action_to_commands`], the [`Executor`] trait and [`DryRunExecutor`].
//!
//! Dropped: VM/HTTP executor, macOS Quartz executor, window detection, TCC
//! permission checks and overlay telemetry. `bezier_path` jitter uses a
//! caller-provided [`SplitMix64`] (no jitter without one) for determinism.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::prompt::{ActionType, LegalAction};
use crate::rng::SplitMix64;
use crate::state::{GameState, Phase};
use crate::{Error, Result};

/// Drag duration used for all action drags.
pub const DRAG_MS: u32 = 380;

/// Screen point in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Low-level pointer command derived from a [`LegalAction`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Command {
    Click { at: Point, description: String },
    Drag { from: Point, to: Point, duration_ms: u32, description: String },
    Wait { ms: u32 },
}

/// Result of executing a command batch.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExecutionResult {
    pub ok: bool,
    /// Executor mode, e.g. `"dry_run"`.
    pub mode: String,
    pub latency_ms: f64,
    pub commands: Vec<Command>,
    pub error: Option<String>,
    /// True if the user moved the pointer and the batch was aborted.
    pub interrupted: bool,
}

/// Aspect ratio the [`BoardGeometry`] anchors were calibrated at (1920×1200
/// screenshots; `executor.py` `BOARD_REFERENCE_ASPECT`).
pub const BOARD_REFERENCE_ASPECT: f64 = 16.0 / 10.0;

fn board_reference_aspect() -> f64 {
    BOARD_REFERENCE_ASPECT
}

/// Maps Battlegrounds UI anchors from a 1280×720 grid, calibrated at
/// `ref_aspect`, to the actual window: Hearthstone scales its fixed-aspect UI
/// to the window height and centers it, so horizontal offsets from the center
/// scale by `ref_aspect / (width / height)` (`project_reference_coords`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoardGeometry {
    pub width: f64,
    pub height: f64,
    pub offset_x: f64,
    pub offset_y: f64,
    #[serde(default = "board_reference_aspect")]
    pub ref_aspect: f64,
}

impl Default for BoardGeometry {
    fn default() -> Self {
        Self::new(1280.0, 720.0, 0.0, 0.0)
    }
}

impl BoardGeometry {
    pub const BASE_WIDTH: f64 = 1280.0;
    pub const BASE_HEIGHT: f64 = 720.0;

    /// Geometry for a window of `width × height` at `(offset_x, offset_y)`.
    pub fn new(width: f64, height: f64, offset_x: f64, offset_y: f64) -> Self {
        Self { width, height, offset_x, offset_y, ref_aspect: BOARD_REFERENCE_ASPECT }
    }

    /// Project normalized reference coordinates (calibrated at `ref_aspect`)
    /// onto this window's normalized space, clamped to `[0.01, 0.99]`. Only
    /// for fixed anchors: a model's coordinates on a captured frame are
    /// already in window space ([`normalized_to_pixel`]).
    pub fn project(&self, x_ref: f64, y_ref: f64) -> (f64, f64) {
        if !(x_ref.is_finite() && y_ref.is_finite()) {
            return (0.5, 0.5);
        }
        let actual = self.width / self.height;
        let valid = |a: f64| a.is_finite() && a > 0.0;
        let scale = if valid(actual) && valid(self.ref_aspect) && (actual - self.ref_aspect).abs() >= 1e-6 {
            self.ref_aspect / actual
        } else {
            1.0
        };
        ((0.5 + (x_ref - 0.5) * scale).clamp(0.01, 0.99), y_ref.clamp(0.01, 0.99))
    }

    fn pt(&self, x: f64, y: f64) -> Point {
        let (nx, ny) = self.project(x / Self::BASE_WIDTH, y / Self::BASE_HEIGHT);
        Point::new(round2(self.offset_x + nx * self.width), round2(self.offset_y + ny * self.height))
    }

    fn centered_x(index: usize, count: usize, center: f64, spacing: f64) -> f64 {
        if count <= 1 {
            return center;
        }
        center - (count - 1) as f64 * spacing / 2.0 + index.min(count - 1) as f64 * spacing
    }

    /// Bob's shop slot `index` (0-based) of `count` offers.
    pub fn shop_slot(&self, index: usize, count: usize) -> Point {
        let n = count.clamp(1, 7);
        self.pt(Self::centered_x(index, n, 640.0, if n <= 6 { 105.0 } else { 95.0 }), 263.0)
    }

    /// Timewarped Tavern offer slot.
    pub fn timewarped_slot(&self, index: usize, count: usize) -> Point {
        let n = count.clamp(1, 7);
        self.pt(Self::centered_x(index, n, 640.0, if n <= 6 { 105.0 } else { 95.0 }), 262.8)
    }

    /// Board minion `index` (0-based) of `count`.
    pub fn board_slot(&self, index: usize, count: usize) -> Point {
        let n = count.clamp(1, 7);
        self.pt(Self::centered_x(index, n, 640.0, if n <= 6 { 108.0 } else { 96.0 }), 400.0)
    }

    /// Drop target for inserting a minion at 1-based `insert_pos` into a board of `current_count`.
    pub fn board_drop_slot(&self, insert_pos: usize, current_count: usize) -> Point {
        if current_count == 0 {
            return self.pt(640.0, 403.2);
        }
        let n = current_count.min(7);
        let spacing = if n <= 6 { 110.0 } else { 98.0 };
        let left = 640.0 - (n - 1) as f64 * spacing / 2.0;
        let x = if insert_pos <= 1 {
            left - spacing * 0.55
        } else if insert_pos > n {
            left + (n - 1) as f64 * spacing + spacing * 0.55
        } else {
            left + (insert_pos as f64 - 1.5) * spacing
        };
        self.pt(x.clamp(230.0, 1050.0), 403.2)
    }

    /// Hand card `index` (0-based) of `count` (fan up to 10 cards).
    pub fn hand_slot(&self, index: usize, count: usize) -> Point {
        let n = count.clamp(1, 10);
        let span = ((n - 1) as f64 * 68.0).clamp(72.0, 440.0);
        let spacing = if n > 1 { span / (n - 1) as f64 } else { 0.0 };
        self.pt(Self::centered_x(index, n, 615.0, spacing), 669.6)
    }

    /// Discover / hero-select option `index` of `count`.
    pub fn discover_slot(&self, index: usize, count: usize) -> Point {
        let n = count.clamp(1, 8);
        let spacing = match n {
            1 => 0.0,
            2 => 260.0,
            3 => 240.0,
            4 => 195.0,
            _ => (820.0 / (n - 1) as f64).min(165.0),
        };
        self.pt(Self::centered_x(index, n, 640.0, spacing), 360.0)
    }

    /// Tavern upgrade button.
    pub fn upgrade_button(&self) -> Point {
        self.pt(512.0, 131.0)
    }
    /// Shop refresh button.
    pub fn refresh_button(&self) -> Point {
        self.pt(764.0, 131.0)
    }
    /// Shop freeze button.
    pub fn freeze_button(&self) -> Point {
        self.pt(842.0, 118.0)
    }
    /// Hero power button.
    pub fn hero_power_button(&self) -> Point {
        self.pt(756.0, 578.0)
    }
    /// End-turn button.
    pub fn end_turn_button(&self) -> Point {
        self.pt(1078.0, 329.0)
    }
    /// Drop zone over Bob for selling.
    pub fn bob_sell_zone(&self) -> Point {
        self.pt(640.0, 140.0)
    }
    /// Drop zone above the hand for buying.
    pub fn hand_buy_drop_zone(&self) -> Point {
        self.pt(640.0, 554.4)
    }
    /// Neutral board center for untargeted spells.
    pub fn spell_cast_zone(&self) -> Point {
        self.pt(640.0, 360.0)
    }
    /// Hero-select confirm button.
    pub fn hero_confirm_button(&self) -> Point {
        self.pt(640.0, 554.0)
    }
}

/// Maps normalized `[0, 1]` viewport coordinates to screen pixels.
pub fn normalized_to_pixel(nx: f64, ny: f64, geometry: &BoardGeometry) -> Point {
    let clamp01 = |v: f64| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
    Point::new(
        round2(geometry.offset_x + clamp01(nx) * geometry.width),
        round2(geometry.offset_y + clamp01(ny) * geometry.height),
    )
}

/// Cubic Bézier pointer trajectory with ease-in-out timing (`steps + 1`
/// points). Control points get uniform jitter of `clamp(dist·0.08, 4, 40)`
/// px when `rng` is given; without it the path is a straight eased line.
pub fn bezier_path(start: Point, end: Point, steps: usize, rng: Option<&mut SplitMix64>) -> Vec<Point> {
    if steps < 2 {
        return vec![start, end];
    }
    let (dx, dy) = (end.x - start.x, end.y - start.y);
    let jitter = (dx.hypot(dy) * 0.08).clamp(4.0, 40.0);
    let mut offsets = [0.0; 4];
    if let Some(rng) = rng {
        offsets.iter_mut().for_each(|o| *o = rng.uniform(-jitter, jitter));
    }
    let c1 = Point::new(start.x + dx * 0.33 + offsets[0], start.y + dy * 0.33 + offsets[1]);
    let c2 = Point::new(start.x + dx * 0.66 + offsets[2], start.y + dy * 0.66 + offsets[3]);
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let u = t * t * (3.0 - 2.0 * t);
            let inv = 1.0 - u;
            let curve = |a: f64, b: f64, c: f64, d: f64| {
                inv.powi(3) * a + 3.0 * inv * inv * u * b + 3.0 * inv * u * u * c + u.powi(3) * d
            };
            Point::new(round2(curve(start.x, c1.x, c2.x, end.x)), round2(curve(start.y, c1.y, c2.y, end.y)))
        })
        .collect()
}

/// Translates a [`LegalAction`] into pointer commands for `state`.
pub fn action_to_commands(action: &LegalAction, state: &GameState, geom: &BoardGeometry) -> Vec<Command> {
    let p = &action.params;
    let label = action.label.clone();
    let click = |at: Point| vec![Command::Click { at, description: label.clone() }];
    let drag =
        |from: Point, to: Point| vec![Command::Drag { from, to, duration_ms: DRAG_MS, description: label.clone() }];
    match action.action_type {
        ActionType::Discover => {
            let count = p.choice_count.unwrap_or(state.discover_options.len().max(1));
            let mut cmds = click(geom.discover_slot(p.choice_index.unwrap_or(0), count));
            if state.phase == Phase::HeroSelect {
                cmds.push(Command::Click {
                    at: geom.hero_confirm_button(), description: "Confirm hero (确认)".into()
                });
            }
            cmds
        }
        ActionType::BuyTimewarped => {
            let count = p.shop_count.unwrap_or(state.timewarped_cards.len().max(1));
            drag(geom.timewarped_slot(p.shop_index.unwrap_or(0), count), geom.hand_buy_drop_zone())
        }
        ActionType::Buy if p.timewarped == Some(true) => {
            let count = p.shop_count.unwrap_or(state.timewarped_cards.len().max(1));
            drag(geom.timewarped_slot(p.shop_index.unwrap_or(0), count), geom.hand_buy_drop_zone())
        }
        ActionType::Buy => {
            let count = p.shop_count.unwrap_or(state.shop.len().max(1));
            drag(geom.shop_slot(p.shop_index.unwrap_or(0), count), geom.hand_buy_drop_zone())
        }
        ActionType::Sell => {
            let count = p.board_count.unwrap_or(state.board.len().max(1));
            drag(geom.board_slot(p.board_index.unwrap_or(0), count), geom.bob_sell_zone())
        }
        ActionType::Play => {
            let hand_count = p.hand_count.unwrap_or(state.hand.len().max(1));
            let board_count = p.board_count.unwrap_or(state.board.len());
            let src = geom.hand_slot(p.hand_index.unwrap_or(0), hand_count);
            let dst = if let Some(target) = p.target_board_index {
                geom.board_slot(target, board_count.max(1))
            } else if p.card_type.as_deref() == Some("MINION") {
                geom.board_drop_slot(p.board_pos.unwrap_or(board_count + 1), board_count)
            } else {
                geom.spell_cast_zone()
            };
            drag(src, dst)
        }
        ActionType::Reorder => {
            let count = p.board_count.unwrap_or(state.board.len().max(2));
            drag(geom.board_slot(p.from_index.unwrap_or(0), count), geom.board_slot(p.to_index.unwrap_or(1), count))
        }
        ActionType::Upgrade => click(geom.upgrade_button()),
        ActionType::Refresh => click(geom.refresh_button()),
        ActionType::Freeze => click(geom.freeze_button()),
        ActionType::HeroPower => click(geom.hero_power_button()),
        ActionType::EndTurn => click(geom.end_turn_button()),
    }
}

/// Executes pointer commands against some game client.
pub trait Executor: Send {
    /// Geometry used to translate actions.
    fn geometry(&self) -> &BoardGeometry;

    /// Executes a command batch in order.
    fn execute(&mut self, commands: &[Command]) -> Result<ExecutionResult>;

    /// Translates `action` with [`action_to_commands`] and executes it.
    fn execute_action(&mut self, action: &LegalAction, state: &GameState) -> Result<ExecutionResult> {
        let commands = action_to_commands(action, state, self.geometry());
        self.execute(&commands)
    }
}

/// Records commands instead of moving the pointer.
#[derive(Clone, Debug, Default)]
pub struct DryRunExecutor {
    /// Geometry used by [`Executor::execute_action`].
    pub geometry: BoardGeometry,
    /// Every executed batch, in order.
    pub history: Vec<Vec<Command>>,
}

impl DryRunExecutor {
    /// Empty recorder for `geometry`.
    pub fn new(geometry: BoardGeometry) -> Self {
        Self { geometry, history: Vec::new() }
    }
}

impl Executor for DryRunExecutor {
    fn geometry(&self) -> &BoardGeometry {
        &self.geometry
    }

    fn execute(&mut self, commands: &[Command]) -> Result<ExecutionResult> {
        let t0 = Instant::now();
        if commands.is_empty() {
            return Err(Error::Executor("empty command batch".into()));
        }
        self.history.push(commands.to_vec());
        Ok(ExecutionResult {
            ok: true,
            mode: "dry_run".into(),
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            commands: commands.to_vec(),
            error: None,
            interrupted: false,
        })
    }
}
