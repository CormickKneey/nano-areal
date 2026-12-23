//! Deterministic synthetic "screenshot" of a [`GameState`] (new in Rust; the
//! idea comes from `executor.py`'s `make_synthetic_jpeg_frame`). Used as the
//! image key frame for simulated / replayed games so that a VLM gets a
//! multimodal prompt. No text rendering: slots are coloured blocks laid out
//! with [`BoardGeometry`], colours derived from minion stats and tribe.

use image::{Rgb, RgbImage};

use crate::executor::{BoardGeometry, Point};
use crate::state::{GameState, Phase};

fn fill_rect(img: &mut RgbImage, x0: i64, y0: i64, w: i64, h: i64, color: [u8; 3]) {
    let (iw, ih) = (img.width() as i64, img.height() as i64);
    for y in y0.max(0)..(y0 + h).min(ih) {
        for x in x0.max(0)..(x0 + w).min(iw) {
            img.put_pixel(x as u32, y as u32, Rgb(color));
        }
    }
}

fn channel(v: i32, scale: i32) -> u8 {
    (40 + v.max(0) * scale).min(255) as u8
}

fn tribe_hue(tribe: &str) -> u8 {
    tribe.bytes().fold(17u8, |acc, b| acc.wrapping_mul(31).wrapping_add(b))
}

/// Card colour: red ∝ attack, green ∝ health, blue from tribe; frozen cards are tinted blue.
fn card_color(atk: i32, health: i32, tribe: &str, frozen: bool) -> [u8; 3] {
    let mut c = [channel(atk, 24), channel(health, 24), 60 + tribe_hue(tribe) % 140];
    if frozen {
        c = [c[0] / 2, c[1] / 2, 255];
    }
    c
}

/// Draws a card centred at `center` (1280×720 geometry already scaled to the image).
fn draw_card(img: &mut RgbImage, center: Point, w: i64, h: i64, color: [u8; 3], highlight: bool) {
    let (x, y) = (center.x.round() as i64 - w / 2, center.y.round() as i64 - h / 2);
    let border = if highlight { [255, 215, 0] } else { [20, 20, 20] };
    fill_rect(img, x - 2, y - 2, w + 4, h + 4, border);
    fill_rect(img, x, y, w, h, color);
}

/// Renders `state` as a `width × height` RGB frame. Pure function of the
/// state: identical states give identical frames.
pub fn render_frame(state: &GameState, width: u32, height: u32) -> RgbImage {
    let (width, height) = (width.max(16), height.max(16));
    let geom = BoardGeometry::new(width as f64, height as f64, 0.0, 0.0);
    let (sx, sy) = (width as f64 / 1280.0, height as f64 / 720.0);
    let scaled = |v: f64, s: f64| ((v * s).round() as i64).max(2);
    let background = match state.phase {
        Phase::Recruiting => [58, 42, 30],
        Phase::Combat => [30, 30, 58],
        Phase::GameOver => [24, 24, 24],
        Phase::Lobby | Phase::HeroSelect => [40, 52, 40],
    };
    let mut img = RgbImage::from_pixel(width, height, Rgb(background));
    let (card_w, card_h) = (scaled(84.0, sx), scaled(110.0, sy));

    for (i, m) in state.shop.iter().enumerate() {
        let color = card_color(m.atk, m.health, &m.minion_type, m.frozen);
        draw_card(&mut img, geom.shop_slot(i, state.shop.len()), card_w, card_h, color, false);
    }
    for (i, m) in state.board.iter().enumerate() {
        let color = card_color(m.atk, m.health, &m.minion_type, false);
        let special = m.golden || m.keywords.iter().any(|k| k == "Reborn" || k == "Divine Shield");
        draw_card(&mut img, geom.board_slot(i, state.board.len()), card_w, card_h, color, special);
    }
    for (i, c) in state.hand.iter().enumerate() {
        let color =
            if c.card_type == "MINION" { card_color(c.atk, c.health, &c.minion_type, false) } else { [150, 60, 170] };
        draw_card(&mut img, geom.hand_slot(i, state.hand.len()), scaled(60.0, sx), scaled(80.0, sy), color, false);
    }
    for (i, o) in state.timewarped_cards.iter().enumerate() {
        let color = card_color(o.atk, o.health, &o.minion_type, false);
        draw_card(&mut img, geom.timewarped_slot(i, state.timewarped_cards.len()), card_w, card_h, color, true);
    }
    for (i, o) in state.discover_options.iter().enumerate() {
        let color = card_color(o.atk, o.health, &o.card_type, false);
        let at = geom.discover_slot(i, state.discover_options.len());
        draw_card(&mut img, at, scaled(150.0, sx), scaled(200.0, sy), color, true);
    }

    // Hero HP bar (green = health, grey = armor, dark red = missing) above the hero portrait.
    let (bar_x, bar_y, bar_w, bar_h) = (scaled(440.0, sx), scaled(600.0, sy), scaled(400.0, sx), scaled(14.0, sy));
    fill_rect(&mut img, bar_x, bar_y, bar_w, bar_h, [90, 10, 10]);
    if let Some(hero) = &state.hero {
        let total = (hero.max_health + hero.armor).max(1) as i64;
        let hp_w = bar_w * hero.health.max(0) as i64 / total.max(hero.max_health as i64);
        let armor_w = bar_w * hero.armor.max(0) as i64 / total.max(hero.max_health as i64);
        fill_rect(&mut img, bar_x, bar_y, hp_w, bar_h, [40, 200, 60]);
        fill_rect(&mut img, bar_x + hp_w, bar_y, armor_w, bar_h, [170, 170, 170]);
        let power_color = if hero.hero_power_exhausted { [70, 70, 70] } else { [60, 140, 230] };
        let hp = geom.hero_power_button();
        draw_card(&mut img, hp, scaled(40.0, sx), scaled(40.0, sy), power_color, false);
    }

    // Gold pips (bottom right) and tavern tier pips (top left).
    let pip = scaled(16.0, sx);
    for i in 0..state.max_gold.clamp(0, 10) as i64 {
        let color = if i < state.gold as i64 { [250, 200, 40] } else { [80, 70, 40] };
        fill_rect(&mut img, scaled(900.0, sx) + i * (pip + 4), scaled(690.0, sy), pip, pip, color);
    }
    for i in 0..state.tavern_tier.clamp(0, 6) as i64 {
        fill_rect(&mut img, scaled(20.0, sx) + i * (pip + 4), scaled(20.0, sy), pip, pip, [180, 90, 220]);
    }
    // Turn progress strip along the top edge.
    let turn_w = (width as i64 * state.turn.min(20) as i64) / 20;
    fill_rect(&mut img, 0, 0, turn_w, scaled(6.0, sy), [220, 220, 220]);
    if let Some(place) = state.placement {
        let w = width as i64 * (9 - place as i64) / 8;
        fill_rect(&mut img, 0, height as i64 - scaled(8.0, sy), w, scaled(8.0, sy), [255, 215, 0]);
    }
    img
}
