//! Linux / Windows shim. Most island niceties degrade gracefully here:
//! no notch, no click-through toggle at runtime, dragging goes through the
//! compositor via GPUI's `start_window_move`.

use super::Notch;
use gpui::Window;

pub fn set_accessory_policy() {}

pub fn activate_app() {}

pub fn system_indicator_colors() -> Option<[crate::theme::Color; 6]> {
    None
}

pub fn reduce_motion() -> bool {
    // GTK: gtk-enable-animations; Windows: SPI_GETCLIENTAREAANIMATION.
    // Neither is worth a dependency yet; the ui.toml switch covers it.
    false
}

pub fn cursor_display() -> Option<u32> {
    None
}

pub fn menu_bar_height(_display: u32) -> f32 {
    0.0
}

pub fn notch(_display: u32) -> Option<Notch> {
    None
}

pub fn request_redraw(_window: &Window) {}

pub fn set_click_through(_window: &Window, _on: bool) {}

pub fn set_window_alpha(_window: &Window, _alpha: f32) {}

pub struct PreviewFrames;
pub fn preview_frames(_display: u32, _callback: impl Fn() + 'static) -> Option<PreviewFrames> {
    None
}

pub fn passive_previews_supported() -> bool {
    false
}
pub fn cursor_on_display(_display: u32) -> Option<(f32, f32)> {
    None
}
pub fn position_preview(_window: &Window, _display: u32, _x: f32, _y: f32) -> bool {
    false
}

/// No native frame to observe off macOS: reconciliation keeps the cached
/// plan instead of moving windows blind.
pub fn preview_target_origin(_window: &Window, _display: u32) -> Option<(f32, f32)> {
    None
}

pub fn recentre_preview(_window: &Window, _display: u32) -> bool {
    false
}

pub fn mouse_screen_position() -> Option<(f32, f32)> {
    None
}

pub fn window_origin(_window: &Window) -> Option<(f32, f32)> {
    None
}

pub fn set_window_origin(_window: &Window, _x: f32, _y: f32) {}

pub fn start_native_drag(window: &Window) -> bool {
    window.start_window_move();
    true
}

pub fn pin_to_screen_top(_window: &Window, _display: u32, _offset: f32) {}

pub fn prepare_overlay_panel(_window: &Window) {}

pub fn prepare_settings_window(_window: &Window) {}
