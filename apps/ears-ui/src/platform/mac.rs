//! macOS shim: everything goes through public AppKit API (objc2), no private
//! symbols. See docs/DYNAMIC_ISLAND_SPIKE.md for the reasoning.

#[path = "mac_input.rs"]
mod input;
pub use input::set_overlay_input_shape;
#[path = "mac_frames.rs"]
mod frames;
pub use frames::PreviewFrames;
#[path = "mac_settings.rs"]
mod settings;
pub use settings::SettingsButtons;

pub fn preview_frames(display: u32, callback: impl Fn() + 'static) -> Option<PreviewFrames> {
    let screen = screen_for(display)?;
    frames::start(&screen, callback)
}

use super::Notch;
use gpui::Window;
use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2_app_kit::NSApplication;
use objc2_app_kit::NSApplicationActivationPolicy;
use objc2_app_kit::NSColor;
use objc2_app_kit::NSColorSpace;
use objc2_app_kit::NSEvent;
use objc2_app_kit::NSScreen;
use objc2_app_kit::NSView;
use objc2_app_kit::NSWindow;
use objc2_app_kit::NSWindowStyleMask;
use objc2_app_kit::NSWorkspace;
use objc2_foundation::NSNumber;
use objc2_foundation::NSPoint;
use objc2_foundation::NSString;
use raw_window_handle::HasWindowHandle;
use raw_window_handle::RawWindowHandle;

fn mtm() -> MainThreadMarker {
    MainThreadMarker::new().expect("ears-ui platform calls run on the main thread")
}

/// Hide the Dock icon and app switcher entry; the app lives in the menu bar.
pub fn set_accessory_policy() {
    let app = NSApplication::sharedApplication(mtm());
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
}

/// Bring the app forward when a regular window (settings) opens.
pub fn activate_app() {
    let app = NSApplication::sharedApplication(mtm());
    #[allow(deprecated)]
    app.activateIgnoringOtherApps(true);
}

pub fn reduce_motion() -> bool {
    NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion()
}

/// Dynamic AppKit colours resolved in sRGB; no fixed mockup palette.
pub fn system_indicator_colors() -> Option<[crate::theme::Color; 6]> {
    let space = NSColorSpace::sRGBColorSpace();
    let convert = |color: Retained<NSColor>| {
        let color = color.colorUsingColorSpace(&space)?;
        Some(crate::theme::Color {
            r: color.redComponent() as f32,
            g: color.greenComponent() as f32,
            b: color.blueComponent() as f32,
            a: 1.0,
        })
    };
    Some([
        convert(NSColor::labelColor())?,
        convert(NSColor::controlAccentColor())?,
        convert(NSColor::systemBlueColor())?,
        convert(NSColor::systemPurpleColor())?,
        convert(NSColor::systemGreenColor())?,
        convert(NSColor::systemRedColor())?,
    ])
}

fn screen_number(screen: &NSScreen) -> Option<u32> {
    let description = screen.deviceDescription();
    let key = NSString::from_str("NSScreenNumber");
    let value = description.objectForKey(&key)?;
    let number = value.downcast_ref::<NSNumber>()?;
    Some(number.as_u32())
}

fn screen_for(display: u32) -> Option<Retained<NSScreen>> {
    NSScreen::screens(mtm())
        .iter()
        .find(|s| screen_number(s) == Some(display))
}

/// CGDirectDisplayID of the screen under the mouse cursor.
pub fn cursor_display() -> Option<u32> {
    let point = NSEvent::mouseLocation();
    NSScreen::screens(mtm()).iter().find_map(|screen| {
        let frame = screen.frame();
        let inside = point.x >= frame.origin.x
            && point.x < frame.origin.x + frame.size.width
            && point.y >= frame.origin.y
            && point.y < frame.origin.y + frame.size.height;
        if inside { screen_number(&screen) } else { None }
    })
}

/// Height of the menu bar on the given display (0 when hidden).
pub fn menu_bar_height(display: u32) -> f32 {
    let Some(screen) = screen_for(display) else {
        return 0.0;
    };
    let frame = screen.frame();
    let visible = screen.visibleFrame();
    let top = frame.origin.y + frame.size.height;
    let visible_top = visible.origin.y + visible.size.height;
    (top - visible_top).max(0.0) as f32
}

/// Camera notch geometry, if this display has one. Uses
/// `safeAreaInsets` (height) and the auxiliary top areas (width).
pub fn notch(display: u32) -> Option<Notch> {
    let screen = screen_for(display)?;
    let insets = screen.safeAreaInsets();
    if insets.top <= 0.0 {
        return None;
    }
    let frame = screen.frame();
    let left = screen.auxiliaryTopLeftArea();
    let right = screen.auxiliaryTopRightArea();
    let width = (frame.size.width - left.size.width - right.size.width).max(0.0);
    if width <= 0.0 {
        return None;
    }
    Some(Notch {
        width: width as f32,
        height: insets.top as f32,
    })
}

/// The NSWindow behind a GPUI window.
pub fn ns_window(window: &Window) -> Option<Retained<NSWindow>> {
    let handle = HasWindowHandle::window_handle(window).ok()?;
    match handle.as_raw() {
        RawWindowHandle::AppKit(h) => {
            let view = h.ns_view.as_ptr() as *mut NSView;
            // SAFETY: GPUI hands us a live NSView pointer for this window.
            let view = unsafe { &*view };
            view.window()
        }
        _ => None,
    }
}

pub fn request_redraw(window: &Window) {
    if let Ok(handle) = HasWindowHandle::window_handle(window) {
        if let RawWindowHandle::AppKit(handle) = handle.as_raw() {
            // SAFETY: GPUI owns this live NSView for the duration of the callback.
            unsafe { &*(handle.ns_view.as_ptr() as *mut NSView) }.setNeedsDisplay(true);
        }
    }
}

/// Configure a NEW popup. Never explicitly set false: AppKit then captures
/// the entire rectangle instead of honoring transparent pixels. To return
/// from full click-through to alpha-based input, OverlayManager recreates it.
pub fn set_click_through(window: &Window, on: bool) {
    if on {
        if let Some(ns) = ns_window(window) {
            ns.setIgnoresMouseEvents(true);
        }
    }
}

#[allow(dead_code)]
pub fn set_window_alpha(window: &Window, alpha: f32) {
    if let Some(ns) = ns_window(window) {
        ns.setAlphaValue(alpha as f64);
    }
}

/// Mouse position in AppKit screen coordinates (origin bottom-left).
pub fn mouse_screen_position() -> Option<(f32, f32)> {
    let p = NSEvent::mouseLocation();
    Some((p.x as f32, p.y as f32))
}

pub fn passive_previews_supported() -> bool {
    true
}

/// One snapshot in display-local, top-left logical coordinates. Not a caret lookup.
pub fn cursor_on_display(display: u32) -> Option<(f32, f32)> {
    let screen = screen_for(display)?;
    let frame = screen.frame();
    let p = NSEvent::mouseLocation();
    Some((
        (p.x - frame.origin.x) as f32,
        (frame.origin.y + frame.size.height - p.y) as f32,
    ))
}

pub fn position_preview(window: &Window, display: u32, x: f32, y: f32) -> bool {
    position_from_top(window, display, Some(x), y)
}

/// AppKit origin this replica belongs at: top-centred on its own display,
/// computed from the live `NSScreen` rather than cached display bounds.
/// `None` when the display or the native window cannot be read.
pub fn preview_target_origin(window: &Window, display: u32) -> Option<(f32, f32)> {
    let screen = screen_for(display)?.frame();
    let frame = ns_window(window)?.frame();
    Some(crate::recording_notch::centred_origin(
        (screen.origin.x as f32, screen.origin.y as f32),
        (screen.size.width as f32, screen.size.height as f32),
        (frame.size.width as f32, frame.size.height as f32),
    ))
}

/// Put a retained replica back where it belongs after a display topology
/// change moved it. Returns false when the target cannot be determined, so
/// the caller can rebuild instead of leaving it adrift.
pub fn recentre_preview(window: &Window, display: u32) -> bool {
    let (Some(ns), Some(target)) = (ns_window(window), preview_target_origin(window, display))
    else {
        return false;
    };
    ns.setFrameOrigin(NSPoint::new(target.0 as f64, target.1 as f64));
    true
}

fn position_from_top(window: &Window, display: u32, x: Option<f32>, top: f32) -> bool {
    let (Some(screen), Some(ns)) = (screen_for(display), ns_window(window)) else {
        return false;
    };
    let screen = screen.frame();
    let frame = ns.frame();
    ns.setFrameOrigin(NSPoint::new(
        x.map_or(frame.origin.x, |x| screen.origin.x + f64::from(x)),
        screen.origin.y + screen.size.height - frame.size.height - f64::from(top),
    ));
    true
}

/// Window frame origin in AppKit screen coordinates.
pub fn window_origin(window: &Window) -> Option<(f32, f32)> {
    let ns = ns_window(window)?;
    let frame = ns.frame();
    Some((frame.origin.x as f32, frame.origin.y as f32))
}

pub fn set_window_origin(window: &Window, x: f32, y: f32) {
    if let Some(ns) = ns_window(window) {
        ns.setFrameOrigin(NSPoint::new(x as f64, y as f64));
    }
}

/// GPUI's `start_window_move` is a no-op on macOS; the overlay drags the
/// window itself. Returns false so callers fall back to manual dragging.
pub fn start_native_drag(_window: &Window) -> bool {
    false
}

/// Position an already borderless attached island at the true screen edge.
pub fn pin_to_screen_top(window: &Window, display: u32, offset: f32) {
    position_from_top(window, display, None, offset);
}

/// No native titlebar/frame. Settings owns etched native window controls in
/// a container anchored to the projected receiver header, not the window edge.
pub fn prepare_settings_window(window: &Window) {
    prepare_overlay_panel(window);
    if let Some(ns) = ns_window(window) {
        ns.setStyleMask(
            ns.styleMask()
                | NSWindowStyleMask::Resizable
                | NSWindowStyleMask::Miniaturizable
                | NSWindowStyleMask::Closable,
        );
    }
}

/// GPUI's transparent popup retains titled chrome; it must not outline the
/// entire large window. The floating pill supplies its own local shadow.
pub fn prepare_overlay_panel(window: &Window) {
    if let Some(ns) = ns_window(window) {
        let mut mask = ns.styleMask();
        mask.remove(NSWindowStyleMask::Titled | NSWindowStyleMask::FullSizeContentView);
        ns.setStyleMask(mask);
        ns.setHasShadow(false);
        // GPUI uses alpha 0.0001 to stabilize native shadows. We disable that
        // shadow, and must use true zero-alpha for WindowServer hit testing.
        ns.setOpaque(false);
        ns.setBackgroundColor(Some(&NSColor::clearColor()));
    }
}
