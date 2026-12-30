//! Opt-in, recordable camera silhouette. No recorder, capture state or input hooks.
//! Passive replicas exist on every attached display, independent of the live HUD.
use crate::{
    config::{OverlayAnchor, OverlayConfig},
    overlay,
    platform::{self, Notch},
};
use gpui::{
    App, AppContext, BorrowAppContext, Bounds, Context, Global, IntoElement, ParentElement, Pixels,
    Render, Styled, Window, WindowBackgroundAppearance, WindowBounds, WindowHandle, WindowKind,
    WindowOptions, div, point, px, size,
};
use std::{borrow::Cow, collections::BTreeMap};

pub fn enabled(config: &OverlayConfig, supported: bool) -> bool {
    supported && config.enabled && config.recording_notch
}

/// An effective presentation, never a write to saved anchor/island/drag choices.
pub fn effective(config: &OverlayConfig, supported: bool) -> Cow<'_, OverlayConfig> {
    if !enabled(config, supported) {
        return Cow::Borrowed(config);
    }
    let mut effective = config.clone();
    effective.anchor = OverlayAnchor::Top;
    effective.margin = 0.0;
    effective.island_mode = true;
    effective.offset_x = 0.0;
    effective.offset_y = 0.0;
    Cow::Owned(effective)
}

/// Match the real cutout; otherwise reuse the accepted synthetic Mac notch.
pub fn geometry(hardware: Option<Notch>, screen_width: f32) -> Option<Notch> {
    if !screen_width.is_finite() || screen_width < overlay::WIN_W {
        return None;
    }
    if let Some(notch) = hardware.filter(|n| {
        n.width.is_finite()
            && n.height.is_finite()
            && n.width > 0.0
            && n.width <= overlay::WIN_W
            && n.width <= screen_width
            && n.height > 0.0
            && n.height <= 100.0
    }) {
        return Some(notch);
    }
    Some(Notch {
        width: 185.0,
        height: 32.0,
    })
}

#[derive(Clone, PartialEq)]
struct Placement {
    bounds: Bounds<Pixels>,
    notch: Notch,
}
struct Replica {
    placement: Placement,
    handle: WindowHandle<ReplicaView>,
}
#[derive(Default)]
struct Replicas(BTreeMap<u32, Replica>);
impl Global for Replicas {}

/// Origin comparisons are in logical points, so sub-pixel differences are
/// rounding noise. Anything larger is a real move.
const ORIGIN_TOLERANCE: f32 = 0.5;

/// AppKit origin for a top-centred replica. AppKit's y axis points up, so
/// "top" is the screen's upper edge minus the window height. Shared with the
/// native positioning path so the plan and the app cannot disagree.
pub(crate) fn centred_origin(
    screen_origin: (f32, f32),
    screen_size: (f32, f32),
    window_size: (f32, f32),
) -> (f32, f32) {
    (
        screen_origin.0 + (screen_size.0 - window_size.0) / 2.0,
        screen_origin.1 + screen_size.1 - window_size.1,
    )
}

fn same_origin(a: (f32, f32), b: (f32, f32)) -> bool {
    (a.0 - b.0).abs() <= ORIGIN_TOLERANCE && (a.1 - b.1).abs() <= ORIGIN_TOLERANCE
}

/// Field diagnosis switch: `EARS_NOTCH_TRACE=1` prints the reconciliation
/// decision per display, including the live native frame. Silent otherwise.
fn trace_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var_os("EARS_NOTCH_TRACE").is_some_and(|value| value != "0"))
}

fn trace(args: std::fmt::Arguments<'_>) {
    if trace_enabled() {
        eprintln!("[notch] {args}");
    }
}

/// What `sync` does with a replica it already retains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Retained {
    /// Plan and native frame agree: touch nothing, so a steady sync never
    /// issues a `setFrameOrigin`.
    Keep,
    /// Same replica, wrong place: a topology change moved the panel while the
    /// cached plan still matched (trx-pttz). Move it back in place; a
    /// duplicate window must never be spawned to fix a position.
    Recentre,
    /// The cutout itself changed, or the window is gone: rebuild in place.
    Rebuild,
}

/// Decide for one display that already has a replica. `actual` is the
/// window's real native origin, `target` the origin it belongs at; both
/// `None` when the platform cannot observe them (non-macOS), which never
/// triggers a move.
fn retained_action(
    cached: &Placement,
    desired: &Placement,
    actual: Option<(f32, f32)>,
    target: Option<(f32, f32)>,
) -> Retained {
    if cached.notch != desired.notch {
        return Retained::Rebuild;
    }
    match (actual, target) {
        (Some(actual), Some(target)) if !same_origin(actual, target) => Retained::Recentre,
        _ => Retained::Keep,
    }
}

fn placements(
    allowed: bool,
    screens: impl IntoIterator<Item = (u32, Bounds<Pixels>, Option<Notch>)>,
) -> BTreeMap<u32, Placement> {
    if !allowed {
        return BTreeMap::new();
    }
    screens
        .into_iter()
        .filter_map(|(id, bounds, hardware)| {
            geometry(hardware, f32::from(bounds.size.width))
                .map(|notch| (id, Placement { bounds, notch }))
        })
        .collect()
}

pub fn sync(config: &OverlayConfig, cx: &mut App) {
    let enabled = enabled(config, platform::passive_previews_supported());
    if !cx.has_global::<Replicas>() {
        if !enabled {
            return;
        }
        cx.set_global(Replicas::default());
    }
    let displays = cx.displays();
    let desired = placements(
        enabled,
        displays.iter().map(|display| {
            let id = u32::from(display.id());
            (id, display.bounds(), platform::notch(id))
        }),
    );
    trace(format_args!(
        "sync enabled={enabled} displays={} desired={:?}",
        displays.len(),
        desired
            .iter()
            .map(|(id, p)| (
                id,
                (
                    f32::from(p.bounds.origin.x),
                    f32::from(p.bounds.origin.y),
                    f32::from(p.bounds.size.width),
                    f32::from(p.bounds.size.height),
                    p.notch.width,
                    p.notch.height,
                )
            ))
            .collect::<Vec<_>>()
    ));
    cx.update_global::<Replicas, _>(|replicas, cx| {
        let stale: Vec<_> = replicas
            .0
            .keys()
            .filter(|id| !desired.contains_key(id))
            .copied()
            .collect();
        for id in stale {
            remove(replicas.0.remove(&id), cx);
        }
        for display in displays {
            let id = u32::from(display.id());
            let Some(placement) = desired.get(&id) else {
                continue;
            };
            // Where the retained window really is, not where the plan says it
            // is: a display topology change can move an AppKit panel without
            // changing the cached plan, which used to leave a stray copy over
            // the external display (trx-pttz).
            let observed = replicas.0.get(&id).map(|replica| {
                let handle = replica.handle;
                let cached = replica.placement.clone();
                let seen = handle
                    .update(cx, |_, window, _| {
                        (
                            platform::window_origin(window),
                            platform::preview_target_origin(window, id),
                        )
                    })
                    .ok();
                (cached, handle, seen)
            });
            match observed {
                Some((cached, handle, Some((actual, target)))) => {
                    let action = retained_action(&cached, placement, actual, target);
                    trace(format_args!(
                        "display={id} cached_notch={}x{} desired_notch={}x{} \
                         actual={actual:?} target={target:?} action={action:?}",
                        cached.notch.width,
                        cached.notch.height,
                        placement.notch.width,
                        placement.notch.height
                    ));
                    match action {
                        Retained::Keep => {
                            if let Some(replica) = replicas.0.get_mut(&id) {
                                replica.placement = placement.clone();
                            }
                            continue;
                        }
                        Retained::Recentre => {
                            let recentred = handle
                                .update(cx, |_, window, _| platform::recentre_preview(window, id))
                                .unwrap_or(false);
                            trace(format_args!(
                                "display={id} recentre applied={recentred} \
                                 after={:?}",
                                handle
                                    .update(cx, |_, window, _| platform::window_origin(window))
                                    .ok()
                                    .flatten()
                            ));
                            if recentred {
                                if let Some(replica) = replicas.0.get_mut(&id) {
                                    replica.placement = placement.clone();
                                }
                                continue;
                            }
                        }
                        Retained::Rebuild => {}
                    }
                }
                // Window unobservable or gone: the rebuild path below is the
                // only honest recovery.
                Some((_, _, None)) => trace(format_args!("display={id} unobservable: rebuild")),
                None => trace(format_args!("display={id} no replica: open")),
            }
            remove(replicas.0.remove(&id), cx);
            if let Some(handle) = open(display.id(), placement, cx) {
                replicas.0.insert(
                    id,
                    Replica {
                        placement: placement.clone(),
                        handle,
                    },
                );
            }
        }
        // Close any ReplicaView window GPUI still holds that is no longer in
        // `replicas`. Always go through GPUI's `remove_window()` (never call
        // native `NSWindow::close()` synchronously inside `App::update`):
        // GPUI's `MacWindow::drop` defers AppKit's `close` to the next
        // executor turn so its `close_callback` cannot re-enter `App::update`
        // (`RefCell already borrowed` inside `extern "C" fn close_window` ->
        // abort). Matching by `ReplicaView` type also excludes island,
        // settings and preview windows without size heuristics.
        let tracked: Vec<gpui::WindowId> = replicas
            .0
            .values()
            .map(|replica| gpui::AnyWindowHandle::from(replica.handle).window_id())
            .collect();
        let closed = close_untracked_gpui_replicas(&tracked, cx);
        if closed > 0 {
            eprintln!("ears-ui: closed {closed} untracked recording-notch replica(s)");
        }
    });
}

fn untracked_replica_ids<Id: Copy + PartialEq>(
    open: impl IntoIterator<Item = (Id, bool)>,
    tracked: &[Id],
) -> Vec<Id> {
    open.into_iter()
        .filter_map(|(id, is_replica)| (is_replica && !tracked.contains(&id)).then_some(id))
        .collect()
}

fn close_untracked_gpui_replicas(tracked: &[gpui::WindowId], cx: &mut App) -> usize {
    let open = cx.windows();
    let to_close = untracked_replica_ids(
        open.iter().map(|handle| {
            (
                handle.window_id(),
                handle.downcast::<ReplicaView>().is_some(),
            )
        }),
        tracked,
    );
    let mut closed = 0;
    for handle in open {
        if !to_close.contains(&handle.window_id()) {
            continue;
        }
        if let Some(replica) = handle.downcast::<ReplicaView>() {
            let _ = replica.update(cx, |_, window, _| window.remove_window());
            closed += 1;
        }
    }
    closed
}
fn open(
    display: gpui::DisplayId,
    placement: &Placement,
    cx: &mut App,
) -> Option<WindowHandle<ReplicaView>> {
    let x = (f32::from(placement.bounds.size.width) - overlay::WIN_W) / 2.0;
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(Bounds::new(
            point(px(x), px(0.0)),
            size(px(overlay::WIN_W), px(placement.notch.height)),
        ))),
        display_id: Some(display),
        titlebar: None,
        focus: false,
        show: true,
        kind: WindowKind::PopUp,
        is_movable: false,
        is_resizable: false,
        is_minimizable: false,
        window_background: WindowBackgroundAppearance::Transparent,
        app_id: Some("dev.byteowlz.ears-ui.recording-notch".into()),
        ..Default::default()
    };
    let handle = match cx.open_window(options, |window, cx| {
        platform::prepare_overlay_panel(window);
        platform::set_click_through(window, true);
        cx.new(|_| ReplicaView(placement.notch))
    }) {
        Ok(handle) => handle,
        Err(error) => {
            eprintln!("ears-ui: recording notch unavailable: {error:#}");
            return None;
        }
    };
    let positioned = handle
        .update(cx, |_, window, _| {
            platform::position_preview(window, u32::from(display), x, 0.0)
        })
        .unwrap_or(false);
    if !positioned {
        let _ = handle.update(cx, |_, window, _| window.remove_window());
        return None;
    }
    Some(handle)
}

fn remove(replica: Option<Replica>, cx: &mut App) {
    if let Some(replica) = replica {
        let _ = replica
            .handle
            .update(cx, |_, window, _| window.remove_window());
    }
}

struct ReplicaView(Notch);
impl Render for ReplicaView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let notch = self.0;
        div()
            .size_full()
            .relative()
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left(px((overlay::WIN_W - notch.width) / 2.0))
                    .w(px(notch.width))
                    .h(px(notch.height))
                    .rounded_bl(px(notch.height * 0.35))
                    .rounded_br(px(notch.height * 0.35))
                    .bg(gpui::black()),
            )
            .child(overlay::notch_throats(notch.width, notch.height))
    }
}

#[cfg(test)]
#[path = "recording_notch_tests.rs"]
mod tests;
