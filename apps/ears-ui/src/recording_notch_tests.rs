use super::*;

#[test]
fn opt_in_and_global_disable_win_without_requiring_engine_state() {
    let mut config = OverlayConfig::default();
    assert!(!enabled(&config, true));
    config.recording_notch = true;
    assert!(enabled(&config, true));
    assert!(!enabled(&config, false));
    config.enabled = false;
    assert!(!enabled(&config, true));
}

#[test]
fn temporary_top_notch_does_not_mutate_saved_placement_or_appearance() {
    let config = OverlayConfig {
        recording_notch: true,
        anchor: OverlayAnchor::Bottom,
        island_mode: false,
        offset_x: 17.0,
        offset_y: 9.0,
        margin: 25.0,
        ..OverlayConfig::default()
    };
    let before = serde_json::to_value(&config).unwrap();
    let view = effective(&config, true);
    assert_eq!(view.anchor, OverlayAnchor::Top);
    assert!(view.island_mode);
    assert_eq!((view.offset_x, view.offset_y, view.margin), (0.0, 0.0, 0.0));
    assert_eq!(view.appearance, config.appearance);
    assert_eq!(serde_json::to_value(&config).unwrap(), before);
    let mut off = config.clone();
    off.recording_notch = false;
    let restored = effective(&off, true);
    assert_eq!(restored.anchor, OverlayAnchor::Bottom);
    assert!(!restored.island_mode);
    assert_eq!(
        (restored.offset_x, restored.offset_y, restored.margin),
        (17.0, 9.0, 25.0)
    );
    assert_eq!(
        serde_json::to_value(effective(&config, false).as_ref()).unwrap(),
        before
    );
}

#[test]
fn real_cutout_is_matched_and_external_display_uses_existing_fixture_geometry() {
    let hardware = Notch {
        width: 207.0,
        height: 36.0,
    };
    assert_eq!(geometry(Some(hardware), 1728.0), Some(hardware));
    assert_eq!(
        geometry(None, 1920.0),
        Some(Notch {
            width: 185.0,
            height: 32.0
        })
    );
    for width in [f32::NAN, 0.0, 639.0] {
        assert!(geometry(None, width).is_none());
    }
    assert_eq!(
        geometry(
            Some(Notch {
                width: f32::NAN,
                height: 32.0
            }),
            1920.0
        ),
        geometry(None, 1920.0)
    );
}

#[test]
fn all_attached_displays_are_planned_and_toggle_or_detach_removes_them() {
    let screen = |x| Bounds::new(point(px(x), px(0.0)), size(px(1920.0), px(1080.0)));
    let screens = vec![
        (
            1,
            screen(0.0),
            Some(Notch {
                width: 207.0,
                height: 36.0,
            }),
        ),
        (2, screen(-1920.0), None),
    ];
    let both = placements(true, screens.clone());
    assert_eq!(both.len(), 2);
    assert_eq!(both[&1].notch.width, 207.0);
    assert_eq!(both[&2].notch.width, 185.0);
    assert_eq!(placements(true, screens[..1].to_vec()).len(), 1);
    assert!(placements(false, screens).is_empty());
}

fn plan(id_width: f32, x: f32, notch: Notch) -> Placement {
    Placement {
        bounds: Bounds::new(point(px(x), px(0.0)), size(px(id_width), px(1080.0))),
        notch,
    }
}

fn external() -> Notch {
    Notch {
        width: 185.0,
        height: 32.0,
    }
}

fn builtin() -> Notch {
    Notch {
        width: 207.0,
        height: 38.0,
    }
}

/// trx-pttz regression: a retained replica whose native origin drifted while
/// the cached plan still matches must be moved back in place, never replaced
/// by a duplicate window and never left adrift.
#[test]
fn retained_replica_is_recentred_when_the_native_frame_drifts() {
    let cached = plan(1800.0, 2048.0, builtin());
    let desired = cached.clone();
    // AppKit coords: built-in 1800x1169 at (2048,-200), window 640x38 at top.
    let target = centred_origin((2048.0, -200.0), (1800.0, 1169.0), (640.0, 38.0));
    assert_eq!(target, (2628.0, 931.0));
    // The drift the owner measured: the panel stayed over the external display.
    let drifted = (2080.0, 1082.0);
    assert_eq!(
        retained_action(&cached, &desired, Some(drifted), Some(target)),
        Retained::Recentre
    );
    // Already in place: no setFrameOrigin on a steady sync.
    assert_eq!(
        retained_action(&cached, &desired, Some(target), Some(target)),
        Retained::Keep
    );
    // Sub-point rounding is noise, not drift.
    assert_eq!(
        retained_action(
            &cached,
            &desired,
            Some((target.0 + 0.25, target.1 - 0.25)),
            Some(target)
        ),
        Retained::Keep
    );
    assert_eq!(
        retained_action(
            &cached,
            &desired,
            Some((target.0 + 0.75, target.1)),
            Some(target)
        ),
        Retained::Recentre
    );
}

#[test]
fn unknown_native_origin_keeps_the_plan_instead_of_moving_blind() {
    let cached = plan(1800.0, 2048.0, external());
    let target = centred_origin((0.0, 0.0), (1920.0, 1080.0), (640.0, 32.0));
    for (actual, target) in [(None, Some(target)), (Some((1.0, 2.0)), None), (None, None)] {
        assert_eq!(
            retained_action(&cached, &cached, actual, target),
            Retained::Keep
        );
    }
    // A topology change that moved the display keeps the same cutout: the
    // window is recentred in place, never rebuilt into a duplicate.
    let moved = plan(1800.0, -1800.0, external());
    assert_eq!(
        retained_action(&cached, &moved, Some((300.0, 40.0)), Some(target)),
        Retained::Recentre
    );
}

#[test]
fn changed_cutout_rebuilds_but_a_new_primary_does_not() {
    let cached = plan(1800.0, 0.0, builtin());
    // Real notch replaced by the external fixture geometry (or the reverse):
    // the painted shape and window height change, so the window is rebuilt.
    let external_plan = plan(1800.0, 0.0, external());
    assert_eq!(
        retained_action(&cached, &external_plan, Some((1.0, 1.0)), Some((1.0, 1.0))),
        Retained::Rebuild
    );
    // Same cutout, already at its target after a primary swap: nothing to do.
    let target = centred_origin((0.0, 0.0), (1800.0, 1169.0), (640.0, 38.0));
    assert_eq!(
        retained_action(&cached, &cached, Some(target), Some(target)),
        Retained::Keep
    );
}

/// Topology matrix from the issue: built-in right/left/above/below primary,
/// primary swaps, disconnect/reconnect, mixed scales and real-notch vs
/// external dimensions. Expected origins are the AppKit ones the owner
/// measured.
#[test]
fn centred_origin_covers_display_topologies() {
    let window = (640.0, 38.0);
    // Owner's case: built-in to the right of the external primary.
    assert_eq!(
        centred_origin((2048.0, -200.0), (1800.0, 1169.0), window),
        (2628.0, 931.0)
    );
    // Built-in to the left of primary.
    assert_eq!(
        centred_origin((-1800.0, -200.0), (1800.0, 1169.0), window),
        (-1220.0, 931.0)
    );
    // Above primary.
    assert_eq!(
        centred_origin((0.0, 1080.0), (1800.0, 1169.0), window),
        (580.0, 2211.0)
    );
    // Below primary.
    assert_eq!(
        centred_origin((0.0, -1169.0), (1800.0, 1169.0), window),
        (580.0, -38.0)
    );
    // Primary swap: the same screen at (0,0) with the same size is unchanged.
    assert_eq!(
        centred_origin((0.0, 0.0), (1800.0, 1169.0), window),
        (580.0, 1131.0)
    );
    // External 2048x1152 with the 185x32 fixture: same centring rule.
    assert_eq!(
        centred_origin((0.0, 0.0), (2048.0, 1152.0), (640.0, 32.0)),
        (704.0, 1120.0)
    );
    // Mixed scale does not change logical points, only the window's height.
    assert_eq!(
        centred_origin((0.0, 0.0), (1512.0, 982.0), (640.0, 32.0)),
        (436.0, 950.0)
    );
    // A screen narrower than the window cannot centre sensibly; the guard is
    // in geometry(), so assert the helper is honest rather than panicking.
    assert_eq!(
        centred_origin((0.0, 0.0), (500.0, 400.0), (640.0, 32.0)),
        (-70.0, 368.0)
    );
}

/// trx-pttz: untracked GPUI `ReplicaView` windows are selected for safe
/// `remove_window()` cleanup while tracked replicas and non-replica windows
/// (island, settings, previews) are left untouched.
#[test]
fn sweep_selects_only_untracked_replica_windows() {
    let open = [
        (10_u64, true),  // tracked built-in replica
        (11_u64, true),  // tracked external replica
        (12_u64, true),  // untracked stray replica
        (13_u64, false), // live island / settings / preview
    ];
    assert_eq!(untracked_replica_ids(open, &[10, 11]), vec![12]);
    assert!(untracked_replica_ids(open, &[10, 11, 12]).is_empty());
    // When recording_notch is disabled, tracked is empty: every remaining
    // replica is selected, never a non-replica window.
    assert_eq!(untracked_replica_ids(open, &[]), vec![10, 11, 12]);
}
