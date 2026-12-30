//! Non-engine CLI paths. Preview modifiers never fall through to microphone startup.
use crate::{
    config::{OverlayFont, PreviewPlacement, TranscriptStyle, UiConfig},
    presentation,
};
use gpui::Application;
/// Hyprland rules for the floating island and the Settings window. GPUI's
/// Wayland backend uses ordinary toplevels, so a tiling compositor needs these
/// rules to float, unframe and pin the island instead of tiling it.
pub const LINUX_WINDOW_RULES: &str = "\
# eaRS on Hyprland (append to ~/.config/hypr/hyprland.conf, then `hyprctl reload`)
# The island: float, no frame/shadow, never take focus, stay on top.
windowrulev2 = float,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = noborder,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = noshadow,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = noinitialfocus,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = pin,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = size 640 110,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
windowrulev2 = move 0 0,class:^(dev\\.byteowlz\\.ears-ui\\.island)$
# Settings: a floating dialog rather than a tiled pane.
windowrulev2 = float,class:^(dev\\.byteowlz\\.ears-ui)$
windowrulev2 = center,class:^(dev\\.byteowlz\\.ears-ui)$
";

const OPTIONS: &[&str] = &[
    "--build-info",
    "--linux-window-rules",
    "--input-devices",
    "--settings",
    "--shortcuts",
    "--set-shortcuts",
    "--shortcuts-schema",
    "--setup",
    "--no-overlay",
    "--preview-settings",
    "--preview-settings-device",
    "--edit-settings-layout",
    "--preview-settings-shortcuts",
    "--preview-settings-mic-empty",
    "--preview-settings-mic-missing",
    "--preview-settings-appearance",
    "--preview-settings-voice",
    "--preview-settings-speaker",
    "--preview-settings-minimum",
    "--preview-settings-light",
    "--preview-settings-wide",
    "--preview-synthetic-expanded",
    "--preview-oqtopus-reduced",
    "--preview-oqtopus",
    "--preview-parametric-override",
    "--preview-parametric",
    "--preview-waveform",
    "--preview-parametric-reduced",
    "--preview-floating",
    "--preview-click",
    "--preview-hit-test",
    "--preview-placement",
    "--preview-synthetic",
    "--preview-word",
    "--preview-black",
    "--preview-compact",
    "--preview-layout-report",
    "--preview-subtitle",
    "--preview-cursor",
    "--preview-recording-notch",
    "--preview-recording-notch-active",
    "--preview-departure",
    "--preview-jetbrains",
    "--overlay-config",
    "--overlay-schema",
    "--overlay-font-check",
];

fn unknown(args: &[String]) -> Option<&str> {
    args.iter()
        .map(String::as_str)
        .find(|arg| !OPTIONS.contains(arg))
}
pub fn handle(args: &[String]) -> bool {
    if let Some(arg) = unknown(args) {
        eprintln!("ears-ui: unknown option {arg}; use --help");
        std::process::exit(2);
    }
    if crate::settings::shortcuts_cli(args) {
        return true;
    }
    if args.iter().any(|a| a == "--build-info") {
        let mut info = ears::build_info::json();
        info["ui_version"] = env!("CARGO_PKG_VERSION").into();
        info["experimental_overlays"] = cfg!(feature = "experimental-overlays").into();
        info["renderer"] = if cfg!(feature = "experimental-overlays") {
            "experimental"
        } else {
            "accepted-e034c69f"
        }
        .into();
        println!(
            "{}",
            serde_json::to_string_pretty(&info).expect("static build information")
        );
        return true;
    }
    if args.iter().any(|a| a == "--linux-window-rules") {
        print!("{LINUX_WINDOW_RULES}");
        return true;
    }
    if args.iter().any(|a| a == "--input-devices") {
        match ears::audio::input_devices()
            .and_then(|devices| Ok(serde_json::to_string_pretty(&devices)?))
        {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("ears-ui: cannot enumerate inputs: {error:#}");
                std::process::exit(1);
            }
        }
        return true;
    }
    if args.iter().any(|a| a == "--overlay-config") {
        match UiConfig::load().and_then(|ui| Ok(serde_json::to_string_pretty(&ui.overlay)?)) {
            Ok(json) => println!("{json}"),
            Err(error) => {
                eprintln!("ears-ui: {error:#}");
                std::process::exit(1);
            }
        }
        return true;
    }
    if args.iter().any(|a| a == "--overlay-schema") {
        println!("{}", include_str!("../../../examples/ui.schema.json"));
        return true;
    }
    if args.iter().any(|a| a == "--overlay-font-check") {
        check_fonts();
        return true;
    }
    false
}
fn check_fonts() {
    // No native event loop/window: this path must also terminate over SSH.
    let app = Application::headless();
    let system = app.text_system();
    let registered = system.add_fonts(presentation::bundled_fonts()).is_ok();
    let names = system.all_font_names();
    let departure = names.iter().any(|name| name == "Departure Mono");
    let jetbrains = names.iter().any(|name| name == "JetBrains Mono");
    println!(
        "{}",
        serde_json::json!({"registered":registered,"departure_mono":departure,"jetbrains_mono":jetbrains})
    );
    if !registered || !departure || !jetbrains {
        std::process::exit(1);
    }
}
fn selected<T: Copy>(args: &[String], choices: &[(&str, T)], default: T) -> T {
    choices
        .iter()
        .find(|(arg, _)| args.iter().any(|a| a == arg))
        .map_or(default, |(_, value)| *value)
}
pub struct PresentationArgs {
    pub transcript: TranscriptStyle,
    pub preview: PreviewPlacement,
    pub font: OverlayFont,
    pub appearance: crate::config::OverlayAppearance,
    pub animated: bool,
}
impl PresentationArgs {
    pub fn parse(args: &[String]) -> Self {
        let transcript = selected(
            args,
            &[("--preview-word", TranscriptStyle::Word)],
            TranscriptStyle::Current,
        );
        let preview = selected(
            args,
            &[
                ("--preview-cursor", PreviewPlacement::Cursor),
                ("--preview-subtitle", PreviewPlacement::Subtitle),
            ],
            PreviewPlacement::Inline,
        );
        Self {
            transcript,
            preview,
            appearance: selected(
                args,
                &[("--preview-black", crate::config::OverlayAppearance::Black)],
                crate::config::OverlayAppearance::Classic,
            ),
            font: selected(
                args,
                &[
                    ("--preview-departure", OverlayFont::DepartureMono),
                    ("--preview-jetbrains", OverlayFont::JetbrainsMono),
                ],
                OverlayFont::System,
            ),
            animated: transcript == TranscriptStyle::Word || preview != PreviewPlacement::Inline,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_modifiers_are_non_engine_options_and_unknown_flags_fail_closed() {
        assert!(LINUX_WINDOW_RULES.contains("dev\\.byteowlz\\.ears-ui\\.island"));
        assert!(LINUX_WINDOW_RULES.contains("noinitialfocus"));
        for flag in [
            "--linux-window-rules",
            "--input-devices",
            "--preview-settings-mic-empty",
            "--preview-settings-mic-missing",
            "--preview-settings-appearance",
            "--preview-settings-voice",
            "--preview-recording-notch",
            "--preview-recording-notch-active",
            "--preview-departure",
            "--preview-word",
            "--preview-cursor",
            "--overlay-config",
        ] {
            assert!(unknown(&[flag.into()]).is_none());
        }
        assert_eq!(
            unknown(&["--preview-curser".into()]),
            Some("--preview-curser")
        );
        let p = PresentationArgs::parse(&["--preview-word".into(), "--preview-departure".into()]);
        assert_eq!(p.transcript, TranscriptStyle::Word);
        assert_eq!(p.preview, PreviewPlacement::Inline);
        assert_eq!(p.font, OverlayFont::DepartureMono);
    }
}
