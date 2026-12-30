//! The settings window: dictation, overlay, dictionaries and context
//! profiles. All edits write through [`AppModel`] (persisted to `ui.toml` or
//! `profiles.toml`; auto-pause sensitivity writes `config.toml`) so the engine and tray share state
//! immediately.

mod auto_pause;
mod live_settings;
mod wake_toggle;
use live_settings::LiveSetting;
mod microphone;
pub(crate) use microphone::persist_input_device;
mod device;
mod device_layout;
mod device_scene;
mod layout_editor;
mod navigation;
mod shortcut_cli;
mod shortcuts;
pub(crate) use shortcut_cli::handle as shortcuts_cli;
mod transcription;
mod window;
#[cfg(target_os = "macos")]
mod window_buttons;

use crate::app::AppModel;
use crate::config::ContentMotion;
use crate::config::IndicatorStyle;
use crate::config::OverlayAnchor;
use crate::config::OverlayConfig;
use crate::config::ShapeMotion;
use crate::config::UiConfig;
use crate::runtime;
use crate::theme::Theme;
use crate::ui::ButtonKind;
use crate::ui::badge;
use crate::ui::button;
use crate::ui::card;
use crate::ui::hint;
use crate::ui::label;
use crate::ui::row;
use crate::ui::section;
use crate::ui::segmented;
use crate::ui::slider::{RangeSlider, SliderCommit, SliderSpec};
use crate::ui::text_input::{TextInput, TextInputEvent, init};
use crate::ui::toggle;
use ears::config::DictationHotkeyMode;
use ears::dictation::ConnectionState;
use ears::dictation::DictationCommand;
use ears::dictation::InsertionMode;
use ears::profiles::ContextProfile;
use ears::replacement::ReplacementDictionary;
use ears::replacement::ReplacementEngine;
use ears::replacement::dictionary_paths;
use gpui::AnyElement;
use gpui::App;
use gpui::AppContext;
use gpui::Context;
use gpui::Div;
use gpui::Entity;
use gpui::FocusHandle;
use gpui::Focusable;
use gpui::FontWeight;
use gpui::InteractiveElement;
use gpui::IntoElement;
use gpui::ParentElement;
use gpui::Render;
use gpui::SharedString;
use gpui::StatefulInteractiveElement;
use gpui::Styled;
use gpui::Window;
use gpui::div;
use gpui::prelude::FluentBuilder;
use gpui::px;

const INPUT_W: f32 = crate::ui::FORM_CONTROL_WIDTH;
const NUM_W: f32 = 110.0;
const LANGUAGES: [&str; 6] = ["en", "de", "fr", "es", "it", "ja"];

fn cycle_settings_focus(event: &gpui::KeyDownEvent, window: &mut Window, cx: &mut App) {
    let plain = gpui::Modifiers::default();
    let shifted = gpui::Modifiers {
        shift: true,
        ..plain
    };
    if event.keystroke.key != "tab"
        || (event.keystroke.modifiers != plain && event.keystroke.modifiers != shifted)
    {
        return;
    }
    if event.keystroke.modifiers.shift {
        window.focus_prev();
    } else {
        window.focus_next();
    }
    cx.stop_propagation();
}

fn overlay_choice<T: Copy + PartialEq + 'static>(
    id: &'static str,
    label: &'static str,
    hint: &'static str,
    options: Vec<(T, SharedString)>,
    selected: T,
    entity: Entity<SettingsView>,
    theme: &Theme,
    set: fn(&mut OverlayConfig, T),
) -> Div {
    row(
        label,
        Some(hint.into()),
        segmented(id, options, selected, theme, move |value: T, _, cx| {
            entity.update(cx, |this, cx| {
                this.model.update(cx, |m, cx| {
                    m.update_ui(cx, |ui| set(&mut ui.overlay, value))
                });
            });
        }),
        theme,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tab {
    Dictation,
    Overlay,
    Dictionaries,
    Profiles,
}

impl Tab {
    const ALL: [Tab; 4] = [
        Tab::Dictation,
        Tab::Overlay,
        Tab::Dictionaries,
        Tab::Profiles,
    ];

    fn label(self) -> &'static str {
        match self {
            Tab::Dictation => "Dictation",
            Tab::Overlay => "Overlay",
            Tab::Dictionaries => "Dictionaries",
            Tab::Profiles => "Profiles",
        }
    }
}

/// Draft state for the profile editor (editing an existing profile or
/// creating a new one).
struct ProfileDraft {
    original: Option<String>,
    name: Entity<TextInput>,
    priority: Entity<TextInput>,
    bundle_id: Entity<TextInput>,
    binary: Entity<TextInput>,
    window_title: Entity<TextInput>,
    dictionaries: Entity<TextInput>,
    language: Entity<TextInput>,
    insertion_mode: Option<InsertionMode>,
}

pub struct SettingsView {
    model: Entity<AppModel>,
    focus_handle: FocusHandle,
    navigation_focus: FocusHandle,
    pane_scroll: [gpui::ScrollHandle; 4],
    dictionary_error: Option<SharedString>,
    dict_add_focus: FocusHandle,
    tab: Tab,
    native: Option<Entity<device::NativeSettings>>,
    native_active: bool,
    window_drag: window::Drag,
    server: Entity<TextInput>,
    language: Option<String>,
    test_input: Entity<TextInput>,
    test_output: String,
    dict_replacement: Entity<TextInput>,
    dict_phrases: Entity<TextInput>,
    margin: Entity<RangeSlider>,
    linger: Entity<RangeSlider>,
    opacity: Entity<RangeSlider>,
    radius: Entity<RangeSlider>,
    speech_threshold: Entity<RangeSlider>,
    pause_after: Entity<RangeSlider>,
    wake_sensitivity: Entity<RangeSlider>,
    microphone: Entity<microphone::MicrophonePicker>,
    live_error: Option<String>,
    draft: Option<ProfileDraft>,
}

fn input(
    cx: &mut Context<SettingsView>,
    placeholder: &str,
    text: &str,
    mono: bool,
) -> Entity<TextInput> {
    let placeholder = placeholder.to_string();
    let text = text.to_string();
    cx.new(move |cx| {
        let mut field = TextInput::new(cx, placeholder);
        if !text.is_empty() {
            field = field.with_text(text);
        }
        if mono {
            field = field.mono();
        }
        field
    })
}

const RADIUS: SliderSpec = SliderSpec {
    id: "radius-slider",
    min: 0.0,
    max: 32.0,
    step: 1.0,
    format: |v| format!("{v:.0} px"),
};
const OPACITY: SliderSpec = SliderSpec {
    id: "opacity-slider",
    min: 0.2,
    max: 1.0,
    step: 0.01,
    format: |v| format!("{v:.2}"),
};
const MARGIN: SliderSpec = SliderSpec {
    id: "margin-slider",
    min: 0.0,
    max: 200.0,
    step: 1.0,
    format: |v| format!("{v:.0} px"),
};
const LINGER: SliderSpec = SliderSpec {
    id: "linger-slider",
    min: 0.0,
    max: 5000.0,
    step: 50.0,
    format: |v| format!("{v:.0} ms"),
};

const PAUSE: SliderSpec = SliderSpec {
    id: "pause-after-slider",
    min: 0.5,
    max: 10.0,
    step: 0.25,
    format: |v| format!("{v:.2} s"),
};
const WAKE: SliderSpec = SliderSpec {
    id: "wake-sensitivity-slider",
    min: 0.3,
    max: 0.9,
    step: 0.01,
    format: |v| format!("{v:.2}"),
};

/// An engine-config slider applied live through [`SettingsView::commit_live`].
fn live_slider(
    cx: &mut Context<SettingsView>,
    core: &ears::config::AppConfig,
    setting: LiveSetting,
    spec: SliderSpec,
) -> Entity<RangeSlider> {
    let slider = cx.new(|cx| RangeSlider::new(spec, setting.current(core), cx));
    cx.subscribe(&slider, move |this, _, event: &SliderCommit, cx| {
        this.commit_live(setting, event.0, cx);
    })
    .detach();
    slider
}

/// A UI-config slider that persists once per gesture or key step.
fn appearance_slider(
    cx: &mut Context<SettingsView>,
    spec: SliderSpec,
    value: f32,
    apply: fn(&mut UiConfig, f32),
    refresh_theme: bool,
) -> Entity<RangeSlider> {
    let slider = cx.new(|cx| RangeSlider::new(spec, value, cx));
    cx.subscribe(&slider, move |this, _, event: &SliderCommit, cx| {
        let value = event.0;
        this.model
            .update(cx, |m, cx| m.update_ui(cx, |ui| apply(ui, value)));
        if refresh_theme {
            runtime::apply_theme(cx, None);
        }
    })
    .detach();
    slider
}

fn split_csv(text: &str) -> Vec<String> {
    text.split(',')
        .map(|part| part.trim().to_string())
        .filter(|part| !part.is_empty())
        .collect()
}

fn can_add_entry(replacement: &str, phrases: &str) -> bool {
    !replacement.trim().is_empty() && !split_csv(phrases).is_empty()
}

fn join_csv(items: &[String]) -> String {
    items.join(", ")
}

impl SettingsView {
    pub fn new(model: Entity<AppModel>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        init(cx);
        let (server_value, language, overlay, radius) = model.read_with(cx, |m, _| {
            (
                m.ui.dictation.server.clone(),
                m.language.clone(),
                m.ui.overlay.clone(),
                m.ui.theme.radius,
            )
        });
        let server = input(cx, "ws://host:port or alias", &server_value, true);
        let test_input = input(cx, "Type a phrase containing a trigger…", "", false);
        let dict_replacement = input(cx, "Canonical text", "", false);
        let dict_phrases = input(cx, "Observed phrase(s), comma separated", "", false);
        let margin = appearance_slider(
            cx,
            MARGIN,
            overlay.margin,
            |ui, v| ui.overlay.margin = v,
            false,
        );
        let linger = appearance_slider(
            cx,
            LINGER,
            overlay.linger_ms as f32,
            |ui, v| ui.overlay.linger_ms = v.round() as u64,
            false,
        );
        let opacity = appearance_slider(
            cx,
            OPACITY,
            overlay.opacity,
            |ui, v| ui.overlay.opacity = v,
            false,
        );
        let radius_input = appearance_slider(cx, RADIUS, radius, |ui, v| ui.theme.radius = v, true);

        let (speech_threshold, pause_after, wake_sensitivity) = {
            let core = model.read(cx).core.clone();
            let floor = ears::dictation::wake::report_floor(&core.dictation.wake.command)
                .unwrap_or(0.3)
                .clamp(0.05, 0.9);
            (
                live_slider(
                    cx,
                    &core,
                    LiveSetting::SpeechThreshold,
                    SliderSpec::PROBABILITY,
                ),
                live_slider(cx, &core, LiveSetting::PauseAfterSilence, PAUSE),
                live_slider(
                    cx,
                    &core,
                    LiveSetting::WakeSensitivity,
                    SliderSpec { min: floor, ..WAKE },
                ),
            )
        };

        // Re-render when the engine pushes events (connection badge, profile).
        cx.observe(&model, |_, _, cx| cx.notify()).detach();

        cx.observe(&dict_replacement, |_, _, cx| cx.notify())
            .detach();
        cx.observe(&dict_phrases, |_, _, cx| cx.notify()).detach();

        // Live dictionary test box.
        cx.subscribe(&test_input, |this, _, _: &TextInputEvent, cx| {
            let text = this.test_input.read(cx).text().to_string();
            this.test_output = run_test(cx, &text);
            cx.notify();
        })
        .detach();

        let microphone = cx.new(|cx| microphone::MicrophonePicker::new(model.clone(), cx));
        let tab = model.read(cx).settings_tab;
        let native = device::attach(model.clone(), window, cx);
        let native_active = native.is_some();
        Self {
            model,
            focus_handle: cx.focus_handle(),
            navigation_focus: cx.focus_handle(),
            window_drag: Default::default(),
            pane_scroll: std::array::from_fn(|_| gpui::ScrollHandle::new()),
            dictionary_error: None,
            dict_add_focus: cx.focus_handle(),
            tab,
            native,
            native_active,
            server,
            language,
            test_input,
            test_output: String::new(),
            dict_replacement,
            dict_phrases,
            margin,
            linger,
            opacity,
            radius: radius_input,
            speech_threshold,
            pause_after,
            wake_sensitivity,
            microphone,
            live_error: None,
            draft: None,
        }
    }

    // ---- actions ---------------------------------------------------------

    /// Save first, then apply live; a failed save restores the slider and applies nothing.
    fn commit_live(&mut self, setting: LiveSetting, value: f32, cx: &mut Context<Self>) {
        let preview = self.model.read(cx).configuration_is_preview;
        let result = if preview {
            Ok(())
        } else {
            ears::config::AppConfig::path()
                .and_then(|path| live_settings::persist(&path, setting, value))
        };
        match result {
            Ok(()) => {
                self.live_error = None;
                self.model.update(cx, |m, cx| {
                    let command = setting.apply(&mut m.core, value);
                    m.send(command);
                    cx.notify();
                });
            }
            Err(error) => {
                self.live_error = Some(format!("Not saved or applied: {error:#}"));
                let previous = setting.current(&self.model.read(cx).core);
                let slider = match setting {
                    LiveSetting::SpeechThreshold => &self.speech_threshold,
                    LiveSetting::PauseAfterSilence => &self.pause_after,
                    LiveSetting::WakeSensitivity => &self.wake_sensitivity,
                };
                slider.update(cx, |slider, cx| slider.set_value(previous, cx));
            }
        }
        cx.notify();
    }

    fn apply_server(&mut self, cx: &mut Context<Self>) {
        if !self.model.read(cx).recognizer_change_allowed() {
            self.model.update(cx, |model, cx| {
                model.error = Some(crate::app::UiError {
                    kind: crate::app::ErrorKind::Other,
                    message:
                        "Finish dictation and wait for its final words before changing servers"
                            .into(),
                    since: std::time::Instant::now(),
                });
                cx.notify();
            });
            return;
        }
        if !self.model.read(cx).configuration_is_preview {
            if let Err(error) = ears::config::AppConfig::path()
                .and_then(|path| crate::bootstrap::finish_setup(&path))
            {
                self.model.update(cx, |model, cx| {
                    model.error = Some(crate::app::UiError {
                        kind: crate::app::ErrorKind::Other,
                        message: format!("Cannot save setup completion: {error:#}"),
                        since: std::time::Instant::now(),
                    });
                    cx.notify();
                });
                return;
            }
        }
        let value = self.server.read(cx).text().trim().to_string();
        self.model.update(cx, |m, cx| {
            m.setup_mode = false;
            m.update_ui(cx, |ui| {
                ui.dictation.server = value.clone();
            });
        });
        runtime::restart_engine(cx);
    }

    fn start_profile_draft(&mut self, existing: Option<ContextProfile>, cx: &mut Context<Self>) {
        let (name, priority, bundle_id, binary, window_title, dictionaries, language, mode) =
            match &existing {
                Some(profile) => (
                    profile.name.clone(),
                    profile.priority.to_string(),
                    join_csv(&profile.matcher.bundle_id),
                    join_csv(&profile.matcher.binary),
                    profile.matcher.window_title.clone().unwrap_or_default(),
                    join_csv(&profile.dictionaries),
                    profile.language.clone().unwrap_or_default(),
                    profile.insertion_mode,
                ),
                None => (
                    String::new(),
                    "0".to_string(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    String::new(),
                    None,
                ),
            };
        self.draft = Some(ProfileDraft {
            original: existing.as_ref().map(|p| p.name.clone()),
            name: input(cx, "Unique name", &name, false),
            priority: input(cx, "0", &priority, true),
            bundle_id: input(cx, "com.apple.Terminal, …", &bundle_id, true),
            binary: input(cx, "Code, firefox, …", &binary, false),
            window_title: input(cx, "Regex (optional)", &window_title, false),
            dictionaries: input(cx, "/path/to.toml, …", &dictionaries, true),
            language: input(cx, "en (empty = inherit)", &language, false),
            insertion_mode: mode,
        });
        cx.notify();
    }

    fn save_profile_draft(&mut self, cx: &mut Context<Self>) {
        let Some(draft) = &self.draft else {
            return;
        };
        let name = draft.name.read(cx).text().trim().to_string();
        if name.is_empty() {
            return;
        }
        let profile = ContextProfile {
            name: name.clone(),
            priority: draft.priority.read(cx).text().trim().parse().unwrap_or(0),
            matcher: ears::profiles::ProfileMatch {
                bundle_id: split_csv(draft.bundle_id.read(cx).text()),
                binary: split_csv(draft.binary.read(cx).text()),
                window_title: {
                    let title = draft.window_title.read(cx).text().trim().to_string();
                    (!title.is_empty()).then_some(title)
                },
            },
            dictionaries: split_csv(draft.dictionaries.read(cx).text()),
            language: {
                let lang = draft.language.read(cx).text().trim().to_string();
                (!lang.is_empty()).then_some(lang)
            },
            insertion_mode: draft.insertion_mode,
        };
        let rename_from = draft.original.clone().filter(|original| *original != name);
        self.model.update(cx, |m, cx| {
            if let Some(original) = &rename_from {
                m.profiles.remove(original);
            }
            m.profiles.upsert(profile);
            if let Err(err) = m.profiles.save() {
                eprintln!("ears-ui: cannot save profiles.toml: {err:#}");
            }
            m.reload(cx);
        });
        self.draft = None;
        cx.notify();
    }

    fn delete_profile(&mut self, name: &str, cx: &mut Context<Self>) {
        self.model.update(cx, |m, cx| {
            m.profiles.remove(name);
            if let Err(err) = m.profiles.save() {
                eprintln!("ears-ui: cannot save profiles.toml: {err:#}");
            }
            if m.profile.as_deref() == Some(name) {
                m.set_profile(None, cx);
            }
            m.reload(cx);
        });
        cx.notify();
    }

    fn add_dictionary_entry(&mut self, cx: &mut Context<Self>) {
        let replacement = self.dict_replacement.read(cx).text().trim().to_string();
        let phrases = split_csv(self.dict_phrases.read(cx).text());
        if replacement.is_empty() || phrases.is_empty() {
            return;
        }
        if self.model.read(cx).configuration_is_preview {
            self.dictionary_error = Some("Preview only: no dictionary was written.".into());
            cx.notify();
            return;
        }
        let result = self.model.update(cx, |m, _| -> anyhow::Result<()> {
            let path = dictionary_paths(&m.core.replacement)
                .first()
                .cloned()
                .ok_or_else(|| anyhow::anyhow!("No dictionary configured"))?;
            let mut dictionary = ReplacementDictionary::load_or_create(&path)?;
            dictionary.add_entry(replacement, phrases);
            dictionary.save(&path)
        });
        if let Err(error) = result {
            self.dictionary_error = Some(format!("Could not save entry: {error}").into());
            cx.notify();
            return;
        }
        self.dictionary_error = None;
        self.model.update(cx, |m, cx| m.reload(cx));
        self.dict_replacement.update(cx, |f, cx| f.set_text("", cx));
        self.dict_phrases.update(cx, |f, cx| f.set_text("", cx));
        cx.notify();
    }

    fn remove_dictionary_entry(&mut self, replacement: &str, cx: &mut Context<Self>) {
        self.model.update(cx, |m, _| {
            if let Some(path) = dictionary_paths(&m.core.replacement).first().cloned() {
                match ReplacementDictionary::load_or_create(&path) {
                    Ok(mut dictionary) => {
                        dictionary.remove_replacement(replacement);
                        if let Err(err) = dictionary.save(&path) {
                            eprintln!("ears-ui: cannot save dictionary: {err:#}");
                        }
                    }
                    Err(err) => eprintln!("ears-ui: cannot load dictionary: {err:#}"),
                }
            }
        });
        self.model.update(cx, |m, cx| m.reload(cx));
        cx.notify();
    }

    // ---- panes -----------------------------------------------------------

    fn view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        if self.native_active
            && let Some(native) = &self.native
            && native.read(cx).renderer_available(cx)
        {
            return native.clone().into_any_element();
        }
        let theme = cx.global::<Theme>().clone();
        let r = &theme.roles;

        let tab_bar = self.navigation(&theme, window, cx);
        let pane = match self.tab {
            Tab::Dictation => self.dictation_pane(&theme, cx),
            Tab::Overlay => self.overlay_pane(&theme, cx),
            Tab::Dictionaries => self.dictionaries_pane(&theme, cx),
            Tab::Profiles => self.profiles_pane(&theme, cx),
        };

        self.window_shell(cx)
            .on_children_prepainted(crate::preview_proof::bounds(
                self.model.read(cx).configuration_is_preview,
                "settings-root",
                self.tab.index() as u32,
            ))
            .id("settings-root")
            .size_full()
            .flex()
            .flex_col()
            .bg(r.background)
            .text_color(r.foreground)
            .font_family(theme.font_sans.clone())
            .track_focus(&self.focus_handle)
            .child(self.window_header(tab_bar, &theme, cx))
            .child(
                div()
                    .id(("settings-scroll", self.tab.index()))
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .track_scroll(&self.pane_scroll[self.tab.index()])
                    .p(theme.space(5.0))
                    .child(div().flex().flex_col().flex_shrink_0().child(pane)),
            )
            .into_any_element()
    }

    fn dictation_pane(&mut self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let model = self.model.read(cx);
        let r = &theme.roles;

        let (state_text, state_color) = if model.setup_mode {
            ("Not started", r.muted_foreground)
        } else {
            match model.connection {
                ConnectionState::Connected => ("Connected", r.success),
                ConnectionState::Connecting => ("Connecting…", r.warning),
                ConnectionState::Disconnected => ("Disconnected", r.danger),
            }
        };
        let backend_line = match &model.backend {
            Some(backend) => {
                let latency = backend
                    .latency_ms
                    .map(|ms| format!("{ms} ms"))
                    .unwrap_or_else(|| "–".to_string());
                let alias = backend
                    .alias
                    .clone()
                    .unwrap_or_else(|| "custom URL".to_string());
                format!("{} ({alias}) · latency {latency}", backend.url)
            }
            None => "not connected".to_string(),
        };
        let server_value = model.ui.dictation.server.clone();
        let aliases: Vec<String> = {
            let mut names: Vec<String> = model.core.dictation.servers.keys().cloned().collect();
            names.sort();
            names
        };
        let hotkey = model.core.hotkeys.toggle.clone();
        let insertion_mode = model.insertion_mode;
        let hotkey_mode = model.hotkey_mode;
        let escape_cancels = model.ui.dictation.escape_cancels;
        let profiles_enabled = model.ui.dictation.profiles;
        let current_language = model.language.clone();

        let mut pane = div().flex().flex_col().gap(theme.space(5.0));

        // Backend ---------------------------------------------------------
        if self.model.read(cx).setup_mode {
            pane=pane.child(hint("Setup: choose your dictation server, then Apply to start the engine. OS permissions are requested only when needed.",theme));
        }
        let mut backend = section("Backend", theme).child(
            div()
                .flex()
                .items_center()
                .gap(theme.space(2.0))
                .child(badge(state_text, state_color, theme))
                .child(
                    div()
                        .text_size(px(crate::ui::FONT_SM))
                        .text_color(r.muted_foreground)
                        .child(SharedString::from(backend_line)),
                ),
        );
        backend = backend.child(row(
            "Server",
            Some("Alias from config.toml or a ws:// URL. Applied by restarting the engine.".into()),
            div()
                .w_full()
                .flex()
                .gap(theme.space(2.0))
                .items_center()
                .on_children_prepainted(crate::preview_proof::bounds(
                    self.model.read(cx).configuration_is_preview,
                    "server-compound",
                    0,
                ))
                .child(div().flex_1().min_w_0().child(self.server.clone()))
                .child(
                    button("apply-server", "Apply", ButtonKind::Secondary, theme)
                        .w(theme.space(16.0))
                        .flex_shrink_0()
                        .on_click({
                            let entity = cx.entity();
                            move |_, _, cx| {
                                entity.update(cx, |this, cx| this.apply_server(cx));
                            }
                        }),
                ),
            theme,
        ));
        if !aliases.is_empty() {
            let mut options: Vec<(usize, SharedString)> = Vec::new();
            let mut selected_alias = 0usize;
            for (index, alias) in aliases.iter().enumerate() {
                if *alias == server_value {
                    selected_alias = index;
                }
                options.push((index, SharedString::from(alias.clone())));
            }
            backend = backend.child(row(
                "Configured servers",
                None,
                segmented("server-alias", options, selected_alias, theme, {
                    let entity = cx.entity();
                    let aliases = aliases.clone();
                    move |index: usize, _, cx| {
                        let alias = aliases[index].clone();
                        entity.update(cx, |this, cx| {
                            this.server.update(cx, |field, cx| {
                                field.set_text(&alias, cx);
                            });
                        });
                    }
                }),
                theme,
            ));
        }
        pane = pane.child(backend).child(self.microphone.clone());

        // Dictation ---------------------------------------------------------
        let mut behaviour = section("Dictation", theme).child(row(
            "Insertion mode",
            Some("What happens with finished text.".into()),
            segmented(
                "insertion-mode",
                vec![
                    (InsertionMode::InsertAtCursor, "Insert".into()),
                    (InsertionMode::Clipboard, "Copy".into()),
                    (InsertionMode::SendAsPrompt, "Prompt".into()),
                ],
                insertion_mode,
                theme,
                {
                    let entity = cx.entity();
                    move |mode: InsertionMode, _, cx| {
                        entity.update(cx, |this, cx| {
                            this.model
                                .update(cx, |m, cx| m.set_insertion_mode(mode, cx));
                        });
                    }
                },
            ),
            theme,
        ));
        behaviour = behaviour.child(row(
            "Hotkey mode",
            Some(format!("Toggle combo: {hotkey}").into()),
            segmented(
                "hotkey-mode",
                vec![
                    (DictationHotkeyMode::Toggle, "Toggle".into()),
                    (DictationHotkeyMode::PushToTalk, "Push to talk".into()),
                    (DictationHotkeyMode::Hybrid, "Hybrid".into()),
                ],
                hotkey_mode,
                theme,
                {
                    let entity = cx.entity();
                    move |mode: DictationHotkeyMode, _, cx| {
                        entity.update(cx, |this, cx| {
                            this.model.update(cx, |m, cx| m.set_hotkey_mode(mode, cx));
                        });
                    }
                },
            ),
            theme,
        ));
        behaviour = behaviour.child(row(
            "Escape cancels",
            Some("Discard pending words instead of pausing.".into()),
            toggle("escape-cancels", escape_cancels, theme, {
                let entity = cx.entity();
                move |on: bool, _, cx| {
                    entity.update(cx, |this, cx| {
                        this.model.update(cx, |m, cx| {
                            m.update_ui(cx, |ui| ui.dictation.escape_cancels = on);
                            m.send(DictationCommand::SetEscapeCancels(on));
                        });
                    });
                }
            }),
            theme,
        ));
        behaviour = behaviour.child(row(
            "Context profiles",
            Some("Match dictionaries per frontmost application.".into()),
            toggle("profiles-enabled", profiles_enabled, theme, {
                let entity = cx.entity();
                move |on: bool, _, cx| {
                    entity.update(cx, |this, cx| {
                        this.model.update(cx, |m, cx| {
                            m.update_ui(cx, |ui| ui.dictation.profiles = on);
                        });
                    });
                }
            }),
            theme,
        ));

        let mut language_options: Vec<(usize, SharedString)> = vec![(0, "Auto".into())];
        let mut selected_language = 0usize;
        for (index, lang) in LANGUAGES.into_iter().enumerate() {
            if current_language.as_deref() == Some(lang) {
                selected_language = index + 1;
            }
            language_options.push((index + 1, lang.into()));
        }
        behaviour = behaviour.child(row(
            "Language",
            Some("Session transcription language.".into()),
            segmented("language", language_options, selected_language, theme, {
                let entity = cx.entity();
                move |index: usize, _, cx| {
                    let lang = if index == 0 {
                        "auto".to_string()
                    } else {
                        LANGUAGES[index - 1].to_string()
                    };
                    entity.update(cx, |this, cx| {
                        this.language = (index != 0).then(|| lang.clone());
                        this.model.update(cx, |m, cx| m.set_language(lang, cx));
                    });
                }
            }),
            theme,
        ));
        pane.child(behaviour)
            .child(self.auto_pause_section(theme, cx))
            .into_any_element()
    }

    fn auto_pause_section(&self, theme: &Theme, cx: &Context<Self>) -> Div {
        let core = &self.model.read(cx).core;
        let auto_pause_on = core.dictation.auto_pause.idle_ms > 0;
        let wake = &core.dictation.wake;
        let mut section_el = section("Auto-pause", theme);
        if auto_pause_on {
            section_el = section_el.child(row(
                "Pause after silence",
                Some(
                    "How long you can stay quiet before dictation pauses. Applies immediately."
                        .into(),
                ),
                self.pause_after.clone(),
                theme,
            ));
        } else {
            section_el = section_el.child(hint(
                "Auto-pause is off (idle_ms = 0 in config.toml).",
                theme,
            ));
        }
        section_el = section_el.child(row(
            "Speech detection threshold",
            Some("Auto-pause only: how sure eaRS must be that you are still speaking. Higher ignores more noise but may cut off quiet speech. Not the wake word.".into()),
            self.speech_threshold.clone(),
            theme,
        ));
        let mut wake_el = section("Wake word", theme);
        if wake.enabled && !wake.command.is_empty() {
            let floor = ears::dictation::wake::report_floor(&wake.command);
            let detail = match floor {
                Some(floor) => format!("Lower wakes more easily (also from a distant microphone) but triggers falsely more often. Applies immediately; lowest {floor:.2}."),
                None => "Raise to avoid false wakes. Lowering below the detector's own threshold needs --report-above in the wake command.".to_string(),
            };
            wake_el = wake_el.child(row(
                "Wake word sensitivity",
                Some(detail.into()),
                self.wake_sensitivity.clone(),
                theme,
            ));
        } else {
            wake_el = wake_el.child(hint(
                "Wake word is off ([dictation.wake] in config.toml).",
                theme,
            ));
        }
        let mut out = div()
            .flex()
            .flex_col()
            .gap(theme.space(5.0))
            .child(section_el)
            .child(wake_el);
        if let Some(error) = &self.live_error {
            out = out.child(div().text_color(theme.roles.danger).child(error.clone()));
        }
        out
    }

    fn overlay_pane(&mut self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let entity = cx.entity();
        let (overlay, scheme) = self
            .model
            .read_with(cx, |m, _| (m.ui.overlay.clone(), m.ui.theme.scheme.clone()));
        let island_hint = if cfg!(target_os = "macos") {
            "macOS: hug the camera notch like a dynamic island."
        } else {
            "macOS only; ignored elsewhere."
        };

        let mut pane = div()
            .flex()
            .flex_col()
            .gap(theme.space(5.0))
            .child(self.transcription_section(theme, cx));

        pane = pane.child(
            section("Island", theme)
                .child(row(
                    "Enabled",
                    Some("Show the island and optional recording notch.".into()),
                    toggle("overlay-enabled", overlay.enabled, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.enabled = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Dormant dot",
                    Some("Keep a tiny dot visible while paused.".into()),
                    toggle("dormant-dot", overlay.dormant_dot, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.dormant_dot = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Anchor",
                    Some(if overlay.recording_notch { "Recording notch pins the top; this saved anchor returns when switched off." } else { "Screen edge the island hugs; drag it to fine-tune." }.into()),
                    segmented(
                        "anchor",
                        OverlayAnchor::ALL
                            .into_iter()
                            .map(|anchor| (anchor, SharedString::from(anchor.label())))
                            .collect(),
                        overlay.anchor,
                        theme,
                        {
                            let entity = entity.clone();
                            move |anchor: OverlayAnchor, _, cx| {
                                entity.update(cx, |this, cx| {
                                    this.model.update(cx, |m, cx| {
                                        m.update_ui(cx, |ui| ui.overlay.anchor = anchor);
                                    });
                                });
                            }
                        },
                    ),
                    theme,
                ))
                .child(row(
                    "Island mode",
                    Some(island_hint.into()),
                    toggle("island-mode", overlay.island_mode, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.island_mode = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Recording notch",
                    Some("macOS: recordable notch on built-in and external displays. Presentation only, not a recorder.".into()),
                    toggle("recording-notch", overlay.recording_notch, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.recording_notch = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Click through",
                    Some("Let clicks pass through the island.".into()),
                    toggle("click-through", overlay.click_through, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.click_through = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Animation",
                    Some("Animate the island and indicator. Respects system Reduce Motion by default.".into()),
                    toggle("animation", overlay.animation, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.animation = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Animate with Reduce Motion",
                    Some("Explicitly allow eaRS animation when the system requests reduced motion.".into()),
                    toggle("motion-override", overlay.animate_with_reduced_motion, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.animate_with_reduced_motion = on);
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(row(
                    "Expanded details",
                    Some("Show a second row when the notched island is active.".into()),
                    toggle("notch-details", overlay.show_details, theme, {
                        let entity = entity.clone();
                        move |on: bool, _, cx| {
                            entity.update(cx, |this, cx| {
                                this.model.update(cx, |m, cx| {
                                    m.update_ui(cx, |ui| ui.overlay.show_details = on)
                                });
                            });
                        }
                    }),
                    theme,
                ))
                .child(overlay_choice(
                    "indicator-style",
                    "Indicator",
                    "Choose the indicator. Oqtopus needs a local vector pack.",
                    vec![
                        (IndicatorStyle::Dot, "Dot".into()),
                        (IndicatorStyle::Ears, "Standing wave".into()),
                        (IndicatorStyle::ParametricEars, "Animated bars".into()),
                        (IndicatorStyle::Waveform, "Waveform".into()),
                        #[cfg(feature="experimental-overlays")]
                        (IndicatorStyle::Oqtopus, "Oqtopus".into()),
                    ],
                    overlay.indicator,
                    entity.clone(),
                    theme,
                    |overlay, value| overlay.indicator = value,
                ))
                .when(overlay.indicator == IndicatorStyle::Oqtopus, |d| {
                    let found = crate::oqtopus::pack_path().is_some_and(|path| path.is_file());
                    d.child(row(
                        "Oqtopus pack",
                        Some("Run ears-ui --oqtopus-check to validate; missing or invalid packs use ears.".into()),
                        badge(if found { "File found" } else { "Missing" }, if found { theme.roles.success } else { theme.roles.danger }, theme),
                        theme,
                    ))
                })
                .child(overlay_choice(
                    "shape-motion",
                    "Notch motion",
                    "How the shape widens on a notched Mac.",
                    vec![
                        (ShapeMotion::Smooth, "Smooth".into()),
                        (ShapeMotion::Spring, "Spring".into()),
                    ],
                    overlay.shape_motion,
                    entity.clone(),
                    theme,
                    |overlay, value| overlay.shape_motion = value,
                ))
                .child(overlay_choice(
                    "content-motion",
                    "Notch content",
                    "How content appears after the notch widens.",
                    vec![
                        (ContentMotion::Grow, "Grow".into()),
                        (ContentMotion::Fade, "Fade".into()),
                        (ContentMotion::GrowFade, "Both".into()),
                    ],
                    overlay.content_motion,
                    entity.clone(),
                    theme,
                    |overlay, value| overlay.content_motion = value,
                )),
        );

        pane = pane.child(
            section("Appearance", theme)
                .child(row(
                    "Scheme",
                    Some("Auto follows the OS; Dark / Light use the built-in oqto schemes.".into()),
                    segmented(
                        "scheme",
                        vec![
                            ("auto", "Auto".into()),
                            ("oqto-dark", "Dark".into()),
                            ("oqto-light", "Light".into()),
                        ],
                        scheme_scheme(&scheme),
                        theme,
                        {
                            let entity = entity.clone();
                            move |scheme: &'static str, _, cx| {
                                entity.update(cx, |this, cx| {
                                    this.model.update(cx, |m, cx| {
                                        m.update_ui(cx, |ui| ui.theme.scheme = scheme.to_string());
                                    });
                                    runtime::apply_theme(cx, None);
                                });
                            }
                        },
                    ),
                    theme,
                ))
                .child(row(
                    "Corner radius",
                    Some("0 is sharp everywhere.".into()),
                    self.radius.clone(),
                    theme,
                ))
                .child(row(
                    "Opacity",
                    Some("Pill opacity.".into()),
                    self.opacity.clone(),
                    theme,
                ))
                .child(row(
                    "Margin",
                    Some("Distance from the screen edge.".into()),
                    self.margin.clone(),
                    theme,
                ))
                .child(row(
                    "Linger",
                    Some("How long the island stays after dictation.".into()),
                    self.linger.clone(),
                    theme,
                )),
        );
        pane.into_any_element()
    }

    fn dictionary_action(&self, theme: &Theme, cx: &Context<Self>) -> Div {
        div()
            .on_children_prepainted(crate::preview_proof::bounds(
                self.model.read(cx).configuration_is_preview,
                "dictionary-action",
                0,
            ))
            .flex()
            .justify_end()
            .child(
                button("add-entry", "Add entry", ButtonKind::Primary, theme)
                    .track_focus(&self.dict_add_focus)
                    .when(
                        !can_add_entry(
                            self.dict_replacement.read(cx).text(),
                            self.dict_phrases.read(cx).text(),
                        ),
                        |d| d.opacity(0.5).cursor_default(),
                    )
                    .on_click({
                        let entity = cx.entity();
                        move |_, window, cx| {
                            entity.update(cx, |this, cx| {
                                this.dict_add_focus.focus(window);
                                this.add_dictionary_entry(cx);
                            })
                        }
                    })
                    .on_key_down(cx.listener(|this, event: &gpui::KeyDownEvent, window, cx| {
                        if this.dict_add_focus.is_focused(window)
                            && matches!(event.keystroke.key.as_str(), "enter" | "space")
                        {
                            this.add_dictionary_entry(cx);
                            cx.stop_propagation();
                        }
                    })),
            )
    }

    fn dictionaries_pane(&mut self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let entries = self.model.read_with(cx, |m, _| {
            dictionary_paths(&m.core.replacement)
                .first()
                .cloned()
                .and_then(|path| {
                    ReplacementDictionary::load(&path)
                        .ok()
                        .map(|dictionary| (dictionary.entries, path))
                })
        });

        let mut pane = div().flex().flex_col().gap(theme.space(5.0));

        pane = pane.child(
            section("Try it", theme).child(row(
                "Test phrase",
                Some("Type text containing a trigger to see the replacement live.".into()),
                div()
                    .flex()
                    .flex_col()
                    .gap(theme.space(1.0))
                    .w(px(INPUT_W))
                    .child(self.test_input.clone())
                    .child(hint(self.test_output.clone(), theme)),
                theme,
            )),
        );

        pane = pane.child(
            section("Add entry", theme)
                .child(row(
                    "Replacement",
                    None,
                    div().w(px(INPUT_W)).child(self.dict_replacement.clone()),
                    theme,
                ))
                .child(row(
                    "Observed phrase(s)",
                    Some("Comma separated; phrases may span words.".into()),
                    div().w(px(INPUT_W)).child(self.dict_phrases.clone()),
                    theme,
                ))
                .child(self.dictionary_action(theme, cx))
                .when_some(self.dictionary_error.clone(), |d, error| {
                    d.child(div().text_color(theme.roles.danger).child(error))
                }),
        );

        let mut list = section("Entries", theme);
        match entries {
            Some((entries, path)) => {
                if entries.is_empty() {
                    list = list.child(hint("No entries yet.", theme));
                }
                for entry in entries {
                    list = list.child(
                        card(theme).child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .child(
                                    div()
                                        .flex()
                                        .flex_col()
                                        .child(label(entry.replace.clone(), theme))
                                        .child(hint(entry.phrases.join(", "), theme)),
                                )
                                .child(
                                    button(
                                        gpui::ElementId::Name(
                                            format!("del-{}", entry.replace).into(),
                                        ),
                                        "Remove",
                                        ButtonKind::Danger,
                                        theme,
                                    )
                                    .on_click({
                                        let entity = cx.entity();
                                        let replacement = entry.replace.clone();
                                        move |_, _, cx| {
                                            entity.update(cx, |this, cx| {
                                                this.remove_dictionary_entry(&replacement, cx);
                                            });
                                        }
                                    }),
                                ),
                        ),
                    );
                }
                list = list.child(hint(path.display().to_string(), theme));
            }
            None => {
                list = list.child(hint("Dictionary not readable.", theme));
            }
        }
        pane = pane.child(list);
        pane.into_any_element()
    }

    fn profiles_pane(&mut self, theme: &Theme, cx: &mut Context<Self>) -> AnyElement {
        let (profiles, active, pinned) = self.model.read_with(cx, |m, _| {
            (m.profile_names(), m.profile.clone(), m.profile_pinned)
        });

        let mut pane = div().flex().flex_col().gap(theme.space(5.0));

        let mut list = section("Context profiles", theme).child(hint(
            "Higher priority wins. Rules match the frontmost application; the matched \
             dictionary set, language and insertion mode apply while it is frontmost.",
            theme,
        ));
        for profile in &profiles {
            let summary = self.model.read_with(cx, |m, _| {
                m.profiles
                    .get(&profile)
                    .map(matcher_summary)
                    .unwrap_or_default()
            });
            let is_active = pinned && active.as_deref() == Some(profile.as_str());
            list = list.child(
                card(theme).child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(theme.space(0.5))
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(theme.space(2.0))
                                        .child(label(profile.clone(), theme))
                                        .when(is_active, |this| {
                                            this.child(badge("active", theme.roles.success, theme))
                                        }),
                                )
                                .child(hint(summary, theme)),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(theme.space(2.0))
                                .child(
                                    button(
                                        gpui::ElementId::Name(format!("edit-{profile}").into()),
                                        "Edit",
                                        ButtonKind::Secondary,
                                        theme,
                                    )
                                    .on_click({
                                        let entity = cx.entity();
                                        let name = profile.clone();
                                        move |_, _, cx| {
                                            entity.update(cx, |this, cx| {
                                                let existing = this.model.read_with(cx, |m, _| {
                                                    m.profiles.get(&name).cloned()
                                                });
                                                this.start_profile_draft(existing, cx);
                                            });
                                        }
                                    }),
                                )
                                .child(
                                    button(
                                        gpui::ElementId::Name(format!("del-{profile}").into()),
                                        "Delete",
                                        ButtonKind::Danger,
                                        theme,
                                    )
                                    .on_click({
                                        let entity = cx.entity();
                                        let name = profile.clone();
                                        move |_, _, cx| {
                                            entity.update(cx, |this, cx| {
                                                this.delete_profile(&name, cx);
                                            });
                                        }
                                    }),
                                ),
                        ),
                ),
            );
        }
        if profiles.is_empty() {
            list = list.child(hint("No profiles yet.", theme));
        }
        list = list.child(
            button("new-profile", "New profile", ButtonKind::Primary, theme).on_click({
                let entity = cx.entity();
                move |_, _, cx| {
                    entity.update(cx, |this, cx| this.start_profile_draft(None, cx));
                }
            }),
        );
        pane = pane.child(list);

        if let Some(draft) = &self.draft {
            pane = pane.child(self.draft_pane(draft, theme, cx));
        }

        pane.into_any_element()
    }

    fn draft_pane(&self, draft: &ProfileDraft, theme: &Theme, cx: &Context<Self>) -> AnyElement {
        let entity = cx.entity();
        let title = draft
            .original
            .clone()
            .map(|name| format!("Edit: {name}"))
            .unwrap_or_else(|| "New profile".to_string());
        let mut pane = section(title, theme)
            .child(row(
                "Name",
                None,
                div().w(px(INPUT_W)).child(draft.name.clone()),
                theme,
            ))
            .child(row(
                "Priority",
                Some("Higher wins.".into()),
                div().w(px(NUM_W)).child(draft.priority.clone()),
                theme,
            ))
            .child(row(
                "Bundle ids",
                Some("macOS bundle identifiers, comma separated.".into()),
                div().w(px(INPUT_W)).child(draft.bundle_id.clone()),
                theme,
            ))
            .child(row(
                "App names",
                Some("Binary or application names, comma separated.".into()),
                div().w(px(INPUT_W)).child(draft.binary.clone()),
                theme,
            ))
            .child(row(
                "Window title",
                Some("Regex against the focused window title (optional).".into()),
                div().w(px(INPUT_W)).child(draft.window_title.clone()),
                theme,
            ))
            .child(row(
                "Dictionaries",
                Some("Extra dictionary .toml paths while active, comma separated.".into()),
                div().w(px(INPUT_W)).child(draft.dictionaries.clone()),
                theme,
            ))
            .child(row(
                "Language",
                Some("e.g. de; empty inherits the session language.".into()),
                div().w(px(NUM_W)).child(draft.language.clone()),
                theme,
            ))
            .child(row(
                "Insertion mode",
                Some("Empty inherits the session setting.".into()),
                segmented(
                    "draft-mode",
                    vec![
                        (None, "Inherit".into()),
                        (Some(InsertionMode::InsertAtCursor), "Insert".into()),
                        (Some(InsertionMode::Clipboard), "Copy".into()),
                        (Some(InsertionMode::SendAsPrompt), "Prompt".into()),
                    ],
                    draft.insertion_mode,
                    theme,
                    {
                        let entity = entity.clone();
                        move |mode: Option<InsertionMode>, _, cx| {
                            entity.update(cx, |this, cx| {
                                if let Some(draft) = &mut this.draft {
                                    draft.insertion_mode = mode;
                                }
                                cx.notify();
                            });
                        }
                    },
                ),
                theme,
            ))
            .child(
                div()
                    .flex()
                    .gap(theme.space(2.0))
                    .child(
                        button("save-profile", "Save", ButtonKind::Primary, theme).on_click({
                            let entity = entity.clone();
                            move |_, _, cx| {
                                entity.update(cx, |this, cx| this.save_profile_draft(cx));
                            }
                        }),
                    )
                    .child(
                        button("cancel-profile", "Cancel", ButtonKind::Ghost, theme).on_click(
                            move |_, _, cx| {
                                entity.update(cx, |this, cx| {
                                    this.draft = None;
                                    cx.notify();
                                });
                            },
                        ),
                    ),
            );
        pane = card(theme).child(pane);
        pane.into_any_element()
    }
}

fn run_test(cx: &Context<SettingsView>, text: &str) -> String {
    if text.trim().is_empty() {
        return String::new();
    }
    let config = crate::runtime::model(cx).read_with(cx, |m, _| m.core.replacement.clone());
    match ReplacementEngine::from_config(&config) {
        Ok(engine) => engine.replace(text),
        Err(err) => format!("dictionary error: {err:#}"),
    }
}

fn scheme_scheme(scheme: &str) -> &'static str {
    match scheme {
        "oqto-dark" => "oqto-dark",
        "oqto-light" => "oqto-light",
        _ => "auto",
    }
}

fn matcher_summary(profile: &ContextProfile) -> String {
    let mut parts: Vec<String> = Vec::new();
    if !profile.matcher.bundle_id.is_empty() {
        parts.push(format!("bundle: {}", profile.matcher.bundle_id.join(", ")));
    }
    if !profile.matcher.binary.is_empty() {
        parts.push(format!("apps: {}", profile.matcher.binary.join(", ")));
    }
    if let Some(title) = &profile.matcher.window_title {
        parts.push(format!("title: /{title}/"));
    }
    if !profile.dictionaries.is_empty() {
        parts.push(format!("dicts: {}", profile.dictionaries.len()));
    }
    if let Some(lang) = &profile.language {
        parts.push(format!("lang: {lang}"));
    }
    parts.join(" · ")
}

impl Focusable for SettingsView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for SettingsView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.view(window, cx)
    }
}
