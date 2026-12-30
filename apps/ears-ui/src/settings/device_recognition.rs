//! Truthful recognition/connection presentation and the r3 disclosures.
//! Legacy inference metadata does not confer management authority or a model
//! catalog. Until capabilities are reported, model/language stay unknown.
use super::*;

impl NativeSettings {
    pub(super) fn recognition_action(&mut self, id: &str, cx: &mut Context<Self>) -> bool {
        match id {
            "details.speech" => {
                if self.details == receiver::Details::Speaker {
                    self.speaker_close(cx);
                }
                self.details = if self.details == receiver::Details::Speech {
                    receiver::Details::Closed
                } else {
                    receiver::Details::Speech
                };
                self.sync(cx);
            }
            "details.speaker" => {
                if self.details == receiver::Details::Speaker {
                    self.speaker_close(cx);
                    self.details = receiver::Details::Closed;
                } else {
                    self.details = receiver::Details::Speaker;
                    self.speaker_open(cx);
                }
                self.sync(cx);
            }
            "wake.enabled" => {
                let model = self.model.read(cx);
                if !model.recognizer_change_allowed() {
                    self.say("Finish dictation and let its final words settle before changing wake listening.",cx);
                } else {
                    cx.emit(Request::WakeEnabled(!model.core.dictation.wake.enabled));
                }
            }
            _ => return false,
        }
        true
    }
}

impl super::super::SettingsView {
    pub(in crate::settings) fn receiver_request(
        &mut self,
        native: &Entity<NativeSettings>,
        request: &Request,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match request {
            Request::Navigate(tab) => {
                // Keep the host's tab (and the remembered tab) in step with the device.
                self.select_tab(*tab, window, cx);
            }
            Request::Live(setting, value) => {
                self.commit_live(*setting, *value, cx);
                let error = self.live_error.clone();
                native.update(cx, |native, cx| native.live_result(error, cx));
            }
            Request::WakeEnabled(enabled) => {
                self.apply_wake_enabled(*enabled, cx);
                let error = self
                    .model
                    .read(cx)
                    .error
                    .as_ref()
                    .map(|e| e.message.clone());
                native.update(cx, |native, cx| {
                    native.say(
                        error.unwrap_or_else(|| {
                            format!(
                                "Wake listening {} for this dictation client.",
                                if *enabled { "enabled" } else { "disabled" }
                            )
                        }),
                        cx,
                    )
                });
            }
            Request::Server(alias) => {
                let alias = alias.clone();
                self.server
                    .update(cx, |field, cx| field.set_text(&alias, cx));
                self.apply_server(cx);
                let error = self
                    .model
                    .read(cx)
                    .error
                    .as_ref()
                    .map(|e| e.message.clone());
                if let Some(error) = error {
                    native.update(cx, |native, cx| native.say(error, cx));
                }
            }
        }
    }
}

pub(super) fn update(
    s: &mut Snapshot,
    model: &ModelView,
    chosen: &str,
    details: receiver::Details,
    speaker_new: bool,
    editing: bool,
) {
    write(s, model, chosen);
    let more = details == receiver::Details::Speech;
    scene::switch(s, "details.speech", more);
    // Name the action, not the contents: owners found "Speech & keys" unclear.
    scene::label(
        s,
        "details.speech",
        if more {
            "Fewer options"
        } else {
            "More options"
        },
    );
    scene::text(
        s,
        "head.capture",
        if more {
            "CAPTURE · MORE OPTIONS"
        } else {
            "CAPTURE"
        },
    );
    let connected =
        chosen == model.server && model.connection == ears::dictation::ConnectionState::Connected;
    if !editing {
        receiver::update(
            s,
            receiver::View {
                details,
                speaker_new,
                wake: model.wake_enabled && model.wake_configured,
                // Legacy servers report neither; never inferred from an engine name.
                engines: connected && model.backend.as_ref().is_some_and(|b| b.engines.len() > 1),
                model: connected && model_label(model).is_some(),
                language: chosen == model.server
                    && model.connection == ears::dictation::ConnectionState::Connected
                    && !language_choices(
                        model.backend.as_ref().map_or(&[][..], |b| &b.languages[..]),
                    )
                    .is_empty(),
                connect: chosen != model.server
                    || model.setup_mode
                    || model.connection == ears::dictation::ConnectionState::Disconnected,
            },
        );
    }
}

fn write_connection(s: &mut Snapshot, model: &ModelView, server_choice: &str) {
    let server = if server_choice.is_empty() {
        "Default"
    } else {
        server_choice
    };
    scene::text(s, "server", server);
    let pending = server_choice != model.server;
    let status = if pending {
        "Not in use"
    } else if model.setup_mode {
        "Not started"
    } else {
        match model.connection {
            ears::dictation::ConnectionState::Connected => "Connected",
            ears::dictation::ConnectionState::Connecting => "Connecting",
            ears::dictation::ConnectionState::Disconnected => "Offline",
        }
    };
    scene::text(s, "connection", status);
    scene::enable(
        s,
        "server.use",
        model.reconfigure_allowed
            && (pending
                || model.setup_mode
                || model.connection == ears::dictation::ConnectionState::Disconnected),
    );
    scene::label(
        s,
        "server.use",
        if model.connection == ears::dictation::ConnectionState::Disconnected && !pending {
            "Retry"
        } else {
            "Connect"
        },
    );
}

pub(super) fn write(s: &mut Snapshot, model: &ModelView, chosen: &str) {
    write_connection(s, model, chosen);
    let pending = chosen != model.server;
    let connected = !pending && model.connection == ears::dictation::ConnectionState::Connected;
    scene::text(s, "recognizer.engine", engine_text(model, connected));
    let label = if connected { model_label(model) } else { None };
    scene::text(
        s,
        "recognizer.model",
        label.unwrap_or_else(|| "Not reported".into()),
    );
    scene::text(
        s,
        "recognizer.note",
        if pending {
            "Connect to use the selected server"
        } else {
            "Not reported by this server"
        },
    );
    // An engine key is enabled only when the server listed more than one, so a
    // dimmed key always has a truthful reason on hover.
    let switchable = connected
        && model.reconfigure_allowed
        && model.backend.as_ref().is_some_and(|b| b.engines.len() > 1);
    for id in ["recognizer.engine.prev", "recognizer.engine.next"] {
        scene::enable(s, id, switchable);
        scene::describe(
            s,
            id,
            if !connected {
                "Connect to the server to see and switch its engines"
            } else if !model.reconfigure_allowed {
                "Finish dictation and let its final words settle before switching"
            } else if !switchable {
                "This server loaded one engine; start it with more engines to choose"
            } else {
                "Switch the recognizer engine on the open connection"
            },
        );
    }
    let mut phrases = model.wake_phrases.clone();
    phrases.sort();
    scene::text(
        s,
        "wake.phrases",
        if phrases.is_empty() {
            "No action bindings".into()
        } else {
            phrases.join(", ")
        },
    );
    scene::switch(s, "wake.enabled", model.wake_enabled);
    scene::label(
        s,
        "wake.enabled",
        if model.wake_enabled { "On" } else { "Off" },
    );
    scene::enable(
        s,
        "wake.enabled",
        model.reconfigure_allowed && (model.wake_configured || model.wake_enabled),
    );
    scene::text(
        s,
        "wake.hint",
        if !model.wake_configured {
            "Configure detector / bindings with ears wake"
        } else {
            "Off: use your shortcuts"
        },
    );
    // Endpoint and management facts live in the Status field's help text,
    // shown in the footer display when the pointer rests on Status.
    let endpoint = model
        .backend
        .as_ref()
        .map(|b| redacted_endpoint(&b.url))
        .unwrap_or_else(|| "no endpoint reported".into());
    scene::describe(
        s,
        "connection",
        &format!("{endpoint} · model management: CLI only, no reload from here"),
    );
    for id in ["server.prev", "server.next"] {
        scene::enable(s, id, model.reconfigure_allowed && model.servers > 0);
        // A dimmed key must say why on hover, not just refuse.
        scene::describe(
            s,
            id,
            if model.servers == 0 {
                "No other servers configured: add one under [dictation.servers] in config.toml"
            } else if !model.reconfigure_allowed {
                "Finish dictation and let its final words arrive, then choose a server"
            } else {
                "Choose a server, then press Connect"
            },
        );
    }
    // The existing explicit Connect boundary is retained; changing a shown
    // alias never claims a new actual recognizer or silently drops a capture.
    scene::label(
        s,
        "server.use",
        if !pending && model.connection == ears::dictation::ConnectionState::Disconnected {
            "Retry"
        } else {
            "Connect"
        },
    );
}

/// Engine shown in the Engine field: the id the server acknowledged, marked
/// with `…` while a switch is still unanswered. Never a name the server did not
/// state.
fn engine_text(model: &ModelView, connected: bool) -> String {
    if !connected {
        return "Not connected".into();
    }
    let confirmed = model
        .backend
        .as_ref()
        .and_then(|b| b.engine.as_deref())
        .unwrap_or("Not reported");
    if model
        .requested_engine
        .as_deref()
        .is_some_and(|requested| requested != confirmed)
    {
        format!("{confirmed}…")
    } else {
        confirmed.to_owned()
    }
}

/// Model label for the acknowledged engine, when the server advertised one that
/// says more than the engine id. A fine-tuned Moonshine export is thus
/// identifiable without a second selector.
fn model_label(model: &ModelView) -> Option<String> {
    let backend = model.backend.as_ref()?;
    let id = backend.engine.as_deref()?;
    backend
        .engines
        .iter()
        .find(|offer| offer.id == id)
        .map(|offer| offer.label.clone())
        .filter(|label| !label.is_empty() && label != id)
}

/// Live language choices in cycle order: Auto plus the receiver's short list,
/// each mapped to the exact code the connected engine advertised. Nothing the
/// engine did not offer is ever listed.
pub(super) fn language_choices(offered: &[String]) -> Vec<(String, &'static str)> {
    super::LANGUAGES
        .iter()
        .filter_map(|(code, label)| {
            let prefix = format!("{code}-");
            offered
                .iter()
                .find(|o| o.eq_ignore_ascii_case(code))
                .or_else(|| {
                    offered
                        .iter()
                        .find(|o| o.to_ascii_lowercase().starts_with(&prefix))
                })
                .map(|o| (o.clone(), *label))
        })
        .collect()
}

/// Position of a stored code (`de`, `de-DE`, `auto`) among the choices.
pub(super) fn language_index(choices: &[(String, &'static str)], code: &str) -> Option<usize> {
    let base = code.split(['-', '_']).next().unwrap_or(code);
    choices
        .iter()
        .position(|(c, _)| c.eq_ignore_ascii_case(code))
        .or_else(|| {
            choices.iter().position(|(c, _)| {
                c.split(['-', '_'])
                    .next()
                    .is_some_and(|b| b.eq_ignore_ascii_case(base))
            })
        })
}

/// The requested language, marked with `…` until the server confirms it.
pub(super) fn language_text(
    requested: &str,
    offered: &[String],
    confirmed: Option<&str>,
) -> String {
    let choices = language_choices(offered);
    let Some(index) = language_index(&choices, requested) else {
        return requested.to_ascii_uppercase();
    };
    let (code, label) = &choices[index];
    if confirmed.is_some_and(|c| c.eq_ignore_ascii_case(code)) {
        (*label).to_owned()
    } else {
        format!("{label}…")
    }
}

fn redacted_endpoint(value: &str) -> String {
    let clean = value.split(['?', '#']).next().unwrap_or("");
    let Some((scheme, rest)) = clean.split_once("://") else {
        return "Endpoint unavailable".into();
    };
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    format!(
        "{scheme}://{host}{}{}",
        if path.is_empty() { "" } else { "/" },
        path
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_engine_identity_never_turns_into_invented_model_or_language_capabilities() {
        let mut app = AppModel::new(
            ears::config::AppConfig::default(),
            crate::config::UiConfig::default(),
        );
        app.connection = ears::dictation::ConnectionState::Connected;
        app.backend = Some(ears::dictation::BackendInfo {
            engine: Some("moonshine".into()),
            ..Default::default()
        });
        let mut s = super::super::scene::initial();
        write(&mut s, &app.clone_view(), "");
        assert_eq!(
            s.control("recognizer.engine").unwrap().2.value.string(),
            Some("moonshine")
        );
        assert_eq!(
            s.control("recognizer.model").unwrap().2.value.string(),
            Some("Not reported")
        );
        let (d, c, _) = s.control("language").unwrap();
        assert!(!s.control_visible(d, c));
        write(&mut s, &app.clone_view(), "another server");
        assert_eq!(
            s.control("recognizer.engine").unwrap().2.value.string(),
            Some("Not connected")
        );
    }
    #[test]
    fn language_choices_only_list_codes_the_engine_offered() {
        let offered: Vec<String> = ["auto", "de-DE", "en", "ja-JP", "sv"]
            .map(String::from)
            .to_vec();
        let choices = language_choices(&offered);
        let codes: Vec<_> = choices.iter().map(|(c, _)| c.as_str()).collect();
        // Mapped to exact advertised codes; nothing unoffered (fr/es/it) appears.
        assert_eq!(codes, ["auto", "en", "de-DE", "ja-JP"]);
        assert!(language_choices(&[]).is_empty());
        assert_eq!(language_index(&choices, "de"), Some(2));
        assert_eq!(language_index(&choices, "fr"), None);
        // Confirmed by the server: plain label; requested only: pending mark.
        assert_eq!(language_text("de", &offered, Some("de-DE")), "German");
        assert_eq!(language_text("de", &offered, Some("auto")), "German…");
        assert_eq!(language_text("auto", &offered, Some("auto")), "Auto");
        assert_eq!(language_text("auto", &offered, None), "Auto…");
    }

    #[test]
    fn language_field_appears_only_for_a_connected_engine_that_offers_choices() {
        let mut app = AppModel::new(
            ears::config::AppConfig::default(),
            crate::config::UiConfig::default(),
        );
        app.connection = ears::dictation::ConnectionState::Connected;
        app.backend = Some(ears::dictation::BackendInfo {
            engine: Some("moonshine".into()),
            ..Default::default()
        });
        let shown = |app: &AppModel| {
            let mut s = super::super::scene::initial();
            update(
                &mut s,
                &app.clone_view(),
                &app.ui.dictation.server,
                Default::default(),
                false,
                false,
            );
            let (d, c, _) = s.control("language").unwrap();
            s.control_visible(d, c)
        };
        assert!(!shown(&app), "fixed-language engine: no selector");
        app.backend.as_mut().unwrap().languages = vec!["auto".into(), "de".into()];
        assert!(shown(&app));
        app.connection = ears::dictation::ConnectionState::Disconnected;
        assert!(!shown(&app), "no selector without a live connection");
    }

    #[test]
    fn engine_readout_states_only_the_acknowledged_engine_and_its_label() {
        let mut app = AppModel::new(
            ears::config::AppConfig::default(),
            crate::config::UiConfig::default(),
        );
        app.connection = ears::dictation::ConnectionState::Connected;
        app.backend = Some(ears::dictation::BackendInfo {
            engine: Some("moonshine".into()),
            engines: vec![
                ears::EngineOffer {
                    id: "parakeet-rs".into(),
                    label: "nemotron-3.5-asr-streaming-0.6b-onnx".into(),
                },
                ears::EngineOffer {
                    id: "moonshine".into(),
                    label: "moonshine-tiny-de-ft".into(),
                },
            ],
            ..Default::default()
        });
        let mut s = super::super::scene::initial();
        write(&mut s, &app.clone_view(), "");
        assert_eq!(
            s.control("recognizer.engine").unwrap().2.value.string(),
            Some("moonshine")
        );
        // The fine-tuned export is named, so it cannot be confused with the base.
        assert_eq!(
            s.control("recognizer.model").unwrap().2.value.string(),
            Some("moonshine-tiny-de-ft")
        );

        // A request alone never claims a switch: the acknowledged engine stays,
        // marked while the server has not answered.
        app.requested_engine = Some("parakeet-rs".into());
        let mut s = super::super::scene::initial();
        write(&mut s, &app.clone_view(), "");
        assert_eq!(
            s.control("recognizer.engine").unwrap().2.value.string(),
            Some("moonshine…")
        );

        // A label that only repeats the id states no model.
        app.requested_engine = None;
        app.backend.as_mut().unwrap().engines = vec![ears::EngineOffer {
            id: "moonshine".into(),
            label: "moonshine".into(),
        }];
        let mut s = super::super::scene::initial();
        write(&mut s, &app.clone_view(), "");
        assert_eq!(
            s.control("recognizer.model").unwrap().2.value.string(),
            Some("Not reported")
        );
    }

    #[test]
    fn engine_field_is_a_selector_only_when_the_server_lists_several_engines() {
        let mut app = AppModel::new(
            ears::config::AppConfig::default(),
            crate::config::UiConfig::default(),
        );
        app.connection = ears::dictation::ConnectionState::Connected;
        app.backend = Some(ears::dictation::BackendInfo {
            engine: Some("parakeet-rs".into()),
            engines: vec![ears::EngineOffer {
                id: "parakeet-rs".into(),
                label: "nemotron-3.5-asr-streaming-0.6b-onnx".into(),
            }],
            ..Default::default()
        });
        let keys_shown = |app: &AppModel| {
            let mut s = super::super::scene::initial();
            update(
                &mut s,
                &app.clone_view(),
                &app.ui.dictation.server,
                Default::default(),
                false,
                false,
            );
            ["recognizer.engine.prev", "recognizer.engine.next"]
                .into_iter()
                .all(|id| {
                    let (d, c, _) = s.control(id).unwrap();
                    s.control_visible(d, c)
                })
        };
        // One loaded engine is a readout: no key that cannot do anything.
        assert!(!keys_shown(&app));
        app.backend
            .as_mut()
            .unwrap()
            .engines
            .push(ears::EngineOffer {
                id: "moonshine".into(),
                label: "moonshine-tiny-de-ft".into(),
            });
        assert!(keys_shown(&app));
        app.connection = ears::dictation::ConnectionState::Disconnected;
        assert!(!keys_shown(&app), "no selector without a live connection");
    }

    /// The former lone Connection key's details are the Status field's help.
    #[test]
    fn status_help_carries_the_redacted_endpoint_and_management_limits() {
        let mut app = AppModel::new(
            ears::config::AppConfig::default(),
            crate::config::UiConfig::default(),
        );
        app.connection = ears::dictation::ConnectionState::Connected;
        app.backend = Some(ears::dictation::BackendInfo {
            url: "wss://user:secret@asr.example.test/session?token=x".into(),
            ..Default::default()
        });
        let mut s = super::super::scene::initial();
        write(&mut s, &app.clone_view(), "");
        let help = &s.control("connection").unwrap().1.description;
        assert!(help.contains("wss://asr.example.test/session"), "{help}");
        assert!(
            !help.contains("secret") && !help.contains("token"),
            "{help}"
        );
        assert!(help.contains("CLI only"), "{help}");
        assert!(s.control("details.connection").is_none(), "no lone key");
    }

    #[test]
    fn endpoint_readout_never_echoes_url_credentials_query_or_fragment() {
        assert_eq!(
            redacted_endpoint("wss://user:password@asr.example.test/session?token=secret#private"),
            "wss://asr.example.test/session"
        );
        assert_eq!(
            redacted_endpoint("ws://127.0.0.1:8765"),
            "ws://127.0.0.1:8765"
        );
    }
}
