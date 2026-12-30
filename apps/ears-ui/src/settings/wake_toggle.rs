//! Persist wake intent before restarting only this paused dictation client.
use super::*;

impl SettingsView {
    pub(super) fn apply_wake_enabled(&mut self, enabled: bool, cx: &mut Context<Self>) {
        let (allowed, preview, running, previous, configured) = self.model.read_with(cx, |m, _| {
            (
                m.recognizer_change_allowed(),
                m.configuration_is_preview,
                m.engine_running(),
                m.core.dictation.wake.enabled,
                ears::wake_settings::configured(&m.core.dictation.wake),
            )
        });
        let result = if !allowed {
            Err(anyhow::anyhow!(
                "Finish dictation and wait for its final words before changing wake listening"
            ))
        } else if enabled && !configured {
            Err(anyhow::anyhow!(
                "Configure a wake detector and action first (ears wake list / bind)"
            ))
        } else if preview {
            let mut wake = self.model.read(cx).core.dictation.wake.clone();
            wake.enabled = enabled;
            Ok(wake)
        } else {
            ears::config::AppConfig::path()
                .and_then(|path| ears::wake_settings::persist_enabled(&path, previous, enabled))
        };
        match result {
            Ok(wake) => {
                self.model.update(cx, |m, cx| {
                    m.core.dictation.wake = wake;
                    m.error = None;
                    cx.notify();
                });
                if running && !preview {
                    runtime::restart_engine(cx);
                }
            }
            Err(error) => self.model.update(cx, |m, cx| {
                m.error = Some(crate::app::UiError {
                    kind: crate::app::ErrorKind::Other,
                    message: format!("Wake listening not changed: {error:#}"),
                    since: std::time::Instant::now(),
                });
                cx.notify();
            }),
        }
    }
}
