//! Read-only compiled capabilities for release/install verification.
//! Does not inspect configuration, access devices or load model/runtime libraries.
pub fn json() -> serde_json::Value {
    serde_json::json!({
        "schema":"ears.build-info/v1",
        "version":env!("CARGO_PKG_VERSION"),
        "source_commit":option_env!("EARS_SOURCE_COMMIT"),
        "os":std::env::consts::OS,"arch":std::env::consts::ARCH,
        "client_vad":cfg!(feature="client-vad"),
        "speaker_fastdiar":cfg!(feature="speaker-fastdiar"),
        "tinyasr":cfg!(feature="tinyasr"),
        "moonshine":cfg!(feature="moonshine"),
        "parakeet_rs":cfg!(feature="parakeet-rs"),
        "parakeet_tdt":cfg!(feature="parakeet-tdt"),
        "transcribe_cpp":cfg!(feature="transcribe-cpp"),
        "voxtral":cfg!(feature="voxtral"),
        "earlybird":cfg!(all(unix, feature = "earlybird")),
        "cohere_redux":cfg!(all(unix, feature = "cohere-redux")),
        "wake_native":cfg!(feature="wake-native"),
        "wake_models":cfg!(feature="wake-models"),
        "microphone_started":false,"models_loaded":false
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn capability_report_has_no_runtime_side_effect_contract() {
        let value = super::json();
        assert_eq!(value["client_vad"], cfg!(feature = "client-vad"));
        assert_eq!(
            value["speaker_fastdiar"],
            cfg!(feature = "speaker-fastdiar")
        );
        assert_eq!(
            value["cohere_redux"],
            cfg!(all(unix, feature = "cohere-redux"))
        );
        assert_eq!(value["earlybird"], cfg!(all(unix, feature = "earlybird")));
        assert_eq!(value["models_loaded"], false);
        assert_eq!(value["microphone_started"], false);
        assert!(value.get("config").is_none());
    }
}
