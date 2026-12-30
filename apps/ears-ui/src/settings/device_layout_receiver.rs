//! r3 anatomy over the incumbent receiver parts. No material, font, pitch or
//! interaction implementation is replaced here. The face keeps one fixed size,
//! so the layout uses a shared row grid and swaps secondary detail sets in place
//! (inside the plate that owns them) instead of parking them in a service bay.
use super::*;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::settings) enum Details {
    #[default]
    Closed,
    Speech,
    /// Speaker setup and its live test swap both lower plates in place.
    Speaker,
}

#[derive(Clone, Copy, Debug, Default)]
pub(in crate::settings) struct View {
    pub details: Details,
    pub wake: bool,
    /// The connected server reported a valid language choice.
    pub language: bool,
    /// The connected server listed more than one loaded engine, so the Engine
    /// field is a selector; one engine (or none listed) stays a readout.
    pub engines: bool,
    /// The connected server reported its actual model.
    pub model: bool,
    pub connect: bool,
    /// Speaker setup is enrolling a new identity: a name field replaces the target readout.
    pub speaker_new: bool,
}

/// Idle text of the footer display: the display is always lit, never an empty well.
pub(in crate::settings) const IDLE: &str = "Changes apply immediately";

/// Plate edges. Every plate keeps at least PAD between its edge and controls.
const RECOGNITION: (f64, f64) = (7.0, 15.2);
const LOWER: (f64, f64) = (-14.8, 6.2);
const FOOTER: (f64, f64) = (-20.0, -15.6);
/// One grammar on the Dictation face: every field is a legend with its value
/// directly below. Recognition is one row of fields: header, legends, values.
const REC: [f64; 3] = [13.2, 11.0, 9.0];
/// Capture/Delivery: plate header, then four field rows (legend, value) that
/// line up across both plates.
const HEAD: f64 = 4.2;
const FIELDS: [(f64, f64); 4] = [(2.0, 0.0), (-2.2, -4.2), (-6.4, -8.4), (-10.6, -12.6)];
const FOOTER_Y: f64 = -17.8;
/// Two matrix rows: enough for help and messages without a deep empty well.
const FOOTER_DISPLAY: f64 = 2.8;
const DETAILS_KEY: f64 = 13.6;
/// Right edge of the Profiles list plate: list one third, editor two thirds.
const PROFILE_SPLIT: f64 = -9.2;
/// Row pitch of the form and list pages (the incumbent 2.4-unit slot).
const PITCH_ROW: f64 = 2.4;
/// Width of a latching On/Off key under its legend.
const SWITCH_KEY: f64 = 6.4;

pub(super) fn initial(mut s: Snapshot) -> Snapshot {
    let mut b = Builder {
        controls: Vec::new(),
        states: Default::default(),
        page: PAGE,
    };
    let span = Span {
        left: -29.2,
        right: 29.2,
    };
    for (id, label, kind, help) in [
        (
            "head.recognition",
            "RECOGNITION",
            "heading",
            "The recognizer on the selected execution server",
        ),
        (
            "head.capture",
            "CAPTURE",
            "heading",
            "Microphone, shortcuts and pause after silence",
        ),
        (
            "head.delivery",
            "DELIVERY",
            "heading",
            "Where text goes and how listening starts",
        ),
        (
            "label.mic",
            "Microphone",
            "legend",
            "The input dictation listens to",
        ),
        (
            "recognizer.engine",
            "Engine",
            "readout",
            "Engine acknowledged by the connected server",
        ),
        (
            "recognizer.engine.prev",
            "◀",
            "button",
            "Switch to the previous engine the connected server loaded",
        ),
        (
            "recognizer.engine.next",
            "▶",
            "button",
            "Switch to the next engine the connected server loaded",
        ),
        (
            "recognizer.model",
            "Model",
            "readout",
            "The model the connected server reports; model reload is not available",
        ),
        (
            "label.recognizer.engine",
            "Engine",
            "legend",
            "The connected server's recognizer runtime",
        ),
        (
            "label.recognizer.model",
            "Model",
            "legend",
            "The server's actual model, when advertised",
        ),
        (
            "recognizer.note",
            "Not reported by this server",
            "heading",
            "No model name or language choice is shown without a reported capability",
        ),
        (
            "details.speech",
            "More options",
            "toggle",
            "Speech threshold, key mode, Esc cancels and the next-profile shortcut",
        ),
        (
            "wake.enabled",
            "Off",
            "toggle",
            "Enable or disable the configured local wake detector while dictation is paused",
        ),
        (
            "label.wake.enabled",
            "Wake listening",
            "legend",
            "A configured detector and action bindings are required",
        ),
        (
            "wake.phrases",
            "Wake phrases",
            "readout",
            "Configured wake action bindings; manage them with ears wake list / bind / unbind",
        ),
        (
            "label.wake.phrases",
            "Wake phrases",
            "legend",
            "Wake action bindings from config.toml",
        ),
        (
            "prof.empty.head",
            "PROFILES",
            "heading",
            "Per-app dictation settings",
        ),
        (
            "prof.empty.line1",
            "Profiles adapt dictation to the app you are working in.",
            "legend",
            "Nothing changes until you create one",
        ),
        (
            "prof.empty.match",
            "Match",
            "legend",
            "How a profile recognises the app",
        ),
        (
            "prof.empty.match.text",
            "an app by bundle id or name, or a window title",
            "heading",
            "",
        ),
        (
            "prof.empty.apply",
            "Apply",
            "legend",
            "What a profile changes",
        ),
        (
            "prof.empty.apply.text",
            "its dictionaries, recognition language and how text is inserted",
            "heading",
            "",
        ),
        (
            "prof.empty.priority",
            "Priority",
            "legend",
            "When several profiles match",
        ),
        (
            "prof.empty.priority.text",
            "the highest-priority matching profile wins",
            "heading",
            "",
        ),
        (
            "prof.empty.new",
            "New profile",
            "button",
            "Create your first profile",
        ),
        (
            "prof.empty.examples",
            "EXAMPLES",
            "heading",
            "Ready-made starting points; nothing is saved until you press Save",
        ),
        (
            "prof.empty.prompt",
            "Copy agent prompt",
            "button",
            "Copy instructions a coding agent can follow to create profiles for you (same as ears profile prompt)",
        ),
        (
            "label.prof.empty.file",
            "File",
            "legend",
            "Profiles are plain TOML; edit the file or use ears profile add",
        ),
        (
            "prof.empty.file",
            "profiles.toml",
            "readout",
            "Profiles file; eaRS reloads it when it changes",
        ),
        (
            "prof.hint",
            "Choose a profile on the left to edit it, or press New profile.",
            "heading",
            "Nothing is selected",
        ),
        (
            "wake.hint",
            "Off: use your shortcuts",
            "heading",
            "Wake tuning is hidden while wake listening is off",
        ),
        (
            "details.speaker",
            "Speaker",
            "toggle",
            "Choose or enroll the speaker for wake annotation, and test identification",
        ),
        (
            "head.speaker",
            "SPEAKER",
            "heading",
            "Who wake annotation compares against, from your voice registry",
        ),
        (
            "head.test",
            "SPEAKER TEST",
            "heading",
            "Say the wake phrase; nothing is typed, run or saved while testing",
        ),
        (
            "label.spk.voice",
            "Speaker",
            "legend",
            "Identities in your voice registry",
        ),
        ("spk.voice", "Speaker", "readout", "The speaker shown below"),
        ("spk.voice.prev", "◀", "button", "Previous speaker"),
        ("spk.voice.next", "▶", "button", "Next speaker"),
        (
            "spk.use",
            "Use",
            "button",
            "Use this speaker for wake annotation and the test; annotation stays as it is",
        ),
        (
            "label.spk.profile",
            "Voice profile",
            "legend",
            "Recognition profile for wake phrases",
        ),
        (
            "spk.profile",
            "",
            "readout",
            "Whether this speaker can be recognised",
        ),
        (
            "label.spk.annotate",
            "Annotate wakes",
            "legend",
            "Annotation only; never filters",
        ),
        (
            "spk.annotate",
            "Off",
            "toggle",
            "Note who said each wake phrase in the local wake log. Never filters or blocks",
        ),
        (
            "label.spk.reference",
            "Reference",
            "legend",
            "One short recording of the wake phrase",
        ),
        (
            "spk.reference",
            "Record",
            "button",
            "Record the wake phrase once; dictation pauses while you record",
        ),
        ("spk.play", "Play", "button", "Listen to the reference"),
        (
            "spk.import",
            "Import",
            "button",
            "Use a mono 24 kHz WAV instead",
        ),
        (
            "spk.discard",
            "Discard",
            "button",
            "Delete the reference; nothing was saved",
        ),
        (
            "label.spk.name",
            "New speaker name",
            "legend",
            "A display name; the id is assigned",
        ),
        ("spk.name", "", "text", "Display name for the new speaker"),
        (
            "label.spk.target",
            "Enroll",
            "legend",
            "What enrollment changes",
        ),
        ("spk.target", "", "readout", "What enrollment changes"),
        (
            "spk.enroll",
            "Enroll",
            "button",
            "Save the reference and its voice profile for recognition only",
        ),
        (
            "label.spk.expected",
            "Who is speaking",
            "legend",
            "State the truth before each try",
        ),
        (
            "spk.expected",
            "",
            "readout",
            "Ground truth for the next tries",
        ),
        ("spk.expected.prev", "◀", "button", "Change who is speaking"),
        ("spk.expected.next", "▶", "button", "Change who is speaking"),
        (
            "label.spk.test",
            "Test",
            "legend",
            "Wakes are scored, not acted on",
        ),
        (
            "spk.test",
            "Off",
            "toggle",
            "Score each wake against the speaker; nothing is typed, run or saved",
        ),
        (
            "label.spk.miss",
            "Wake missed",
            "legend",
            "You said it and nothing fired",
        ),
        (
            "spk.miss",
            "Missed",
            "button",
            "Count a wake phrase the detector did not hear",
        ),
        (
            "label.spk.last",
            "Last try",
            "legend",
            "The most recent wake and its outcome",
        ),
        (
            "spk.last",
            "",
            "readout",
            "The most recent wake and its outcome",
        ),
        (
            "label.spk.tally",
            "Tally",
            "legend",
            "This session only; nothing is stored",
        ),
        (
            "spk.tally",
            "",
            "readout",
            "Correct, wrong, no decision and missed wakes",
        ),
        ("spk.reset", "Reset", "button", "Clear the tally"),
    ] {
        b.add(
            id,
            "ears.left",
            kind,
            label,
            help,
            span,
            0.0,
            ROW,
            match kind {
                "toggle" => Json::Bool(false),
                "button" => Json::Null,
                "text" => Json::String(String::new()),
                _ => Json::String(label.into()),
            },
        );
    }
    for (i, (example, about)) in ears::profiles::examples().into_iter().enumerate() {
        for (id, label, kind, help) in [
            (
                format!("prof.example.{i}"),
                "Use".to_owned(),
                "button",
                format!(
                    "Open the {} example in the editor to review and save",
                    example.name
                ),
            ),
            (
                format!("prof.example.{i}.name"),
                example.name.clone(),
                "legend",
                String::new(),
            ),
            (
                format!("prof.example.{i}.text"),
                about.to_owned(),
                "heading",
                String::new(),
            ),
        ] {
            b.add(
                &id,
                "ears.left",
                kind,
                &label,
                &help,
                span,
                0.0,
                ROW,
                if kind == "button" {
                    Json::Null
                } else {
                    Json::String(label.clone())
                },
            );
        }
    }
    let base = s.scene.devices[0].controls.len() as i32;
    for control in b.controls {
        let mut control: Control = serde_json::from_value(control).expect("receiver control");
        if control.tab_index >= 0 {
            control.tab_index += base;
        }
        // Profiles empty-state and hint parts belong to the Profiles page.
        if control.id.starts_with("prof.") || control.id.starts_with("label.prof.") {
            control.page = "profiles".into();
        }
        s.scene.devices[0].controls.push(control);
    }
    for (id, state) in b.states {
        s.state
            .controls
            .insert(id, serde_json::from_value(state).expect("receiver state"));
    }
    for (id, page, (bottom, top)) in [
        ("ears.recognition", PAGE, RECOGNITION),
        ("ears.footer", "*", FOOTER),
        ("ears.capture", PAGE, LOWER),
        ("ears.delivery", PAGE, LOWER),
        ("ears.dict.tools", "dictionaries", RECOGNITION),
        ("ears.dict.list", "dictionaries", LOWER),
        ("ears.prof.list", "profiles", (LOWER.0, RECOGNITION.1)),
        ("ears.prof.edit", "profiles", (LOWER.0, RECOGNITION.1)),
        ("ears.prof.empty", "__inactive", (LOWER.0, RECOGNITION.1)),
    ] {
        let (left, right) = match id {
            "ears.capture" => (-EDGE, -GAP / 2.0),
            "ears.delivery" => (GAP / 2.0, EDGE),
            "ears.prof.list" => (-EDGE, PROFILE_SPLIT - GAP / 2.0),
            "ears.prof.edit" => (PROFILE_SPLIT + GAP / 2.0, EDGE),
            _ => (-EDGE, EDGE),
        };
        let mut panel = module(id, left, right, bottom, top);
        panel["page"] = json!(page);
        s.scene.devices[0]
            .panels
            .push(serde_json::from_value(panel).expect("receiver plate"));
    }
    // The footer display is always lit glass: hover help, messages and test
    // transcripts replace its idle line without any geometry change.
    if let Some(display) = s.scene.devices[0]
        .controls
        .iter_mut()
        .find(|c| c.id == "display")
    {
        display.material = "glass".into();
        display.presentation = device_scene::Presentation::Matrix;
    }
    // Move the unchanged secondary panes up into the room released by the old
    // status wall, with the same heading inset as the dictation plates. Their
    // controls and text/draft/action ids are retained.
    let old_heading = s.control("ov.head.island").unwrap().1.rect.y;
    let shift = REC[0] - old_heading;
    for c in &mut s.scene.devices[0].controls {
        if !["*", PAGE].contains(&c.page.as_str()) {
            c.rect.y += shift;
        }
    }
    dictionaries_layout(&mut s);
    profiles_layout(&mut s);
    profiles_state(&mut s, true, false);
    update(&mut s, View::default());
    s
}

/// Dictionaries: a tools plate the size of Recognition (Add entry, Try it),
/// then the entry list across the full width.
fn dictionaries_layout(s: &mut Snapshot) {
    let (tools, list) = ("ears.dict.tools", "ears.dict.list");
    let add = Span {
        left: -29.2,
        right: 2.0,
    };
    let try_it = Span {
        left: 3.6,
        right: 29.2,
    };
    place(
        s,
        "dict.head.add",
        tools,
        add.left,
        add.right,
        REC[0],
        HEADING,
    );
    place(
        s,
        "dict.head.try",
        tools,
        try_it.left,
        try_it.right,
        REC[0],
        HEADING,
    );
    let write = Span {
        left: add.left,
        right: -19.6,
    };
    let heard = Span {
        left: -18.8,
        right: -6.0,
    };
    let key = Span {
        left: -5.2,
        right: add.right,
    };
    let phrase = Span {
        left: try_it.left,
        right: 15.6,
    };
    let result = Span {
        left: 16.4,
        right: try_it.right,
    };
    for (id, span) in [
        ("dict.write", write),
        ("dict.heard", heard),
        ("dict.phrase", phrase),
        ("dict.result", result),
    ] {
        place(
            s,
            &format!("label.{id}"),
            tools,
            span.left,
            span.right,
            REC[1],
            ROW,
        );
        place(s, id, tools, span.left, span.right, REC[2], ROW);
    }
    place(s, "dict.add", tools, key.left, key.right, REC[2], ROW);

    // List: headings, rows, then pager and file on the bottom row.
    let top = LOWER.1 - PAD - HEADING / 2.0 - INNER;
    let row = Span {
        left: -29.2,
        right: 29.2 - SIDE_KEY - INNER,
    };
    let narrow = Span {
        right: row.left + (row.width() - GAP) / 3.0,
        ..row
    };
    let wide = Span {
        left: narrow.right + GAP,
        ..row
    };
    place(
        s,
        "dict.head.write",
        list,
        narrow.left,
        narrow.right,
        top,
        HEADING,
    );
    place(
        s,
        "dict.head.heard",
        list,
        wide.left,
        wide.right,
        top,
        HEADING,
    );
    let first = top - HEADING / 2.0 - INNER - ROW / 2.0 - INNER;
    for i in 0..DICT_ROWS {
        let y = first - i as f64 * (ROW + INNER);
        let id = format!("dict.entry.{i}");
        place(
            s,
            &format!("{id}.write"),
            list,
            narrow.left,
            narrow.right,
            y,
            ROW,
        );
        place(s, &id, list, wide.left, wide.right, y, ROW);
        place(
            s,
            &format!("{id}.remove"),
            list,
            29.2 - SIDE_KEY,
            29.2,
            y,
            ROW,
        );
    }
    let bottom = LOWER.0 + PAD + ROW / 2.0;
    let pager = Span {
        left: -29.2,
        right: narrow.right,
    };
    place(
        s,
        "dict.page.prev",
        list,
        pager.left,
        pager.left + SIDE_KEY,
        bottom,
        ROW,
    );
    place(
        s,
        "dict.page",
        list,
        pager.left + SIDE_KEY + INNER,
        pager.right - SIDE_KEY - INNER,
        bottom,
        ROW,
    );
    place(
        s,
        "dict.page.next",
        list,
        pager.right - SIDE_KEY,
        pager.right,
        bottom,
        ROW,
    );
    place(s, "dict.file", list, wide.left, 29.2, bottom, ROW);
    // The file is shown on the list's own row; its old heading is not needed.
    place(
        s,
        "dict.head.file",
        list,
        wide.left,
        wide.right,
        top,
        HEADING,
    );
    visible(s, "dict.head.file", false);
}

/// Profiles: a narrow list plate and a wide editor plate, or (with no
/// profiles yet) one full-width plate that explains profiles and offers the
/// first one. Positions are fixed; `profiles_state` switches between them.
fn profiles_layout(s: &mut Snapshot) {
    let (list, edit, empty) = ("ears.prof.list", "ears.prof.edit", "ears.prof.empty");
    let top = RECOGNITION.1 - PAD - ROW / 2.0;
    let lspan = Span {
        left: -29.2,
        right: PROFILE_SPLIT - GAP / 2.0 - PAD,
    };
    place(
        s,
        "prof.head.list",
        list,
        lspan.left,
        lspan.right,
        top,
        HEADING,
    );
    for i in 0..PROFILE_ROWS {
        let y = top - (i + 1) as f64 * PITCH_ROW;
        place(
            s,
            &format!("prof.item.{i}"),
            list,
            lspan.left,
            lspan.right,
            y,
            ROW,
        );
    }
    let pager_y = top - (PROFILE_ROWS + 1) as f64 * PITCH_ROW;
    place(
        s,
        "prof.page.prev",
        list,
        lspan.left,
        lspan.left + SIDE_KEY,
        pager_y,
        ROW,
    );
    place(
        s,
        "prof.page",
        list,
        lspan.left + SIDE_KEY + INNER,
        lspan.right - SIDE_KEY - INNER,
        pager_y,
        ROW,
    );
    place(
        s,
        "prof.page.next",
        list,
        lspan.right - SIDE_KEY,
        lspan.right,
        pager_y,
        ROW,
    );
    place(
        s,
        "prof.new",
        list,
        lspan.left,
        lspan.right,
        pager_y - PITCH_ROW,
        ROW,
    );

    let espan = Span {
        left: PROFILE_SPLIT + GAP / 2.0 + PAD,
        right: 29.2,
    };
    let label = espan.first(LABEL_WIDTH);
    let value = Span {
        left: label.right + GAP,
        ..espan
    };
    place(
        s,
        "prof.head.edit",
        edit,
        espan.left,
        espan.right,
        top,
        HEADING,
    );
    place(
        s,
        "prof.hint",
        edit,
        espan.left,
        espan.right,
        top - PITCH_ROW,
        HEADING,
    );
    let rows = [
        ("prof.name", false),
        ("prof.priority", true),
        ("prof.bundles", false),
        ("prof.apps", false),
        ("prof.title", false),
        ("prof.dicts", false),
        ("prof.lang", true),
        ("prof.insert", true),
    ];
    for (i, (id, stepper)) in rows.into_iter().enumerate() {
        let y = top - (i + 1) as f64 * PITCH_ROW;
        place(
            s,
            &format!("label.{id}"),
            edit,
            label.left,
            label.right,
            y,
            ROW,
        );
        if stepper {
            place(
                s,
                &format!("{id}.prev"),
                edit,
                value.left,
                value.left + SIDE_KEY,
                y,
                ROW,
            );
            place(
                s,
                id,
                edit,
                value.left + SIDE_KEY + INNER,
                value.right - SIDE_KEY - INNER,
                y,
                ROW,
            );
            place(
                s,
                &format!("{id}.next"),
                edit,
                value.right - SIDE_KEY,
                value.right,
                y,
                ROW,
            );
        } else {
            place(s, id, edit, value.left, value.right, y, ROW);
        }
    }
    let actions_y = top - (rows.len() + 1) as f64 * PITCH_ROW;
    for (id, span) in ["prof.save", "prof.delete", "prof.revert"]
        .into_iter()
        .zip(espan.tracks(3, GAP))
    {
        place(s, id, edit, span.left, span.right, actions_y, ROW);
    }

    // Empty state: intro, how it works, ready-made examples, then the actions
    // and the file: enough for someone new to understand profiles here.
    let band = Span {
        left: -29.2,
        right: 29.2,
    };
    place(
        s,
        "prof.empty.head",
        empty,
        band.left,
        band.right,
        top,
        HEADING,
    );
    place(
        s,
        "prof.empty.line1",
        empty,
        band.left,
        band.right,
        10.4,
        ROW,
    );
    let caption = Span {
        left: band.left + LABEL_WIDTH + GAP,
        ..band
    };
    for (i, id) in [
        "prof.empty.match",
        "prof.empty.apply",
        "prof.empty.priority",
    ]
    .into_iter()
    .enumerate()
    {
        let y = 7.8 - i as f64 * (ROW + INNER);
        place(s, id, empty, band.left, band.left + LABEL_WIDTH, y, ROW);
        place(
            s,
            &format!("{id}.text"),
            empty,
            caption.left,
            caption.right,
            y,
            HEADING,
        );
    }
    place(
        s,
        "prof.empty.examples",
        empty,
        band.left,
        band.right,
        1.2,
        HEADING,
    );
    let key = band.first(6.4);
    let name = Span {
        left: key.right + GAP,
        right: key.right + GAP + LABEL_WIDTH,
    };
    let about = Span {
        left: name.right + GAP,
        ..band
    };
    for i in 0..ears::profiles::examples().len() {
        let y = -0.8 - i as f64 * (ROW + 0.6);
        place(
            s,
            &format!("prof.example.{i}"),
            empty,
            key.left,
            key.right,
            y,
            ROW,
        );
        place(
            s,
            &format!("prof.example.{i}.name"),
            empty,
            name.left,
            name.right,
            y,
            ROW,
        );
        place(
            s,
            &format!("prof.example.{i}.text"),
            empty,
            about.left,
            about.right,
            y,
            HEADING,
        );
    }
    let new = band.first(13.6);
    place(s, "prof.empty.new", empty, new.left, new.right, -8.6, ROW);
    place(
        s,
        "prof.empty.prompt",
        empty,
        new.right + GAP,
        new.right + GAP + 16.0,
        -8.6,
        ROW,
    );
    place(
        s,
        "label.prof.empty.file",
        empty,
        band.left,
        band.left + LABEL_WIDTH,
        -12.4,
        ROW,
    );
    place(
        s,
        "prof.empty.file",
        empty,
        caption.left,
        caption.right,
        -12.4,
        ROW,
    );
    let path = ears::profiles::profiles_path().display().to_string();
    s.state
        .controls
        .get_mut("prof.empty.file")
        .expect("profiles file")
        .value = device_scene::Value(json!(path));
}

/// Profiles state: the empty plate when there are no profiles and nothing is
/// being created; otherwise list + editor, with the editor's fields shown only
/// while a profile is open (a hint replaces them when nothing is selected).
pub(in crate::settings) fn profiles_state(s: &mut Snapshot, empty: bool, open: bool) {
    let first_run = empty && !open;
    for p in &mut s.scene.devices[0].panels {
        let page = match p.id.as_str() {
            "ears.prof.empty" => first_run,
            "ears.prof.list" | "ears.prof.edit" => !first_run,
            _ => continue,
        };
        p.page = if page { "profiles" } else { "__inactive" }.into();
    }
    let editor = [
        "prof.name",
        "prof.priority",
        "prof.priority.prev",
        "prof.priority.next",
        "prof.bundles",
        "prof.apps",
        "prof.title",
        "prof.dicts",
        "prof.lang",
        "prof.lang.prev",
        "prof.lang.next",
        "prof.insert",
        "prof.insert.prev",
        "prof.insert.next",
        "prof.save",
        "prof.delete",
        "prof.revert",
    ];
    // Fields and displays come back with the editor; keys keep the
    // availability the page writer gave them.
    let keys = [
        "prof.priority.prev",
        "prof.priority.next",
        "prof.lang.prev",
        "prof.lang.next",
        "prof.insert.prev",
        "prof.insert.next",
        "prof.save",
        "prof.delete",
        "prof.revert",
    ];
    for id in editor {
        let state = s.state.controls.get_mut(id).expect("profile editor");
        if !open {
            state.visible = false;
            state.enabled = false;
        } else if !keys.contains(&id) {
            state.visible = true;
            state.enabled = true;
        }
        let label = format!("label.{id}");
        if let Some(state) = s.state.controls.get_mut(&label) {
            state.visible = open;
        }
    }
    visible(s, "prof.hint", !open);
}

/// Columns and the most matrix rows the footer display's rectangle holds.
pub(in crate::settings) fn display_capacity(s: &Snapshot) -> (usize, usize) {
    let (_, c, _) = s.control("display").expect("footer display");
    let cols = c.matrix.as_ref().map_or(40, |m| m.cols as usize);
    (cols, rows_for(c.rect.height) as usize)
}

/// Write already-wrapped footer lines, vertically centred: the display keeps
/// one rectangle (so hit testing never changes) but uses only as many matrix
/// rows as there are lines, centred in that rectangle.
pub(in crate::settings) fn set_display_lines(s: &mut Snapshot, lines: &str) {
    let control = s.scene.devices[0]
        .controls
        .iter_mut()
        .find(|c| c.id == "display")
        .expect("footer display");
    let height = control.rect.height;
    let most = rows_for(height);
    let rows = (lines.lines().count() as u32).clamp(1, most);
    let matrix = control.matrix.as_mut().expect("footer matrix");
    matrix.rows = rows;
    matrix.padding_y = (height - ((rows - 1) * 8 + 7) as f64 * PITCH) / 2.0;
    s.state
        .controls
        .get_mut("display")
        .expect("footer state")
        .value = device_scene::Value(json!(lines));
}

fn place(s: &mut Snapshot, id: &str, module: &str, left: f64, right: f64, y: f64, height: f64) {
    let c = s.scene.devices[0]
        .controls
        .iter_mut()
        .find(|c| c.id == id)
        .unwrap_or_else(|| panic!("receiver control {id}"));
    c.module_id = module.into();
    (c.rect.x, c.rect.y, c.rect.width, c.rect.height) =
        ((left + right) / 2.0, y, right - left, height);
    refit(c);
}
fn visible(s: &mut Snapshot, id: &str, on: bool) {
    s.state
        .controls
        .get_mut(id)
        .unwrap_or_else(|| panic!("receiver state {id}"))
        .visible = on;
}
fn show_at(s: &mut Snapshot, id: &str, module: &str, span: Span, y: f64, height: f64) {
    place(s, id, module, span.left, span.right, y, height);
    visible(s, id, true);
}
fn labelled(s: &mut Snapshot, id: &str, module: &str, span: Span, label_y: f64, value_y: f64) {
    show_at(s, &format!("label.{id}"), module, span, label_y, ROW);
    show_at(s, id, module, span, value_y, ROW);
}
fn choice(s: &mut Snapshot, id: &str, module: &str, span: Span, y: f64) {
    show_at(
        s,
        &format!("{id}.prev"),
        module,
        span.first(SIDE_KEY),
        y,
        ROW,
    );
    show_at(s, id, module, span.inset(SIDE_KEY + INNER), y, ROW);
    show_at(
        s,
        &format!("{id}.next"),
        module,
        span.last(SIDE_KEY),
        y,
        ROW,
    );
}
fn range(s: &mut Snapshot, id: &str, module: &str, span: Span, label_y: f64, value_y: f64) {
    show_at(s, &format!("label.{id}"), module, span, label_y, ROW);
    let display = span.last(7.6);
    show_at(
        s,
        &format!("{id}.slider"),
        module,
        Span {
            right: display.left - GAP,
            ..span
        },
        value_y,
        ROW,
    );
    show_at(s, id, module, display, value_y, ROW);
}
fn shortcut(s: &mut Snapshot, id: &str, span: Span, label_y: f64, value_y: f64) {
    show_at(
        s,
        &format!("label.shortcut.{id}"),
        "ears.capture",
        span,
        label_y,
        ROW,
    );
    show_at(
        s,
        &format!("shortcut.{id}"),
        "ears.capture",
        Span {
            right: span.right - SIDE_KEY - INNER,
            ..span
        },
        value_y,
        ROW,
    );
    show_at(
        s,
        &format!("shortcut.{id}.clear"),
        "ears.capture",
        span.last(SIDE_KEY),
        value_y,
        ROW,
    );
}
/// Legend above a latching key, left-aligned in its field.
fn switch(s: &mut Snapshot, id: &str, module: &str, span: Span, field: (f64, f64)) {
    show_at(s, &format!("label.{id}"), module, span, field.0, ROW);
    show_at(s, id, module, span.first(SWITCH_KEY), field.1, ROW);
}
/// Legend above a choice with arrows.
fn chosen(s: &mut Snapshot, id: &str, legend: &str, module: &str, span: Span, field: (f64, f64)) {
    show_at(s, legend, module, span, field.0, ROW);
    choice(s, id, module, span, field.1);
}

pub(in crate::settings) fn update(s: &mut Snapshot, view: View) {
    for c in &mut s.scene.devices[0].controls {
        if c.page == PAGE {
            s.state.controls.get_mut(&c.id).unwrap().visible = false;
            // Hidden legacy/secondary parts still need a valid parent in the
            // scene schema. Park them on the full face until they are placed.
            c.module_id = "ears.front".into();
            c.rect.x = 0.0;
            c.rect.y = 0.0;
        }
    }
    let left = Span {
        left: -29.2,
        right: -1.6,
    };
    let right = Span {
        left: 1.6,
        right: 29.2,
    };
    let band = Span {
        left: left.left,
        right: right.right,
    };
    for p in &mut s.scene.devices[0].panels {
        let (bottom, top) = match p.id.as_str() {
            // Tabs keep a full margin above the plate edge.
            "ears.top" => (16.0, 20.0),
            // Overlay keeps the incumbent two-column plates; Dictionaries
            // and Profiles have their own plates.
            "ears.left" | "ears.right" => {
                p.page = "overlay".into();
                (LOWER.0, RECOGNITION.1)
            }
            _ => continue,
        };
        p.rect.y = (bottom + top) / 2.0;
        p.rect.height = top - bottom;
    }
    show_at(s, "display", "ears.footer", band, FOOTER_Y, FOOTER_DISPLAY);

    // Recognition: header (title left; Connect/Retry right, only when it can
    // act), then one row of fields: Server | Status | Engine | Model/Language.
    // Endpoint and model-management details are the Status field's help text.
    let rec = "ears.recognition";
    show_at(
        s,
        "head.recognition",
        rec,
        band.first(20.0),
        REC[0],
        HEADING,
    );
    if view.connect {
        show_at(s, "server.use", rec, band.last(DETAILS_KEY), REC[0], ROW);
    }
    let [server, status, engine, model] = [
        Span {
            left: -29.2,
            right: -12.8,
        },
        Span {
            left: -12.0,
            right: -0.8,
        },
        Span {
            left: 0.0,
            right: 13.6,
        },
        Span {
            left: 14.4,
            right: 29.2,
        },
    ];
    chosen(s, "server", "label.server", rec, server, (REC[1], REC[2]));
    labelled(s, "connection", rec, status, REC[1], REC[2]);
    if view.engines {
        chosen(
            s,
            "recognizer.engine",
            "label.recognizer.engine",
            rec,
            engine,
            (REC[1], REC[2]),
        );
    } else {
        labelled(s, "recognizer.engine", rec, engine, REC[1], REC[2]);
    }
    if view.language {
        chosen(
            s,
            "language",
            "label.language",
            rec,
            model,
            (REC[1], REC[2]),
        );
    } else if view.model {
        labelled(s, "recognizer.model", rec, model, REC[1], REC[2]);
    } else {
        // An unknown model is printed quietly, never shown as a lit display.
        show_at(s, "label.recognizer.model", rec, model, REC[1], ROW);
        show_at(s, "recognizer.note", rec, model, REC[2], HEADING);
    }

    // Capture. The header carries its detail key, like Recognition; details
    // swap this plate's fields in place while Delivery stays visible.
    let cap = "ears.capture";
    let del = "ears.delivery";
    let halves = left.tracks(2, GAP);
    show_at(s, "details.speech", cap, left.last(DETAILS_KEY), HEAD, ROW);
    show_at(
        s,
        "details.speaker",
        del,
        right.last(DETAILS_KEY),
        HEAD,
        ROW,
    );
    if view.details == Details::Speaker {
        speaker_layout(s, left, right, view.speaker_new);
        return reading_order(s);
    }
    show_at(s, "head.capture", cap, left.first(12.0), HEAD, HEADING);
    if view.details == Details::Speech {
        range(s, "threshold", cap, left, FIELDS[0].0, FIELDS[0].1);
        chosen(s, "keymode", "label.keymode", cap, halves[0], FIELDS[1]);
        switch(s, "escape", cap, halves[1], FIELDS[1]);
        shortcut(s, "profile_cycle", left, FIELDS[2].0, FIELDS[2].1);
        show_at(s, "shortcut.defaults", cap, halves[0], FIELDS[3].1, ROW);
    } else {
        chosen(s, "mic", "label.mic", cap, left, FIELDS[0]);
        shortcut(s, "toggle", halves[0], FIELDS[1].0, FIELDS[1].1);
        shortcut(s, "push_to_talk", halves[1], FIELDS[1].0, FIELDS[1].1);
        range(s, "pause", cap, left, FIELDS[2].0, FIELDS[2].1);
    }

    // Delivery: where text goes, then how listening starts.
    let halves = right.tracks(2, GAP);
    show_at(s, "head.delivery", del, right.first(12.0), HEAD, HEADING);
    chosen(s, "insert", "label.insert", del, right, FIELDS[0]);
    switch(s, "profiles", del, halves[0], FIELDS[1]);
    switch(s, "wake.enabled", del, halves[1], FIELDS[1]);
    if view.wake {
        labelled(s, "wake.phrases", del, right, FIELDS[2].0, FIELDS[2].1);
        range(s, "wake", del, right, FIELDS[3].0, FIELDS[3].1);
    } else {
        // Explains the switch directly above it; tuning stays hidden while off.
        show_at(s, "wake.hint", del, right, FIELDS[2].0, HEADING);
    }
    reading_order(s);
}

/// Speaker setup on the Capture plate, its live test on the Delivery plate. Same field
/// grammar as the Dictation face: a legend directly above each value, four aligned rows.
fn speaker_layout(s: &mut Snapshot, left: Span, right: Span, new: bool) {
    let (cap, del) = ("ears.capture", "ears.delivery");
    show_at(s, "head.speaker", cap, left.first(12.0), HEAD, HEADING);
    show_at(s, "head.test", del, right.first(12.0), HEAD, HEADING);
    // Row 1: speaker choice and its Use key.
    let use_key = left.last(6.4);
    let voice = Span {
        right: use_key.left - GAP,
        ..left
    };
    chosen(s, "spk.voice", "label.spk.voice", cap, voice, FIELDS[0]);
    show_at(s, "spk.use", cap, use_key, FIELDS[0].1, ROW);
    // Row 2: profile state, annotation switch.
    let halves = left.tracks(2, GAP);
    labelled(s, "spk.profile", cap, halves[0], FIELDS[1].0, FIELDS[1].1);
    switch(s, "spk.annotate", cap, halves[1], FIELDS[1]);
    // Row 3: the reference and its four keys.
    show_at(s, "label.spk.reference", cap, left, FIELDS[2].0, ROW);
    for (id, span) in ["spk.reference", "spk.play", "spk.import", "spk.discard"]
        .into_iter()
        .zip(left.tracks(4, GAP))
    {
        show_at(s, id, cap, span, FIELDS[2].1, ROW);
    }
    // Row 4: name (new speaker) or what changes (existing), then Enroll.
    let enroll = left.last(8.0);
    let field = Span {
        right: enroll.left - GAP,
        ..left
    };
    let target = if new { "spk.name" } else { "spk.target" };
    labelled(s, target, cap, field, FIELDS[3].0, FIELDS[3].1);
    show_at(s, "spk.enroll", cap, enroll, FIELDS[3].1, ROW);

    // Test plate: ground truth, switch and miss key, last try, tally.
    chosen(
        s,
        "spk.expected",
        "label.spk.expected",
        del,
        right,
        FIELDS[0],
    );
    let halves = right.tracks(2, GAP);
    switch(s, "spk.test", del, halves[0], FIELDS[1]);
    show_at(s, "label.spk.miss", del, halves[1], FIELDS[1].0, ROW);
    show_at(s, "spk.miss", del, halves[1].first(8.0), FIELDS[1].1, ROW);
    labelled(s, "spk.last", del, right, FIELDS[2].0, FIELDS[2].1);
    let reset = right.last(6.4);
    labelled(
        s,
        "spk.tally",
        del,
        Span {
            right: reset.left - GAP,
            ..right
        },
        FIELDS[3].0,
        FIELDS[3].1,
    );
    show_at(s, "spk.reset", del, reset, FIELDS[3].1, ROW);
}

fn reading_order(s: &mut Snapshot) {
    // Keyboard order follows reading order: rows top to bottom, then left to right.
    let mut order: Vec<(i64, i64, String)> = s.scene.devices[0]
        .controls
        .iter()
        .filter(|c| c.page == PAGE && c.tab_index >= 0)
        .map(|c| {
            (
                -(c.rect.y * 10.0).round() as i64,
                (c.rect.x * 10.0).round() as i64,
                c.id.clone(),
            )
        })
        .collect();
    let mut slots: Vec<i32> = s.scene.devices[0]
        .controls
        .iter()
        .filter(|c| c.page == PAGE && c.tab_index >= 0)
        .map(|c| c.tab_index)
        .collect();
    order.sort();
    slots.sort_unstable();
    for ((_, _, id), slot) in order.into_iter().zip(slots) {
        if let Some(c) = s.scene.devices[0].controls.iter_mut().find(|c| c.id == id) {
            c.tab_index = slot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use device_scene::Presentation;
    fn displayed(s: &Snapshot, id: &str) -> bool {
        let (d, c, _) = s.control(id).unwrap();
        s.control_visible(d, c)
    }
    fn views() -> Vec<View> {
        let mut all = Vec::new();
        for details in [Details::Closed, Details::Speech, Details::Speaker] {
            for wake in [false, true] {
                for connect in [false, true] {
                    for (language, model) in [(false, false), (false, true), (true, false)] {
                        for engines in [false, true] {
                            for speaker_new in [false, true] {
                                all.push(View {
                                    details,
                                    wake,
                                    language,
                                    engines,
                                    model,
                                    connect,
                                    speaker_new,
                                });
                            }
                        }
                    }
                }
            }
        }
        all
    }
    #[test]
    fn primary_recognition_capture_delivery_and_conditional_details() {
        let mut s = initial(generated());
        for id in [
            "server",
            "connection",
            "recognizer.engine",
            "recognizer.note",
            "mic",
            "shortcut.toggle",
            "shortcut.push_to_talk",
            "pause.slider",
            "details.speech",
            "insert",
            "profiles",
            "wake.enabled",
            "wake.hint",
            "display",
        ] {
            assert!(displayed(&s, id), "{id}");
        }
        for id in [
            // An unreported model is printed, never shown as a lit display.
            "recognizer.model",
            "language",
            "server.use",
            "threshold.slider",
            "wake.slider",
            "keymode",
            "escape",
        ] {
            assert!(!displayed(&s, id), "{id}");
        }
        update(
            &mut s,
            View {
                wake: true,
                connect: true,
                ..Default::default()
            },
        );
        for id in ["wake.phrases", "wake.slider", "server.use"] {
            assert!(displayed(&s, id), "{id}");
        }
        assert!(!displayed(&s, "wake.hint"));
        // Speech details swap the capture plate only: delivery and recognition stay.
        update(
            &mut s,
            View {
                details: Details::Speech,
                wake: true,
                ..Default::default()
            },
        );
        for id in [
            "threshold.slider",
            "keymode",
            "escape",
            "shortcut.profile_cycle",
            "shortcut.defaults",
            "details.speech",
            "insert",
            "wake.slider",
            "server",
        ] {
            assert!(displayed(&s, id), "{id}");
        }
        assert!(!displayed(&s, "mic") && !displayed(&s, "pause.slider"));
        update(
            &mut s,
            View {
                model: true,
                ..Default::default()
            },
        );
        assert!(displayed(&s, "recognizer.model") && !displayed(&s, "recognizer.note"));
    }
    fn edges(r: &device_scene::Rect) -> (f64, f64) {
        (r.x - r.width / 2.0, r.y)
    }
    /// An offered engine becomes a choice inside its own field: two keys on the
    /// field's edges, the readout between them, on the recognition row. Nothing
    /// moves when the server lists a single engine.
    #[test]
    fn engine_choice_keys_sit_inside_the_engine_field_only_when_offered() {
        let mut s = initial(generated());
        update(
            &mut s,
            View {
                engines: true,
                ..Default::default()
            },
        );
        let field = s.control("recognizer.engine").unwrap().1.rect.clone();
        let prev = s.control("recognizer.engine.prev").unwrap().1.rect.clone();
        let next = s.control("recognizer.engine.next").unwrap().1.rect.clone();
        let row = s.control("server").unwrap().1.rect.y;
        for (id, rect) in [
            ("recognizer.engine", &field),
            ("recognizer.engine.prev", &prev),
            ("recognizer.engine.next", &next),
        ] {
            assert_eq!(rect.y, row, "{id} shares the recognition row");
        }
        let (prev_left, next_right) = (edges(&prev).0, next.x + next.width / 2.0);
        // The readout keeps the inner value column; the keys flank it without
        // overlapping, each one key wide, inside the Recognition plate.
        assert!(prev_left + SIDE_KEY <= edges(&field).0, "prev key overlaps");
        assert!(
            next.x - next.width / 2.0 >= field.x + field.width / 2.0,
            "next key overlaps"
        );
        assert!((prev.width - SIDE_KEY).abs() < 1e-6);
        assert!((next.width - SIDE_KEY).abs() < 1e-6);
        assert!(prev_left >= -29.2 && next_right <= 29.2, "inside the plate");

        update(&mut s, View::default());
        assert!(!displayed(&s, "recognizer.engine.prev"));
        assert!(!displayed(&s, "recognizer.engine.next"));
        assert!(displayed(&s, "recognizer.engine"));
    }

    /// Owner feedback on the second port: the status sat in the header instead
    /// of beside the server it describes, and labels mixed left/above/right.
    #[test]
    fn status_shares_the_recognition_row_and_every_legend_sits_above_its_value() {
        let mut s = initial(generated());
        for view in views() {
            update(&mut s, view);
            {
                let row = s.control("server").unwrap().1.rect.y;
                for id in ["connection", "recognizer.engine"] {
                    assert_eq!(s.control(id).unwrap().1.rect.y, row, "{view:?} {id}");
                }
            }
            let d = &s.scene.devices[0];
            for legend in d
                .controls
                .iter()
                .filter(|c| c.page == PAGE && c.id.starts_with("label.") && s.control_visible(d, c))
            {
                let target = &legend.id["label.".len()..];
                let (left, y) = edges(&legend.rect);
                let below = [
                    target.to_string(),
                    format!("{target}.prev"),
                    format!("{target}.slider"),
                    // An unreported model prints a note in the value position.
                    if target == "recognizer.model" {
                        "recognizer.note".into()
                    } else {
                        String::new()
                    },
                ]
                .into_iter()
                .filter_map(|id| s.control(&id))
                .filter(|(d, c, _)| s.control_visible(d, c))
                .any(|(_, c, _)| {
                    let (l, cy) = edges(&c.rect);
                    (l - left).abs() < 1e-6 && cy < y && y - cy <= 2.4 + 1e-6
                });
                assert!(
                    below,
                    "{view:?}: {} is not directly above its value",
                    legend.id
                );
            }
        }
    }
    #[test]
    fn disclosure_keys_never_move_when_their_details_open() {
        let mut s = initial(generated());
        update(&mut s, View::default());
        let speech = s.control("details.speech").unwrap().1.rect.clone();
        let speaker = s.control("details.speaker").unwrap().1.rect.clone();
        for details in [Details::Speech, Details::Speaker] {
            update(
                &mut s,
                View {
                    details,
                    ..Default::default()
                },
            );
            assert_eq!(s.control("details.speech").unwrap().1.rect, speech);
            assert_eq!(s.control("details.speaker").unwrap().1.rect, speaker);
            assert!(displayed(&s, "details.speech") && displayed(&s, "details.speaker"));
        }
    }

    /// Speaker setup swaps both lower plates in place: recognition and the four panes stay.
    #[test]
    fn speaker_details_swap_the_lower_plates_and_keep_recognition() {
        let mut s = initial(generated());
        update(
            &mut s,
            View {
                details: Details::Speaker,
                wake: true,
                ..Default::default()
            },
        );
        for id in [
            "server",
            "connection",
            "head.speaker",
            "spk.voice",
            "spk.voice.prev",
            "spk.use",
            "spk.profile",
            "spk.annotate",
            "spk.reference",
            "spk.play",
            "spk.import",
            "spk.discard",
            "spk.target",
            "spk.enroll",
            "head.test",
            "spk.expected",
            "spk.test",
            "spk.miss",
            "spk.last",
            "spk.tally",
            "spk.reset",
            "display",
        ] {
            assert!(displayed(&s, id), "{id}");
        }
        for id in [
            "mic",
            "insert",
            "wake.enabled",
            "wake.slider",
            "head.capture",
            "spk.name",
        ] {
            assert!(!displayed(&s, id), "{id}");
        }
        assert_eq!(s.control("spk.voice").unwrap().1.module_id, "ears.capture");
        assert_eq!(s.control("spk.test").unwrap().1.module_id, "ears.delivery");
        update(
            &mut s,
            View {
                details: Details::Speaker,
                speaker_new: true,
                ..Default::default()
            },
        );
        assert!(displayed(&s, "spk.name") && !displayed(&s, "spk.target"));
        update(&mut s, View::default());
        for id in ["spk.voice", "spk.test", "head.speaker"] {
            assert!(!displayed(&s, id), "{id} only in the speaker view");
        }
    }
    /// Regression for the rejected port: a readout sat flush with its plate
    /// edge and visibly overhung it in perspective. Every visible control must
    /// sit inside its own plate with a clear margin, and never overlap another.
    #[test]
    fn every_pane_and_view_keeps_controls_inside_their_plates() {
        let mut s = initial(generated());
        for page in [PAGE, "overlay", "dictionaries", "profiles"] {
            s.state.active_page = page.into();
            for view in views() {
                update(&mut s, view);
                assert_fits(&s, &format!("{page} {view:?}"));
            }
        }
        // Every Profiles state: first run, list with nothing open, editing.
        s.state.active_page = "profiles".into();
        for (empty, open) in [(true, false), (false, false), (false, true), (true, true)] {
            for c in s.scene.devices[0]
                .controls
                .iter()
                .filter(|c| c.page == "profiles")
            {
                let state = s.state.controls.get_mut(&c.id).unwrap();
                state.visible = true;
                state.enabled = true;
            }
            profiles_state(&mut s, empty, open);
            assert_fits(&s, &format!("profiles empty={empty} open={open}"));
        }
    }

    /// Every visible control sits inside its own plate with a clear margin,
    /// nothing overlaps, and the active page's plates keep their gap.
    fn assert_fits(s: &Snapshot, case: &str) {
        const MARGIN: f64 = 0.8;
        s.validate().unwrap();
        let page = s.state.active_page.as_str();
        let d = &s.scene.devices[0];
        let controls: Vec<_> = d
            .controls
            .iter()
            .filter(|c| s.control_visible(d, c))
            .collect();
        for (i, a) in controls.iter().enumerate() {
            // The printed brand mark sits in the frame strip by design.
            if a.module_id != "ears.front" && a.id != "brand" {
                let p = &d.panels.iter().find(|p| p.id == a.module_id).unwrap().rect;
                let r = &a.rect;
                assert!(
                    r.x - r.width / 2.0 >= p.x - p.width / 2.0 + MARGIN - 1e-6
                        && r.x + r.width / 2.0 <= p.x + p.width / 2.0 - MARGIN + 1e-6
                        && r.y - r.height / 2.0 >= p.y - p.height / 2.0 + MARGIN - 1e-6
                        && r.y + r.height / 2.0 <= p.y + p.height / 2.0 - MARGIN + 1e-6,
                    "{case}: {} is not inside {} with a {MARGIN} margin",
                    a.id,
                    a.module_id
                );
            }
            for b in &controls[i + 1..] {
                let x = (a.rect.x - b.rect.x).abs() - (a.rect.width + b.rect.width) / 2.0;
                let y = (a.rect.y - b.rect.y).abs() - (a.rect.height + b.rect.height) / 2.0;
                assert!(
                    x >= INNER - 1e-8 || y >= INNER - 1e-8,
                    "{case}: {} overlaps {}",
                    a.id,
                    b.id
                );
            }
        }
        let plates: Vec<_> = d
            .panels
            .iter()
            .filter(|p| p.id != "ears.front" && device_scene::page_matches(&p.page, page))
            .collect();
        for (i, a) in plates.iter().enumerate() {
            for b in &plates[i + 1..] {
                let x = (a.rect.x - b.rect.x).abs() - (a.rect.width + b.rect.width) / 2.0;
                let y = (a.rect.y - b.rect.y).abs() - (a.rect.height + b.rect.height) / 2.0;
                assert!(
                    x >= GAP - 1e-6 || y >= GAP - 1e-6,
                    "{case}: {} meets {}",
                    a.id,
                    b.id
                );
            }
        }
    }

    /// Owner feedback (2026-11-16): Motion keys must match the island keys'
    /// width, and Overlay controls should use the space left of them.
    #[test]
    fn overlay_controls_share_the_three_column_key_grid() {
        let s = initial(generated());
        let r = |id: &str| s.control(id).unwrap().1.rect.clone();
        let left = |id: &str| r(id).x - r(id).width / 2.0;
        let right = |id: &str| r(id).x + r(id).width / 2.0;
        let near = |a: f64, b: f64| (a - b).abs() < 1e-6;
        // Animate/Always sit exactly under Dormant dot/Hug notch.
        assert!(near(r("ov.animate").width, r("ov.dot").width));
        assert!(near(left("ov.animate"), left("ov.dot")));
        assert!(near(right("ov.always"), right("ov.hug")));
        // Every control row starts at the second grid column, on both plates.
        assert!(near(left("ov.anchor.prev"), left("ov.dot")));
        assert!(near(left("ov.wordwidth.slider"), left("ov.dot")));
        let right_plate = left("ov.pill.prev");
        assert!(near(left("ov.radius.slider"), right_plate));
        assert!(
            right_plate - left("label.ov.pill") > 8.0,
            "label column keeps room"
        );
    }

    /// Owner feedback: the dictionary was too narrow to read. The list now
    /// spans the face: entries get a third and two thirds of its width.
    #[test]
    fn dictionary_list_spans_the_full_width() {
        let mut s = initial(generated());
        s.state.active_page = "dictionaries".into();
        update(&mut s, View::default());
        let width = |id: &str| s.control(id).unwrap().1.rect.width;
        assert!(width("dict.entry.0.write") >= 17.0);
        assert!(width("dict.entry.0") >= 35.0);
        assert_eq!(DICT_ROWS, 7);
        for i in 0..DICT_ROWS {
            let (d, c, _) = s.control(&format!("dict.entry.{i}")).unwrap();
            assert!(s.control_visible(d, c));
            assert_eq!(c.module_id, "ears.dict.list");
        }
    }

    /// Owner feedback: an empty Profiles page was ugly and unintuitive. With no
    /// profiles it is one plate that explains them and offers the first one;
    /// with profiles but nothing open, a hint replaces a disabled editor.
    #[test]
    fn profiles_page_explains_itself_when_empty_and_hides_an_idle_editor() {
        let mut s = initial(generated());
        s.state.active_page = "profiles".into();
        let shown = |s: &Snapshot, id: &str| {
            let (d, c, st) = s.control(id).unwrap();
            s.control_visible(d, c) && st.visible
        };
        profiles_state(&mut s, true, false);
        for id in [
            "prof.empty.line1",
            "prof.empty.match.text",
            "prof.empty.priority.text",
            "prof.empty.new",
            "prof.empty.prompt",
            "prof.empty.file",
            "label.prof.empty.file",
            "prof.example.0",
            "prof.example.2.text",
        ] {
            assert!(shown(&s, id), "{id}");
        }
        for id in ["prof.new", "prof.item.0", "prof.name", "prof.save"] {
            assert!(!shown(&s, id), "{id}");
        }
        profiles_state(&mut s, false, false);
        assert!(!shown(&s, "prof.empty.new"));
        assert!(shown(&s, "prof.hint") && shown(&s, "prof.new"));
        assert!(!shown(&s, "prof.name") && !shown(&s, "label.prof.name"));
        // Regression: opening the editor after it was hidden brings back every
        // field and display, not just the keys the page writer re-enables.
        profiles_state(&mut s, true, false);
        profiles_state(&mut s, true, true);
        assert!(!shown(&s, "prof.hint"));
        for id in [
            "prof.name",
            "label.prof.name",
            "prof.bundles",
            "prof.priority",
            "prof.lang",
            "prof.insert",
        ] {
            assert!(shown(&s, id), "{id}");
        }
    }
    /// Owner feedback: a one-line message sat on the top row of the
    /// two-row footer. One line now uses one centred row; two lines use both.
    #[test]
    fn footer_text_is_vertically_centred_without_moving_the_display() {
        let mut s = initial(generated());
        let rect = s.control("display").unwrap().1.rect.clone();
        let (cols, rows) = display_capacity(&s);
        assert_eq!(rows, 2);
        assert!(cols >= 40);
        let centre = |s: &Snapshot| {
            let (_, c, _) = s.control("display").unwrap();
            let m = c.matrix.as_ref().unwrap();
            let used = ((m.rows - 1) * 8 + 7) as f64 * PITCH;
            (m.rows, m.padding_y, c.rect.height - m.padding_y - used)
        };
        set_display_lines(&mut s, IDLE);
        let (one, top, bottom) = centre(&s);
        assert_eq!(one, 1);
        assert!((top - bottom).abs() < 1e-9, "one line is centred");
        set_display_lines(&mut s, "first line\nsecond line");
        let (two, top, bottom) = centre(&s);
        assert_eq!(two, 2);
        assert!((top - bottom).abs() < 1e-9, "two lines are centred");
        set_display_lines(&mut s, "a\nb\nc\nd");
        assert_eq!(centre(&s).0, 2, "never more rows than fit");
        assert_eq!(
            s.control("display").unwrap().1.rect,
            rect,
            "geometry unchanged"
        );
        s.validate().unwrap();
    }
    #[test]
    fn footer_display_is_a_slim_always_lit_glass_display_in_every_view() {
        let mut s = initial(generated());
        for view in views() {
            update(&mut s, view);
            let (d, c, _) = s.control("display").unwrap();
            assert!(s.control_visible(d, c));
            assert_eq!(c.material, "glass");
            assert_eq!(c.presentation, Presentation::Matrix);
            assert_eq!(c.rect.height, FOOTER_DISPLAY);
            assert_eq!(rows_for(c.rect.height), 2);
        }
    }
    #[test]
    fn keyboard_order_follows_reading_order() {
        let mut s = initial(generated());
        for view in views() {
            update(&mut s, view);
            let order: Vec<_> = s
                .focus_order()
                .into_iter()
                .filter(|c| c.page == PAGE)
                .map(|c| (c.rect.y, c.rect.x, c.id.clone()))
                .collect();
            for pair in order.windows(2) {
                let ((ay, ax, a), (by, bx, b)) = (&pair[0], &pair[1]);
                assert!(
                    ay > by || (ay == by && ax <= bx),
                    "{view:?}: {a} before {b}"
                );
            }
        }
    }
    #[test]
    fn printed_headings_have_rendered_text_not_only_accessible_labels() {
        let s = initial(generated());
        for id in [
            "head.recognition",
            "head.capture",
            "head.delivery",
            "label.mic",
            "label.recognizer.engine",
            "label.recognizer.model",
            "label.wake.enabled",
            "recognizer.note",
        ] {
            let (_, c, state) = s.control(id).unwrap();
            assert_eq!(state.value.string(), Some(c.label.as_str()), "{id}");
        }
    }
    #[test]
    fn incumbent_materials_faders_matrix_and_all_controls_are_retained() {
        let old = generated();
        let s = initial(old.clone());
        assert_eq!(s.scene.materials, old.scene.materials);
        for c in &old.scene.devices[0].controls {
            let actual = s.control(&c.id).unwrap().1;
            assert_eq!(actual.kind, c.kind, "{}", c.id);
            assert_eq!(actual.material, c.material, "{}", c.id);
            assert_eq!(actual.action, c.action, "{}", c.id);
            if actual.presentation == Presentation::Matrix {
                assert_eq!(actual.matrix.as_ref().unwrap().pitch, PITCH);
            }
            if c.kind == device_scene::Kind::Fader {
                assert_eq!(actual.rect.z, c.rect.z);
                assert_eq!(actual.rect.depth, c.rect.depth);
            }
        }
    }
}
