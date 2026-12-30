# Native receiver Settings

Settings has **one navigation level**: Dictation, Overlay, Dictionaries, Profiles.
Each tab is a single receiver page; there are no sub-pages. All four tabs share
the same physical controls and dot-matrix readouts.

## Layout

The r3 hierarchy uses the incumbent native materials, fonts, matrix pitch,
3D faders and etched window controls; the browser mock is not a replacement skin.

- **One grammar**: on the Dictation face every field is a legend with its value
  directly below; each plate's header carries its title and its detail key.
- **Recognition** is one row of fields: Server, Status, the acknowledged Engine
  and Model. Connect/Retry appears in the header when needed. When the
  connected engine advertises live languages (multilingual Nemotron), the last
  field is **Language** instead: Auto plus the short list, limited to codes the
  engine offered. A change applies from the next phrase and is saved to
  `ui.toml` (`[dictation] language`); `…` marks a request the server has not
  yet confirmed. Fixed-language engines show no selector. A legacy server's unreported model is a quiet printed note,
  not a lit display; no ineffective language selector or invented model catalog
  is offered. Engine/model are read-only until safe selection contracts exist.
- **Footer display**: one slim, always-lit two-row matrix for hover help,
  confirmations/errors, recording prompts and Test transcripts; idle it reads
  "Changes apply immediately". Help appears only after the pointer rests on a
  control for 0.4 s, so sweeping across controls does not flicker it. Text is
  vertically centred: one line uses one centred matrix row, two lines both.
  Hover feedback never changes input geometry.
- **Test** streams your words into the footer display. Nothing is typed, copied,
  kept in audio history or written to transcript logs; Test again or Esc stops it.
  Auto-pause ends a test like a dictation. Refused while dictation is running.
  The engine command is `SetTestCapture`; output targets stay a sink until the
  capture ends, even if a context profile changes the insertion mode meanwhile.
- **Tabs** line up with the two columns; the selected tab's lamp is lit.
- **Microphone**: click the display or use its arrows to choose an input. Switching
  settles after stepping, opens muted, swaps on success and saves after the engine
  confirms. Listing inputs on open is metadata only.
- **Capture** shows the microphone, Start / stop, Hold to talk and Auto-pause.
  **More options** (Capture header; Fewer options closes it) swaps the plate's contents in place
  for Speech threshold, Key mode, Esc cancels, Next profile and Restore
  defaults; Delivery and Recognition stay visible. Click a shortcut display, press keys; it saves
  and applies at once. Esc cancels recording; × removes an optional binding.
- **Delivery** keeps Insert as, Context profiles and Wake listening visible.
  Enabled/configured wake shows bound phrases and Sensitivity. Turning wake
  off preserves commands/bindings; enabling requires a configured detector and
  action. A successful save restarts only this paused dictation client, not ASR.
- **Speaker** (Delivery header; Done closes it) swaps both lower plates in place:
  Speaker (choose an identity from the voice registry and Use it, its voice
  profile state, the Annotate wakes switch, one Reference with Record / Play /
  Import / Discard, and Enroll with a second Confirm press) and Speaker test (Who is
  speaking, Test on/off, Missed, Last try and Tally). Selection never turns
  annotation on; annotation never filters. See `wake-speaker.md`.
- **Status** shows the connection state; resting the pointer on it shows the
  actual inference endpoint (URL credentials/query are omitted) and the model
  management limits in the footer. There is no separate Connection key. Server
  arrows retain an explicit Connect/Retry boundary (shown in the Recognition
  header only when it can act); active capture and outstanding finalization
  block reconfiguration. An inference connection never implies management
  authority.
- **Overlay**: both plates use one three-column grid: labels take the first
  column and every control spans the other two, so the Motion row's Animate
  and Always keys line up with, and match the width of, the Island keys.
- **Dictionaries**: a tools plate (Add entry: Write / Heard as / Add; Try it:
  Phrase / Result) above a full-width entry list (Write one third, Heard as two
  thirds), with the pager and dictionary file on the list's bottom row.
- **Profiles**: with no profiles, one plate explains what profiles do (Match /
  Apply / Priority), lists ready-made examples (Use opens one in the editor for
  review; nothing is saved until Save), offers New profile and **Copy agent
  prompt** (same text as `ears profile prompt`: file path, TOML format, CLI
  commands and examples, so a coding agent can create profiles), and shows the
  `profiles.toml` path. The tab re-reads the file whenever it opens, so
  profiles added with `ears profile add` or by an agent appear. Otherwise a narrow list and a wide
  editor; the editor's fields appear only while a profile is open, and a hint
  replaces them when nothing is selected.

The receiver face has a fixed size, so details swap within the plate that owns
them instead of growing and rescaling the receiver. Disclosure keys never move
when they open. This is a bounded native adaptation of the browser's expanding
disclosure, not another tab or sub-page.

Settings apply immediately. Profile drafts retain their existing Save/Delete/
Revert boundary and survive pane switches. Unavailable keys are dimmed.
Custom server URLs, enabling initially-off auto-pause, model lifecycle and native
pairing remain separate; the existing management CLI is not a fake UI success.
No model reload, implicit download or backend deployment is performed here.

## Grid

`settings/device_layout.rs` retains the incumbent parts; its
`device_layout_receiver.rs` adapter defines r3's recognition deck and
capture/delivery geometry. Other panes retain their full control sets. Named
disclosures use predefined positions; strings/values never stretch the layout.
Capture and Delivery share four field rows so they line up across both plates.
A test enforces that every visible legend sits directly above its value and
that Status shares the Recognition row.
Spacing retains 0.4 / 0.8 / 1.2 units and every matrix uses 0.16-unit dot pitch.
Every visible control keeps at least 0.8 units inside its plate (a flush edge
reads as an overhang in perspective) and plates keep a 0.8 gap; a test enforces
both for every pane and disclosure state, along with reading-order Tab focus.
Legend size follows its role, not its length. Numeric rows retain real 3D faders
and typed readouts; enum choices retain arrows. Tests cover all panes/disclosure
states, bounds/overlap, original actions/materials, fixed pitch and cap depth.

## Bounded values

Speech threshold, auto-pause, wake sensitivity, pill width/text size, corner
radius, opacity, screen margin and linger use actual 3D rail/cap geometry from the
shared renderer. Compact caps retain the full control rectangle as the drag area.
Dragging previews the value without saving; release commits once and applies it
through the existing live-setting/UI-config paths. Escape cancels. Arrow/Page
keys step a selected slider, and Home/End reach its bounds. Disabled sliders stay
in place and cannot commit. Existing out-of-range preferences remain unchanged
until an explicit edit; only the thumb position is clamped.

## Window

No visible OS title bar, frame or opaque stage. Drag unused chassis metal to
move it. On macOS, etched close/minimise/zoom icons sit **inside the receiver's
top-left outer frame**, above the inset top plate. They have no coloured circles
or raised button plates. Other platforms keep a
close key at the right of the tab row. The microphone Test key is in that same
row; the service-bay display spans the bottom plate. Command-W closes;
Esc cancels a value/shortcut edit, closes secondary detail, or stops a test.

The etched glyphs are resolution-independent native vector images with a dark
upper lip and faint lower highlight, matching the printed legends. Borderless
AppKit buttons retain normal hit targets, tooltips, accessibility roles and window
actions; their container follows the chassis, not the native titlebar. This is an
etched appearance, not glyph-shaped grooves cut into the chassis mesh. `window.buttons` is a non-interactive scene anchor;
its presented camera projection positions the native container in logical points
on resize, centred between the border edges at their actual depths. Compact etched
drawing keeps a regular 16-point click target. The brand and tab grid stay in the inset plate; only the window controls
occupy the outer frame.
Close uses GPUI's native window teardown; minimise and zoom call AppKit directly.

Regression proof includes numeric layout/range/action tests, projection checks at 640x420, 1240x860
and 1600x1000 at 1x/2x, and native VM checks for AX roles/actions, close,
minimise/restore, zoom/restore, resize and move. The read-only default of
`swift scripts/probe_settings_buttons.swift PID report` reports native window
and button rectangles without text or screenshots. Mutation modes are for an
owned `--preview-settings-device` process only, with existing Accessibility
permission; the probe never requests permission. Physical input acceptance is
separate from these native accessibility-action checks.

## Headless use

```sh
ears-ui --shortcuts
ears-ui --shortcuts-schema
ears wake enable   # configured detector/actions only; next client start
ears wake disable  # preserves detector/actions; next client start
printf '%s\n' '{"expected":{"toggle":"ctrl+shift+v","push_to_talk":null,"profile_cycle":null},"bindings":{"toggle":"ctrl+shift+v","push_to_talk":"right_option","profile_cycle":null}}' | ears-ui --set-shortcuts
```

Use the current saved bindings from `--shortcuts` as `expected`, not the example
blindly. All three keys must be explicit; null disables an optional binding.
The CLI uses the same narrow validation/save path but does **not** control an
already-running process: its receipt explicitly says `live_applied: false` and
`applies: next_engine_start`. None of these commands starts audio or a listener.

## Implementation and evidence

The pinned `vendor/device` dependency contains the shared scene, wgpu renderer
and GPUI adapter, imported unchanged from design-system. App-owned layout/state
and effect dispatch live in `apps/ears-ui/src/settings/device*.rs`. It is neither a
WebView nor an app-local duplicate renderer, and needs no sibling checkout.
Printed legends use bundled Michroma and Geo. Orange displays use the shared
case-preserving 5x7 glyph table, rendered as round phosphors on the actual 3D
surfaces with the same camera and depth buffer. Pitch is fixed at 0.16 device
units for every eaRS display, independent of string length. Long values wrap at
word boundaries and show an ellipsis if still too long; hovering shows the full,
unchanged value. Unsupported Unicode uses a disclosed native-shaped fallback.
Overlay rendering is unchanged.

Synthetic, non-persisting preview (Test streams a labelled synthetic sentence;
no microphone is opened and no config is written):

```sh
just --command cargo run --locked -p ears-ui -- --preview-settings-device
```

Verification includes the engine test-capture regression, core recorder and
generation regressions, layout/grid tests, scene/action-phase validation,
compare-and-save and CLI tests, plus actual native VM rendering and pointer and
keyboard interaction: hover help, Test streaming, F6 recording, microphone
selection, threshold steps, Overlay and back. The shared renderer additionally has
actual Metal readback/hit tests at 1x/2x. This is not physical global-hotkey,
high-refresh, accessibility-tree, Linux/Windows or IME acceptance. Shared material
fidelity and perspective-warped printed labels remain incomplete. Wake phrase controls and the ctx invocation seam remain
separate work; no external action execution was enabled.

The full parallel core harness reproduces two wake subprocess failures on the
unchanged base; serial core tests pass (`trx-4kyy.19.2`). Strict Clippy also fails
on the unchanged base with the current compiler. These limits are recorded, not
represented as a clean full-repository lint/parallel-test gate.
