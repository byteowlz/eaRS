// Canonical order is shared with the WASM bridge. The first eight codes and
// first three packs keep their v1 indices. Each pack gets its own stable slot.
import catalog from "./tinyasr-catalog.json" with { type: "json" };

export const PACKS = catalog.packs.map(pack => pack.name);
export const LANGUAGES = catalog.languages.map(lang => lang.code);
export const DETECTORS = catalog.languages.map(lang => lang.detector);
export const SLOTS = catalog.languages.map(lang => PACKS.indexOf(lang.pack));

// Silero comes from silero-vad 6.2.0 (silero_vad/data/silero_vad.onnx).
// TinyLID comes from the same model revision as the packs, served unpacked.
function plain(bytes, sha256) {
  return Object.freeze({ bytes, sha256, rawBytes: bytes, rawSha256: sha256 });
}

export const ASSETS = Object.freeze({
  "silero_vad.onnx": plain(2327524, "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"),
  "tinylid.bin": plain(4443098, "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc"),
  ...Object.fromEntries(catalog.packs.map(({ name, outputs, ...pin }) => [name + ".tzf.gz", Object.freeze(pin)])),
});

// Keep the deployed worker self-contained. No JSON import or unselected model
// pins are needed at run time. Staging fills in every verified raw digest.
export function workerManifest(assets) {
  return Object.entries({ PACKS, LANGUAGES, DETECTORS, SLOTS, ASSETS: assets })
    .map(([name, value]) => `export const ${name} = ${JSON.stringify(value)};\n`).join("");
}
