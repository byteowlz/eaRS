// Offline ABI smoke test. Optionally supply all five model files in their staged form.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { verifyAsset } from "./stage-tinyasr.mjs";
import { ASSETS } from "./tinyasr-assets.js";

const { values: { wasm, assets } } = parseArgs({
  options: { wasm: { type: "string" }, assets: { type: "string" } },
});
if (!wasm) throw new Error("Usage: node check-tinyasr.mjs --wasm FILE [--assets DIR]");
const { module, instance } = await WebAssembly.instantiate(readFileSync(wasm), {
  env: { seconds: () => performance.now() / 1000 },
});
const api = instance.exports;
assert.deepEqual(WebAssembly.Module.imports(module), [{ module: "env", name: "seconds", kind: "function" }]);
assert.deepEqual(Object.keys(api).sort(), [
  "detect", "feed", "file_buf", "load", "memory", "output", "pcm", "reset_vad", "start", "vad",
]);
assert.equal(api.file_buf(-1), 0);
assert.equal(api.pcm(480001), 0);
assert.equal(api.feed(0), 0);
assert.equal(api.vad(), -1);
assert.equal(api.detect(512, 3), -1);
assert.equal(api.start(0), 0);
assert.ok(api.file_buf(8));
assert.equal(api.load(0), 0);

if (assets) {
  function load(index, bytes) {
    const ptr = api.file_buf(bytes.length);
    assert.ok(ptr);
    new Uint8Array(api.memory.buffer, ptr, bytes.length).set(bytes);
    return api.load(index);
  }
  const names = ["silero_vad.onnx", "tinylid.bin", "fr-de.tzf.gz", "en-ru-uk.tzf.gz", "en-es-it-pt.tzf.gz"];
  for (const index of [0, 1, 2, 4, 3]) {
    const name = names[index];
    const bytes = verifyAsset(name, readFileSync(join(assets, name)), ASSETS[name]);
    // English must wait for en-ru-uk even though en-es-it-pt is already present.
    if (index === 3) assert.equal(api.start(1), 0);
    assert.equal(load(index, bytes), 1, name);
    assert.equal(load(index, bytes), 0, "duplicate load");
  }

  const ptr = api.pcm(512);
  assert.ok(ptr);
  new Float32Array(api.memory.buffer, ptr, 512).fill(NaN);
  assert.equal(api.vad(), -1);
  new Float32Array(api.memory.buffer, ptr, 512).fill(0);
  const silence = api.vad();
  assert.ok(silence >= 0 && silence <= 1);
  api.reset_vad();
  assert.equal(api.vad(), silence);
  assert.equal(api.detect(512, 255), -1);
  const decoder = new TextDecoder("utf-8", { fatal: true });
  for (let i = 0; i < 8; i++) {
    assert.equal(api.start(i), 1);
    assert.equal(api.feed(513), 0);
    for (const n of [512, 0]) {
      const size = api.feed(n);
      const output = new Uint8Array(api.memory.buffer, api.output(), size);
      const events = JSON.parse(decoder.decode(output));
      assert.ok(Array.isArray(events));
      for (const event of events) assert.deepEqual(event, { type: "preview", words: [] });
    }
    assert.equal(api.feed(0), 0, "finish consumes the session");
  }
  assert.equal(api.start(8), 0);
}
console.log(assets ? "TinyASR ABI and all three packs passed" : "TinyASR ABI passed without models");
