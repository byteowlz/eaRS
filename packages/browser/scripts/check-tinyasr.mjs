// Offline ABI smoke test. Use --assets and optionally --packs to exercise real files.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { verifyAsset } from "./stage-tinyasr.mjs";
import { ASSETS, LANGUAGES, PACKS, SLOTS } from "./tinyasr-assets.js";

const { values: { wasm, assets, packs } } = parseArgs({
  options: { wasm: { type: "string" }, assets: { type: "string" }, packs: { type: "string" } },
});
if (!wasm || (packs && !assets)) throw new Error("Usage: node check-tinyasr.mjs --wasm FILE [--assets DIR [--packs PACK,...]]");
const module = await WebAssembly.compile(readFileSync(wasm));
const instantiate = () => new WebAssembly.Instance(module, { env: { seconds: () => performance.now() / 1000 } }).exports;
const api = instantiate();
assert.deepEqual(WebAssembly.Module.imports(module), [{ module: "env", name: "seconds", kind: "function" }]);
assert.deepEqual(Object.keys(api).sort(), [
  "detect", "detect_wide", "feed", "file_buf", "load", "memory", "output", "pcm", "reset_vad", "start", "vad",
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
  function load(target, index, bytes) {
    const ptr = target.file_buf(bytes.length);
    assert.ok(ptr);
    new Uint8Array(target.memory.buffer, ptr, bytes.length).set(bytes);
    return target.load(index);
  }
  const read = name => verifyAsset(name, readFileSync(join(assets, name)), ASSETS[name]);
  const vad = read("silero_vad.onnx");
  assert.equal(load(api, 0, vad), 1);
  assert.equal(load(api, 1, read("tinylid.bin")), 1);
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
  assert.equal(api.detect_wide(512, -1, -1, 0x3fffffff), -1);

  const decoder = new TextDecoder("utf-8", { fatal: true });
  const selected = packs?.split(",") ?? PACKS.slice(0, 3);
  for (const pack of selected) {
    const slot = PACKS.indexOf(pack);
    assert.ok(slot >= 0, pack);
    const target = instantiate();
    const bytes = read(pack + ".tzf.gz");
    assert.equal(load(target, 0, vad), 1);
    assert.equal(load(target, 2 + slot, bytes), 1, pack);
    assert.equal(load(target, 2 + slot, bytes), 0, "duplicate load");
    assert.ok(target.pcm(512));
    for (const [i, code] of LANGUAGES.entries()) {
      // Only the canonical pack is eligible, even if another contains this code.
      if (SLOTS[i] !== slot) {
        assert.equal(target.start(i), 0, code);
        continue;
      }
      assert.equal(target.start(i), 1, code);
      assert.equal(target.feed(513), 0);
      for (const n of [512, 0]) {
        const size = target.feed(n);
        const output = new Uint8Array(target.memory.buffer, target.output(), size);
        const events = JSON.parse(decoder.decode(output));
        assert.ok(Array.isArray(events));
        for (const event of events) assert.deepEqual(event, { type: "preview", words: [] });
      }
      assert.equal(target.feed(0), 0, "finish consumes the session");
    }
    assert.equal(target.start(LANGUAGES.length), 0);
  }
  console.log("TinyASR ABI passed for", selected.join(", "));
} else console.log("TinyASR ABI passed without models");
