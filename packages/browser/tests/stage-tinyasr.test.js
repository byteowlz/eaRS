import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import catalog from "../scripts/tinyasr-catalog.json" with { type: "json" };
import { ASSETS, DETECTORS, LANGUAGES, PACKS, SLOTS, workerManifest } from "../scripts/tinyasr-assets.js";
import { TINYASR_LANGUAGES, TINYASR_AUTO_LANGUAGES, TINYASR_PACKS } from "../src/index";
import { TINYASR_DETECTORS } from "../src/tinyasr-catalog";
import { stageTinyASR, verifyAsset } from "../scripts/stage-tinyasr.mjs";

test("every pinned archive is bounded and every code has a single canonical pack", () => {
  expect(Object.keys(ASSETS)).toHaveLength(40);
  expect(PACKS.slice(0, 3)).toEqual(["fr-de", "en-ru-uk", "en-es-it-pt"]);
  expect(LANGUAGES.slice(0, 8)).toEqual(["de", "en", "fr", "es", "it", "pt", "ru", "uk"]);
  expect(SLOTS.slice(0, 8)).toEqual([0, 1, 0, 2, 2, 2, 1, 1]);
  expect(TINYASR_LANGUAGES).toEqual(LANGUAGES);
  expect(TINYASR_AUTO_LANGUAGES).toEqual(catalog.auto);
  expect(TINYASR_DETECTORS).toEqual(DETECTORS);
  expect(LANGUAGES).toHaveLength(94);
  expect(new Set(LANGUAGES)).toEqual(new Set(catalog.packs.flatMap(pack => pack.outputs)));
  expect(catalog.auto).toHaveLength(74);
  expect(new Set(catalog.auto.map(code => DETECTORS[LANGUAGES.indexOf(code)]))).toEqual(new Set(DETECTORS));
  expect(new Set(DETECTORS).size).toBe(74);
  for (const [i, code] of LANGUAGES.entries()) {
    expect(catalog.packs[SLOTS[i]].outputs).toContain(code);
    expect(TINYASR_PACKS[code]).toBe(PACKS[SLOTS[i]]);
  }
  expect(new Set(Object.values(ASSETS).map(pin => pin.sha256)).size).toBe(40);
  for (const [name, pin] of Object.entries(ASSETS)) {
    expect(pin.sha256).toMatch(/^[a-f0-9]{64}$/);
    if (pin.rawSha256) expect(pin.rawSha256).toMatch(/^[a-f0-9]{64}$/);
    expect(pin.bytes).toBeGreaterThan(0);
    expect(pin.rawBytes).toBeLessThanOrEqual(64 * 1024 * 1024);
    expect(pin.bytes < pin.rawBytes).toBe(name.endsWith(".gz"));
    expect(pin.sha256 !== pin.rawSha256).toBe(name.endsWith(".gz"));
  }
});

test("a worker deployment needs no catalog fetch and exposes only selected pins", async () => {
  const pins = { "fr-de.tzf.gz": ASSETS["fr-de.tzf.gz"] };
  const dir = mkdtempSync(join(tmpdir(), "ears-tinyasr-js-"));
  try {
    const path = join(dir, "tinyasr-assets.mjs");
    writeFileSync(path, workerManifest(pins));
    const manifest = await import(path);
    expect(manifest.ASSETS).toEqual(pins);
    for (const [key, values] of Object.entries({ LANGUAGES, DETECTORS, SLOTS, PACKS }))
      expect(manifest[key]).toEqual(values);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("both the file served and the model unpacked in memory must match", () => {
  const hash = data => createHash("sha256").update(data).digest("hex");
  const raw = Buffer.from("test model");
  const gzip = gzipSync(raw);
  const pin = { bytes: gzip.length, sha256: hash(gzip), rawBytes: raw.length, rawSha256: hash(raw) };
  const verify = overrides => verifyAsset("sample.tzf.gz", gzip, { ...pin, ...overrides });
  expect(verify({})).toEqual(raw);
  expect(verify({ rawSha256: undefined })).toEqual(raw);
  expect(verifyAsset("plain", raw, { bytes: raw.length, sha256: hash(raw) })).toBe(raw);
  expect(() => verify({ sha256: pin.rawSha256 })).toThrow("Checksum mismatch");
  expect(() => verify({ rawSha256: pin.sha256 })).toThrow("Unpacked checksum mismatch");
  expect(() => verify({ rawBytes: raw.length - 1 })).toThrow();
});

test("invalid inputs and output aliases cannot replace or publish files", () => {
  const assets = mkdtempSync(join(tmpdir(), "ears-tinyasr-"));
  try {
    const wasm = join(assets, "bridge.wasm");
    const out = join(assets, "out");
    const run = overrides => stageTinyASR({ assets, wasm, out, packs: ["fr-de"], ...overrides });
    writeFileSync(wasm, Buffer.from("0061736d01000000", "hex")); // Valid but empty module.
    for (const packs of [[], ["../fr-de"], ["fr-de", "fr-de"], ["unknown"]])
      expect(() => run({ packs })).toThrow(/Usage|Select/);
    expect(() => run({ languages: ["de"] })).toThrow("Select");
    expect(() => run({ packs: undefined, languages: ["en", "xx"] })).toThrow("Select");
    expect(() => run({ packs: undefined, languages: ["zh-Hant", "zh-Hans"] })).toThrow("build-tinyasr.sh");
    expect(() => run({})).toThrow("build-tinyasr.sh");
    expect(existsSync(out)).toBe(false);
    expect(() => run({ out: assets })).toThrow("empty output directory");
    symlinkSync(assets, out, "dir");
    expect(() => run({ out: out + "/" })).toThrow("empty output directory");
    expect(() => run({ out: join(assets, "new"), wasm: out })).toThrow("regular file");
    expect(readdirSync(assets).sort()).toEqual(["bridge.wasm", "out"]);
    expect(readFileSync(wasm).toString("hex")).toBe("0061736d01000000");
  } finally {
    rmSync(assets, { recursive: true, force: true });
  }
});
