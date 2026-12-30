import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { ASSETS } from "../scripts/tinyasr-assets.js";
import { stageTinyASR, verifyAsset } from "../scripts/stage-tinyasr.mjs";

test("the three TinyASR packs and two unpacked detectors have distinct wire contracts", () => {
  expect(Object.keys(ASSETS).sort()).toEqual([
    "en-es-it-pt.tzf.gz", "en-ru-uk.tzf.gz", "fr-de.tzf.gz", "silero_vad.onnx", "tinylid.bin",
  ]);
  for (const [name, pin] of Object.entries(ASSETS)) {
    expect(pin.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(pin.rawSha256).toMatch(/^[a-f0-9]{64}$/);
    expect(pin.bytes < pin.rawBytes).toBe(name.endsWith(".gz"));
    expect(pin.sha256 !== pin.rawSha256).toBe(name.endsWith(".gz"));
  }
});

test("both the file served and the model unpacked in memory must match", () => {
  const hash = data => createHash("sha256").update(data).digest("hex");
  const raw = Buffer.from("test model");
  const gzip = gzipSync(raw);
  const pin = { bytes: gzip.length, sha256: hash(gzip), rawBytes: raw.length, rawSha256: hash(raw) };
  const verify = overrides => verifyAsset("sample.tzf.gz", gzip, { ...pin, ...overrides });
  expect(verify({})).toEqual(raw);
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
