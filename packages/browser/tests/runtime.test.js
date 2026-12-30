import { expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createHash } from "node:crypto";
import os from "node:os";
import path from "node:path";
import {
  MOONSHINE_RUNTIME,
  stageMoonshineRuntime,
  verifyRuntimeArchive,
} from "../scripts/stage-runtime.mjs";

test("default runtime is the vendored final-audio fix, not stock v0.1.5", () => {
  expect(MOONSHINE_RUNTIME.archiveVersion).toBe("0.1.5-ears.1");
  expect(MOONSHINE_RUNTIME.version).toBe("0.1.5-ears.2");
  expect(MOONSHINE_RUNTIME.coreRevision).toBe("5a1358d3253b81ef24ae2a23cb25fe47bb16b783");
  expect(MOONSHINE_RUNTIME.url).toBeUndefined();
  expect(() => verifyRuntimeArchive(Buffer.from("unverified runtime"))).toThrow("checksum mismatch");
});

test("ordinary staging works offline and records the patched runtime provenance", async () => {
  const temporary = mkdtempSync(path.join(os.tmpdir(), "ears-vendored-runtime-test-"));
  const fetch = globalThis.fetch;
  globalThis.fetch = () => { throw new Error("Vendored runtime attempted a download"); };
  try {
    await stageMoonshineRuntime(temporary);
    const manifest = JSON.parse(readFileSync(path.join(temporary, "runtime-manifest.json")));
    expect(manifest).toEqual(MOONSHINE_RUNTIME);
    expect(manifest.wasmSha256).toBe(MOONSHINE_RUNTIME.wasmSha256);
    const loader = readFileSync(path.join(temporary, "moonshine.mjs"), "utf8");
    expect(createHash("sha256").update(loader).digest("hex")).toBe(manifest.loaderSha256);
    expect(manifest.maximumMemoryPages).toEqual({ tiny: 8192, small: 12288 });
    const small = readFileSync(path.join(temporary, "moonshine-small.mjs"), "utf8");
    expect(createHash("sha256").update(small).digest("hex")).toBe(manifest.smallLoaderSha256);
    expect(small).toContain("initial:INITIAL_MEMORY/65536,maximum:12288,shared:true");
    expect(small).toContain("getHeapMax=()=>805306368");
    expect(small).not.toContain("maximum:65536");
    const worker = readFileSync(path.join(temporary, "stt-worker.js"), "utf8");
    expect(createHash("sha256").update(worker).digest("hex")).toBe(manifest.workerSha256);
    expect(worker).toContain('msg.modelArch === 4 ? (await import("./moonshine-small.mjs")).default : undefined');
    expect(loader).toContain("initial:INITIAL_MEMORY/65536,maximum:8192,shared:true");
    expect(loader).toContain("getHeapMax=()=>536870912");
    expect(loader).not.toContain("maximum:65536");
    const wasm = readFileSync(path.join(temporary, "moonshine.wasm"));
    expect(createHash("sha256").update(wasm).digest("hex")).toBe(manifest.wasmSha256);
  } finally {
    globalThis.fetch = fetch;
    rmSync(temporary, { recursive: true, force: true });
  }
});
