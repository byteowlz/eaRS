import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  cpSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

// Runtime code only, not ASR weights. No stock/CDN fallback.
const vendor = fileURLToPath(new URL("./vendor/moonshine/", import.meta.url));
const archiveManifest = JSON.parse(readFileSync(path.join(vendor, "manifest.json"), "utf8"));
function verifyDigest(bytes, expected, label) {
  if (createHash("sha256").update(bytes).digest("hex") !== expected)
    throw new Error(`Moonshine ${label} checksum mismatch; refusing unverified assets`);
}

export function verifyRuntimeArchive(bytes) {
  verifyDigest(bytes, archiveManifest.sha256, "runtime");
}

// The archive digest pins the input. Pin the staged loader separately so a
// vendor update cannot silently restore a 4 GiB shared-memory reservation.
const loaderSha256 = "a1fd5b2b4408beffbb9ec9c9af2790e505058423e2e61dabcaef55e81a022117";
const smallLoaderSha256 = "2427efc0096a494f0a969b75c4a377944ac5b266748ce959534e5d84789fc935";
const workerSha256 = "4fae5ca368ca90c6d23999f364dd07409e43514fa885f524fe4f7774ce71f134";
const maximumMemoryPages = Object.freeze({ tiny: 8192, small: 12288 });
export const MOONSHINE_RUNTIME = Object.freeze({
  ...archiveManifest, archiveVersion: archiveManifest.version, version: "0.1.5-ears.2",
  loaderSha256, smallLoaderSha256, workerSha256, maximumMemoryPages,
});

function capSharedMemory(source, pages) {
  const allocation = "new WebAssembly.Memory({initial:INITIAL_MEMORY/65536,maximum:65536,shared:true})";
  const heapMax = "getHeapMax=()=>4294901760";
  if (source.split(allocation).length !== 2 || source.split(heapMax).length !== 2)
    throw new Error("Review Moonshine memory limits before updating the runtime");
  // Emscripten rounds growth up. Limit that target too, not just Memory.grow.
  return source
    .replace(allocation, allocation.replace("maximum:65536", `maximum:${pages}`))
    .replace(heapMax, `getHeapMax=()=>${pages * 65536}`);
}

function writeVerified(file, contents, digest) {
  verifyDigest(contents, digest, path.basename(file));
  writeFileSync(file, contents);
}

function stageMemoryLimits(source) {
  const loader = path.join(source, "moonshine.mjs");
  const original = readFileSync(loader, "utf8");
  writeVerified(loader, capSharedMemory(original, maximumMemoryPages.tiny), loaderSha256);
  writeVerified(path.join(source, "moonshine-small.mjs"),
    capSharedMemory(original, maximumMemoryPages.small), smallLoaderSha256);

  // The SDK starts a separate worker per preparation. Use the runtime's factory
  // option only for SmallStreaming (4); English Small cannot load in 512 MiB.
  const worker = path.join(source, "stt-worker.js");
  const options = "const moduleOptions = {";
  const factory = 'factory: msg.modelArch === 4 ? (await import("./moonshine-small.mjs")).default : undefined,';
  writeVerified(worker, readFileSync(worker, "utf8").replace(options,
    `${options}\n        ${factory}`), workerSha256);
}

/** Stage the self-contained pinned repair offline, preserving the worker tree. */
export async function stageMoonshineRuntime(destination) {
  const archive = path.join(vendor, "runtime.tar.gz");
  verifyRuntimeArchive(readFileSync(archive));
  const temporary = mkdtempSync(path.join(os.tmpdir(), "ears-moonshine-"));
  try {
    execFileSync("tar", ["-xzf", archive, "-C", temporary]);
    const source = path.join(temporary, "dist");
    verifyDigest(readFileSync(path.join(source, "moonshine.wasm")), MOONSHINE_RUNTIME.wasmSha256, "WASM");
    stageMemoryLimits(source);
    mkdirSync(destination, { recursive: true });
    for (const name of readdirSync(source))
      if (/\.(js|mjs|wasm)$/.test(name))
        cpSync(path.join(source, name), path.join(destination, name));
    cpSync(path.join(temporary, "README.md"), path.join(destination, "MOONSHINE-README.md"));
    cpSync(fileURLToPath(new URL("./MOONSHINE-LICENSE.txt", import.meta.url)),
      path.join(destination, "MOONSHINE-LICENSE.txt"));
    cpSync(fileURLToPath(new URL("./licenses/", import.meta.url)),
      path.join(destination, "licenses"), { recursive: true });
    writeFileSync(path.join(destination, "runtime-manifest.json"),
      JSON.stringify(MOONSHINE_RUNTIME, null, 2) + "\n");
  } finally {
    rmSync(temporary, { recursive: true, force: true });
  }
}
