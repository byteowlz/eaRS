import { createHash } from "node:crypto";
import {
  constants, copyFileSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { gunzipSync } from "node:zlib";
import catalog from "./tinyasr-catalog.json" with { type: "json" };
import { ASSETS, LANGUAGES, PACKS, SLOTS, workerManifest } from "./tinyasr-assets.js";

const scripts = fileURLToPath(new URL(".", import.meta.url));
const digest = data => createHash("sha256").update(data).digest("hex");

function readRegular(path, size) {
  const stat = lstatSync(path);
  if (!stat.isFile()) throw new Error(`Expected a regular file at ${path}`);
  if (size !== undefined && stat.size !== size) throw new Error(`Size mismatch for ${path}`);
  return readFileSync(path);
}

export function verifyAsset(name, bytes, pin) {
  if (bytes.length !== pin.bytes || digest(bytes) !== pin.sha256)
    throw new Error(`Checksum mismatch for ${name}`);
  if (name.endsWith(".gz")) {
    const raw = gunzipSync(bytes, { maxOutputLength: pin.rawBytes });
    if (raw.length !== pin.rawBytes || (pin.rawSha256 && digest(raw) !== pin.rawSha256))
      throw new Error(`Unpacked checksum mismatch for ${name}`);
    return raw;
  }
  return bytes;
}

// Check the local bridge without instantiating or running it.
function checkBridge(bytes, wide) {
  const module = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(module);
  const exports = new Map(WebAssembly.Module.exports(module).map(({ name, kind }) => [name, kind]));
  const functions = ["file_buf", "load", "pcm", "vad", "reset_vad", "detect", "start", "feed", "output"];
  if (wide) functions.push("detect_wide");
  if (imports.length !== 1 || imports[0].module !== "env" || imports[0].name !== "seconds" ||
      imports[0].kind !== "function" || exports.get("memory") !== "memory" ||
      functions.some(name => exports.get(name) !== "function"))
    throw new Error("Expected tinyasr.wasm from scripts/build-tinyasr.sh");
}

// Accept the upstream notices with LF or CRLF and with or without a final newline.
const notices = {
  "TINYASR-LICENSE.txt": "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
  "SILERO-LICENSE.txt": "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b",
};

// Only used when --download is explicit. Never replace a local file, even
// if corrupted. Revalidate cached bytes at staging just like offline inputs.
async function downloadMissing(assets, names) {
  for (const name of names) {
    const path = join(assets, name);
    if (lstatSync(path, { throwIfNoEntry: false })) continue;
    const url = `https://huggingface.co/TelegramMessenger/TinyASR/resolve/${catalog.revision}/models/${name}`;
    const response = await fetch(url, { signal: AbortSignal.timeout(180000) });
    if (!response.ok || !response.body) throw new Error(`Cannot fetch ${name} (HTTP ${response.status})`);
    const pin = ASSETS[name];
    const bytes = Buffer.alloc(pin.bytes);
    let offset = 0;
    for await (const chunk of response.body) {
      if (offset + chunk.length > bytes.length) throw new Error(`Oversized download: ${name}`);
      bytes.set(chunk, offset);
      offset += chunk.length;
    }
    if (offset !== pin.bytes || digest(bytes) !== pin.sha256)
      throw new Error(`Download checksum mismatch for ${name}`);
    writeFileSync(path, bytes, { flag: "wx" });
  }
}

/** Stage local files synchronously by default. With download: true, await the result. */
export function stageTinyASR({ assets, wasm, out, packs, languages, download = false }) {
  if (languages !== undefined) {
    if (packs !== undefined || !Array.isArray(languages) || !languages.every(code => LANGUAGES.includes(code)))
      throw new Error("Select known TinyASR languages or packs, not both");
    packs = [...new Set(languages.map(code => PACKS[SLOTS[LANGUAGES.indexOf(code)]]))];
  }
  if (!assets || !wasm || !out || !Array.isArray(packs) || !packs.length)
    throw new Error("Usage: node stage-tinyasr.mjs --assets DIR --wasm FILE --out DIR --packs fr-de,en-ru-uk,en-es-it-pt");
  const names = packs.map(pack => `${pack}.tzf.gz`);
  if (new Set(names).size !== names.length || names.some(name => !Object.hasOwn(ASSETS, name)))
    throw new Error("Select each pack at most once from tinyasr-catalog.json");
  out = resolve(out);
  assets = resolve(assets);
  const destination = lstatSync(out, { throwIfNoEntry: false });
  if (destination && (!destination.isDirectory() || readdirSync(out).length))
    throw new Error("Expected a new or empty output directory");
  if (!lstatSync(assets).isDirectory()) throw new Error("Expected a local assets directory");

  // Reject incompatible old WASM before touching large model files.
  const files = { "tinyasr.wasm": readRegular(wasm) };
  checkBridge(files["tinyasr.wasm"], packs.some(pack => PACKS.indexOf(pack) >= 3));
  for (const [name, hash] of Object.entries(notices)) {
    files[name] = readRegular(join(assets, name));
    if (digest(files[name].toString().replaceAll("\r\n", "\n").trimEnd()) !== hash)
      throw new Error(`License mismatch for ${name}`);
  }
  files["EARS-LICENSE.txt"] = readRegular(join(scripts, "../LICENSE"));
  files["tinyasr-worker.js"] = readRegular(join(scripts, "tinyasr-worker.js"));

  if (download === true) {
    for (const name of ["silero_vad.onnx", "tinylid.bin"])
      verifyAsset(name, readRegular(join(assets, name), ASSETS[name].bytes), ASSETS[name]);
    return downloadMissing(assets, names).then(() => publish(assets, files, names, out));
  }
  publish(assets, files, names, out);
}

function publish(assets, files, names, out) {
  // Never retain an entire multi-pack deployment in memory. Spool the exact
  // verified bytes privately, then publish only after every file passed.
  mkdirSync(dirname(out), { recursive: true });
  const temp = mkdtempSync(join(dirname(out), ".tinyasr-"));
  try {
    const pins = {};
    for (const name of ["silero_vad.onnx", "tinylid.bin", ...names]) {
      const pin = ASSETS[name];
      const bytes = readRegular(join(assets, name), pin.bytes);
      const raw = verifyAsset(name, bytes, pin);
      pins[name] = { ...pin, rawSha256: pin.rawSha256 ?? digest(raw) };
      writeFileSync(join(temp, name), bytes, { flag: "wx" });
    }
    files["tinyasr-assets.js"] = workerManifest(pins);
    if (!lstatSync(out, { throwIfNoEntry: false })) mkdirSync(out);
    if (!lstatSync(out).isDirectory() || readdirSync(out).length)
      throw new Error("Expected an empty output directory");
    for (const name of Object.keys(pins))
      copyFileSync(join(temp, name), join(out, name), constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE);
    for (const [name, bytes] of Object.entries(files))
      writeFileSync(join(out, name), bytes, { flag: "wx" });
  } finally {
    rmSync(temp, { recursive: true, force: true });
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const options = Object.fromEntries(["assets", "wasm", "out", "packs", "languages"].map(name => [name, { type: "string" }]));
  options.download = { type: "boolean" };
  const { values } = parseArgs({ options });
  await stageTinyASR({ ...values, packs: values.packs?.split(","), languages: values.languages?.split(",") });
}
