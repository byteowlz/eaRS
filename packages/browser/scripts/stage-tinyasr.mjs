import { createHash } from "node:crypto";
import { lstatSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { gunzipSync } from "node:zlib";
import { ASSETS } from "./tinyasr-assets.js";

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
    if (raw.length !== pin.rawBytes || digest(raw) !== pin.rawSha256)
      throw new Error(`Unpacked checksum mismatch for ${name}`);
    return raw;
  }
  return bytes;
}

// Check the local bridge without instantiating or running it.
function checkBridge(bytes) {
  const module = new WebAssembly.Module(bytes);
  const imports = WebAssembly.Module.imports(module);
  const exports = new Map(WebAssembly.Module.exports(module).map(({ name, kind }) => [name, kind]));
  const functions = ["file_buf", "load", "pcm", "vad", "reset_vad", "detect", "start", "feed", "output"];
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

/** Stage a selected set of local packs and the common worker in a new or empty directory. */
export function stageTinyASR({ assets, wasm, out, packs }) {
  if (!assets || !wasm || !out || !Array.isArray(packs) || !packs.length)
    throw new Error("Usage: node stage-tinyasr.mjs --assets DIR --wasm FILE --out DIR --packs fr-de,en-ru-uk,en-es-it-pt");
  const names = packs.map(pack => `${pack}.tzf.gz`);
  if (new Set(names).size !== names.length || names.some(name => !Object.hasOwn(ASSETS, name)))
    throw new Error("Select each pack at most once from fr-de, en-ru-uk, en-es-it-pt");
  out = resolve(out);
  assets = resolve(assets);
  const destination = lstatSync(out, { throwIfNoEntry: false });
  if (destination && (!destination.isDirectory() || readdirSync(out).length))
    throw new Error("Expected a new or empty output directory");
  if (!lstatSync(assets).isDirectory()) throw new Error("Expected a local assets directory");

  // Validate everything first. Write exactly the verified buffers, never re-open inputs.
  const files = { "tinyasr.wasm": readRegular(wasm) };
  checkBridge(files["tinyasr.wasm"]);
  for (const [name, hash] of Object.entries(notices)) {
    files[name] = readRegular(join(assets, name));
    if (digest(files[name].toString().replaceAll("\r\n", "\n").trimEnd()) !== hash)
      throw new Error(`License mismatch for ${name}`);
  }
  for (const name of ["silero_vad.onnx", "tinylid.bin", ...names]) {
    const pin = ASSETS[name];
    files[name] = readRegular(join(assets, name), pin.bytes);
    verifyAsset(name, files[name], pin);
  }
  files["EARS-LICENSE.txt"] = readRegular(join(scripts, "../LICENSE"));
  for (const name of ["tinyasr-worker.js", "tinyasr-assets.js"])
    files[name] = readRegular(join(scripts, name));
  mkdirSync(out, { recursive: true });
  for (const [name, bytes] of Object.entries(files))
    writeFileSync(join(out, name), bytes, { flag: "wx" });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const options = Object.fromEntries(["assets", "wasm", "out", "packs"].map(name => [name, { type: "string" }]));
  const { values } = parseArgs({ options });
  stageTinyASR({ ...values, packs: values.packs?.split(",") });
}
