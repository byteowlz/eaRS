#!/usr/bin/env bun
// Build a local eaRS catalog and immutable waqy releases. Never publish or activate them.
import { createHash } from "node:crypto";
import { lstatSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";

const digest = (data: Uint8Array | string) => createHash("sha256").update(data).digest("hex");
const validId = /^[a-z0-9][a-z0-9_-]*$/;
const shared = ["mel", "embedding"];

function readRegular(dir: string, file: string) {
  if (!/^[\w-]+\.(onnx|json)$/.test(file)) throw new Error(`Not a plain filename: ${file}`);
  const path = join(dir, file);
  const stat = lstatSync(path);
  if (!stat.isFile() || !stat.size || stat.size > 32 * 1024 * 1024) throw new Error(`Invalid file: ${file}`);
  return readFileSync(path);
}

function json(dir: string, file: string, value: unknown) {
  writeFileSync(join(dir, file), JSON.stringify(value, null, 2) + "\n", { flag: "wx" });
}

function loadSource(source: string) {
  const bytes = readRegular(source, "manifest.json");
  const manifest = JSON.parse(bytes.toString());
  const { release, classifiers, threshold } = manifest;
  if (typeof release !== "string" || !release || !Array.isArray(classifiers) ||
      !Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) throw new Error("Invalid waqy manifest");
  return { manifest, sourceHash: digest(bytes) };
}

export function packWake(source: string, out: string, starts: string[], stops: string[] = []) {
  const { manifest, sourceHash } = loadSource(source);
  const selected = [...starts, ...stops];
  if (!starts.length || new Set(selected).size !== selected.length) throw new Error("Expected unique heads and at least one start phrase");
  for (const id of selected) {
    if (!validId.test(id) || shared.includes(id) || !manifest.classifiers.includes(id)) throw new Error(`Invalid or missing head: ${id}`);
  }
  const { threshold } = manifest;
  function release(ids: string[], action: "start" | "stop") {
    const classifiers = [...ids].sort();
    const key = digest(JSON.stringify([sourceHash, action, classifiers]));
    const name = `ears-${action}-${key.slice(0, 16)}`;
    const dir = join(out, name);
    mkdirSync(dir);
    const files = Object.fromEntries([...shared, ...classifiers].map(id => {
      const entry = manifest.files[id];
      if (typeof entry?.file !== "string" || !entry.file.endsWith(".onnx")) throw new Error(`Missing ONNX file: ${id}`);
      const data = readRegular(source, entry.file);
      if (digest(data) !== entry.sha256) throw new Error(`Checksum mismatch: ${id}`);
      writeFileSync(join(dir, entry.file), data, { flag: "wx" });
      return [id, { file: entry.file, sha256: entry.sha256, bytes: data.length }];
    }));
    const heads = classifiers.map(id => {
      const meta = manifest.heads?.[id];
      return { name: id, ...files[id], phrase: meta?.phrase ?? id, languages: meta?.languages ?? [], kind: meta?.kind ?? "wake" };
    });
    json(dir, "manifest.json", {
      release: name, classifiers, threshold, files, private: true, source_manifest_sha256: sourceHash,
      qualification: manifest.qualification, owner_recordings: manifest.owner_recordings,
      heads: Object.fromEntries(heads.map(h => [h.name, { phrase: h.phrase, languages: h.languages, kind: h.kind }])),
    });
    return { name, threshold, frontend: { mel: files.mel, embedding: files.embedding }, heads };
  }
  // Refuse existing outputs. Write the catalog last so incomplete packs are not discoverable.
  mkdirSync(out, { mode: 0o700 });
  try {
    const releases = [release(starts, "start")];
    if (stops.length) releases.push(release(stops, "stop"));
    json(out, "catalog.json", { schema: "waqy-catalog/1", releases });
    return { catalog: join(out, "catalog.json"), sourceHash, starts: join(out, releases[0].name),
      stops: stops.length ? join(out, releases[1].name) : undefined };
  } catch (error) {
    rmSync(out, { recursive: true, force: true });
    throw error;
  }
}

if (import.meta.main) {
  const { positionals: [source, out, ...starts], values } = parseArgs({
    args: Bun.argv.slice(2), options: { stop: { type: "string", multiple: true } }, allowPositionals: true,
  });
  if (!source || !out || !starts.length) throw new Error("Usage: wake-pack SOURCE NEW_DIR START... [--stop HEAD]...");
  console.log(JSON.stringify(packWake(resolve(source), resolve(out), starts, values.stop), null, 2));
}
