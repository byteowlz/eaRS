import { afterEach, expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { packWake } from "./wake-pack";

const roots: string[] = [];
afterEach(() => {
  for (const dir of roots.splice(0)) rmSync(dir, { recursive: true, force: true });
});
function fixture() {
  const dir = mkdtempSync(join(tmpdir(), "ears-wake-"));
  roots.push(dir);
  const classifiers = ["test", "hey_test", "test-stop", "unselected"];
  const files = Object.fromEntries(["mel", "embedding", ...classifiers].map(id => {
    const file = `${id}.onnx`;
    writeFileSync(join(dir, file), id);
    return [id, { file, sha256: createHash("sha256").update(id).digest("hex") }];
  }));
  const manifest = { release: "test", threshold: 0.6, classifiers, files, private: true,
    heads: { hey_test: { phrase: "Hey Test", languages: ["en"] } } };
  writeFileSync(join(dir, "manifest.json"), JSON.stringify(manifest));
  return { dir, out: join(dir, "out"), manifest };
}
const read = (file: string) => JSON.parse(readFileSync(file, "utf8"));

test("explicit subsets only; start-only consumers cannot start on a stop phrase", () => {
  const { dir, out } = fixture();
  const pack = packWake(dir, out, ["test", "hey_test"], ["test-stop"]);
  const catalog = read(pack.catalog);
  expect(catalog.schema).toBe("waqy-catalog/1");
  expect(catalog.releases[0].heads[0]).toMatchObject({ phrase: "Hey Test", languages: ["en"], bytes: 8 });
  expect(catalog.releases[1].heads[0].name).toBe("test-stop");
  const manifest = read(join(pack.starts, "manifest.json"));
  expect(manifest.classifiers).toEqual(["hey_test", "test"]);
  expect(Object.keys(manifest.files)).toEqual(["mel", "embedding", "hey_test", "test"]);
  expect(manifest.private).toBe(true);
  expect(existsSync(join(pack.starts, "unselected.onnx"))).toBe(false);
  expect(packWake(dir, join(dir, "again"), ["hey_test", "test"]).starts.split("ears-start-").pop()).toBe(pack.starts.split("ears-start-").pop());
  expect(() => packWake(dir, out, ["test"])).toThrow();
  expect(read(pack.catalog)).toEqual(catalog);
});

test("missing, ambiguous and tampered heads fail without publishing a partial catalog", () => {
  const { dir, out } = fixture();
  expect(() => packWake(dir, out, ["missing"])).toThrow();
  expect(() => packWake(dir, out, ["test"], ["test"])).toThrow();
  writeFileSync(join(dir, "test-stop.onnx"), "tampered");
  expect(() => packWake(dir, out, ["test"], ["test-stop"])).toThrow(/Checksum/);
  expect(existsSync(out)).toBe(false);
});

test("refuse symlinks and path traversal in source file references", () => {
  const { dir, out, manifest } = fixture();
  unlinkSync(join(dir, "test.onnx"));
  symlinkSync(join(dir, "mel.onnx"), join(dir, "test.onnx"));
  expect(() => packWake(dir, out, ["test"])).toThrow(/Invalid file/);
  manifest.files.test.file = "../test.onnx";
  writeFileSync(join(dir, "manifest.json"), JSON.stringify(manifest));
  expect(() => packWake(dir, out, ["test"])).toThrow(/plain filename/);
  expect(existsSync(out)).toBe(false);
});
