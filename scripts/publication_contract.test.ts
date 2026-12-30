import { expect, test } from "bun:test";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const configPath = resolve(root, "publish.toml");
// The policy stays private; the generated mirror must still carry the inputs.
const policy = existsSync(configPath)
  ? (Bun.TOML.parse(readFileSync(configPath, "utf8")) as { docs?: string[] })
  : undefined;

test("every published doc input exists in the source tree", () => {
  if (!policy) return;
  for (const path of policy.docs ?? []) {
    expect(existsSync(resolve(root, path)), path).toBe(true);
  }
});

test("public snapshots retain build-required CPack documentation", () => {
  // Any vendored CMake project whose CPack configuration reads a document at
  // configure time (even for library-only builds) needs it in the snapshot.
  for (const entry of readdirSync(resolve(root, "vendor"), { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    for (const source of [`vendor/${entry.name}`, `vendor/${entry.name}/source`]) {
      const cmakePath = resolve(root, source, "CMakeLists.txt");
      if (!existsSync(cmakePath)) continue;
      const cmake = readFileSync(cmakePath, "utf8");
      for (const [, file] of cmake.matchAll(/set\(CPACK_RESOURCE_FILE_\w+\s+"\$\{PROJECT_SOURCE_DIR\}\/([^"\n]+)"\)/g)) {
        const path = `${source}/${file}`;
        expect(existsSync(resolve(root, path)), path).toBe(true);
        if (policy && file.endsWith(".md")) expect(policy.docs).toContain(path);
      }
    }
  }
});
