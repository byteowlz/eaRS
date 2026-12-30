// Keep the public SDK types self-contained and compile the same ABI into WASM.
import { readFileSync, writeFileSync } from "node:fs";
import catalog from "./tinyasr-catalog.json" with { type: "json" };
import { DETECTORS, LANGUAGES, PACKS, SLOTS } from "./tinyasr-assets.js";

const stringify = value => JSON.stringify(value);
if (process.argv[2] === "--rust") {
  console.log(`const LANGS: [&str; ${LANGUAGES.length}] = ${stringify(LANGUAGES)};`);
  console.log(`const SLOT: [usize; ${SLOTS.length}] = ${stringify(SLOTS)};`);
  console.log(`const PACKS: [&[&str]; ${PACKS.length}] = [`);
  for (const { outputs } of catalog.packs) console.log(`    &${stringify(outputs)},`);
  console.log("];");
} else {
  const path = new URL("../src/tinyasr-catalog.ts", import.meta.url);
  const packs = Object.fromEntries(catalog.languages.map(({ code, pack }) => [code, pack]));
  const source = `// Generated from scripts/tinyasr-catalog.json by node scripts/generate-tinyasr.mjs
export const TINYASR_LANGUAGES = Object.freeze(${stringify(LANGUAGES)} as const);
export const TINYASR_AUTO_LANGUAGES = Object.freeze(${stringify(catalog.auto)} as const);
export const TINYASR_PACKS = Object.freeze(${JSON.stringify(packs, null, "\t")} as const);
export const TINYASR_DETECTORS = Object.freeze(${stringify(DETECTORS)} as const);
`;
  if (process.argv[2] === "--check") {
    if (source !== readFileSync(path, "utf8")) throw new Error("Run node scripts/generate-tinyasr.mjs");
  } else writeFileSync(path, source);
}
