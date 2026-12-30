import { expect, test } from "bun:test";
import { Engine, readAsset, TinyAsrStream } from "../scripts/tinyasr-worker.js";
import { ASSETS, PACKS } from "../scripts/tinyasr-assets.js";
import { TINYASR_LANGUAGES, TINYASR_PACKS } from "../src/index";

const pcm = n => new Float32Array(n).fill(0.1);
function joined(chunks) {
	const audio = new Float32Array(chunks.reduce((n, chunk) => n + chunk.length, 0));
	let offset = 0;
	for (const chunk of chunks) {
		audio.set(chunk, offset);
		offset += chunk.length;
	}
	return audio;
}

const result = type => ({ type, words: [
	{ text: "OK", start: 0, end: 0.015, join: false },
	{ text: ".", start: 0.015, end: 0.02, join: true },
] });

async function fixture(language = "auto", predictions = [], languages = ["de", "en"]) {
	const events = [], loads = [], starts = [], masks = [], audio = [];
	let current;
	const engine = {
		load: async i => { loads.push(i); },
		vad: frame => frame[0] ? 1 : 0,
		reset() {},
		detect: (_, mask) => { masks.push([...mask]); return predictions.shift() ?? null; },
		start: async index => { starts.push(index); current = []; audio.push(current); },
		decode: chunk => {
			if (!chunk) return [result("completed")];
			current.push(chunk.slice());
			return current.length === 1 ? [result("preview")] : [];
		},
	};
	const stream = new TinyAsrStream(engine, e => events.push(e), { language, languages });
	await stream.prepare();
	return { stream, events, loads, starts, masks, audio };
}

test("fixed modes select the right shared pack, avoid LID and reuse sessions across turns", async () => {
	for (const [i, lang] of TINYASR_LANGUAGES.entries()) {
		const f = await fixture(lang, [], [lang]);
		expect(f.loads).toEqual([0, 2 + PACKS.indexOf(TINYASR_PACKS[lang])]);
		await f.stream.push(pcm(1024));
		await f.stream.closeTurn();
		await f.stream.closeTurn();
		await f.stream.push(pcm(1024));
		await f.stream.closeTurn();
		expect(f.masks).toEqual([]);
		expect(f.starts).toEqual([i, i]);
		const [p, c, p2, c2] = f.events;
		expect(p.type).toBe("preview");
		expect(c).toMatchObject({ type: "completed", id: p.id, text: "OK." });
		expect(c2.id).toBe(p2.id);
		expect(c2.id).not.toBe(c.id);
		expect(c2.interval.start).toBeCloseTo(1024 / 16000);
		expect(c2.words[1].interval.end).toBeCloseTo(1024 / 16000 + 0.02);
	}
});

test("live routing emits a preview before decoding the rest of the buffered opening", async () => {
	const f = await fixture("auto", [{index: 0, score: 0.99}]);
	const decode = f.stream.engine.decode;
	const seen = [];
	f.stream.engine.decode = chunk => {
		if (chunk) seen.push(f.events.at(-1)?.type);
		return decode(chunk);
	};
	await f.stream.push(pcm(25600));
	expect(seen.slice(0, 2)).toEqual(["language", "preview"]);
	expect(f.audio[0].map(chunk => chunk.length)).toEqual(Array(20).fill(1280));
	expect(f.events.some(e => e.type === "completed")).toBe(false);
	await f.stream.closeTurn();
	const preview = f.events.find(e => e.type === "preview");
	expect(f.events.filter(e => e.type === "completed").map(e => e.id)).toEqual([preview.id]);
});

test("routing only at close decodes the short turn in one call including the tail", async () => {
	const f = await fixture("auto", [{index: 1, score: 0.64}]);
	const source = pcm(8193);
	await f.stream.push(source);
	expect(f.starts).toHaveLength(0);
	await f.stream.closeTurn();
	expect(f.audio).toEqual([[source]]);
	expect(f.events.filter(e => e.type === "completed")).toHaveLength(1);
});

test("detection buffers and replays the prefix and fractional VAD tail exactly once", async () => {
	const f = await fixture("auto", [{index: 0, score: 0.66}, {index: 1, score: 0.99}]);
	expect(f.loads).toEqual([0, 1]);
	const source = Float32Array.from({length: 41313}, (_, i) => (1 + i % 127) / 128);
	for (let i = 0; i < source.length; i += 479) await f.stream.push(source.subarray(i, i + 479));
	await f.stream.closeTurn();
	expect(f.masks).toEqual([[3,0,0],[3,0,0]]);
	expect(f.starts).toEqual([1]);
	expect(joined(f.audio[0])).toEqual(source);
	expect(f.events.filter(e => e.type === "language")).toEqual([{type: "language", language: "en", score: 0.99}]);
});

test("Silero pause ends one turn and lets the next use another language", async () => {
	const f = await fixture("auto", [{index: 2, score: 1}, {index: 5, score: 1}], ["fr","pt"]);
	await f.stream.push(pcm(512 * 60));
	await f.stream.push(new Float32Array(512 * 50));
	await f.stream.push(pcm(512 * 10));
	await f.stream.closeTurn();
	expect(f.masks).toEqual([[36,0,0],[36,0,0]]);
	expect(f.starts).toEqual([2,5]);
	expect(f.events.filter(e => e.type === "speech").map(e => e.active)).toEqual([true,false,true,false]);
	expect(f.events.filter(e => e.type === "completed").map(e => e.interval.start)).toEqual([0, 110 * 512 / 16000]);
});

test("long silence has no transcript, preserves pre-roll and advances the stream clock", async () => {
	const f = await fixture("auto", [{index: 0, score: 1}]);
	await f.stream.push(new Float32Array(16000 * 45));
	expect(f.events).toEqual([]);
	expect(f.masks).toEqual([]);
	await f.stream.push(pcm(16000));
	await f.stream.closeTurn();
	const c = f.events.find(e => e.type === "completed");
	const n = f.audio[0].reduce((sum, block) => sum + block.length, 0);
	expect(c.interval.start).toBeGreaterThan(43);
	expect(c.interval.start + n / 16000).toBeCloseTo(46);
});

test("weak or undetectable speech never silently takes a default route", async () => {
	const f = await fixture("auto", Array(22).fill({index: 1, score: 0.38}));
	await f.stream.push(pcm(8 * 16000));
	await f.stream.closeTurn();
	expect(f.events.filter(e => e.type === "language")).toEqual([{type: "language", language: null, score: 0.38}]);
	expect(f.starts).toEqual([]);
	expect(f.masks.length).toBeLessThan(20);
});

test("early previews and delayed commits receive distinct IDs without duplicate words", async () => {
	const f = await fixture("en");
	f.stream.engine.decode = samples => samples ?
		[result("preview"), result("completed"), result("preview")] : [result("completed")];
	await f.stream.push(pcm(1024));
	await f.stream.closeTurn();
	expect(f.events.map(e => e.id)).toEqual(["0","0","1","1"]);
	expect(f.events.filter(e => e.words).map(e => e.words.length)).toEqual([2,2]);
});

test("worker rejects missing, truncated, oversized or corrupted model responses", async () => {
	const old = globalThis.fetch;
	const name = "silero_vad.onnx";
	const n = ASSETS[name].bytes;
	try {
		for (const [size, message] of [[0,"404"], [n-1,"Incomplete"], [n+1,"Oversized"], [n,"checksum"]]) {
			globalThis.fetch = async (url, opts) => {
				expect(opts).toMatchObject({mode: "same-origin", redirect: "error"});
				expect(url.pathname.endsWith("/"+name)).toBe(true);
				return new Response(new Uint8Array(size), { status: size ? 200 : 404 });
			};
			await expect(readAsset(name)).rejects.toThrow(message);
		}
	} finally { globalThis.fetch = old; }
});

test("pre-roll trimming keeps the detector aligned to the original VAD grid", async () => {
	const f = await fixture("auto", [{index: 1, score: 0.95}]);
	await f.stream.push(new Float32Array(512 * 71));
	await f.stream.push(pcm(512 * 74));
	await f.stream.closeTurn();
	const samples = f.audio[0].reduce((n, a) => n + a.length, 0);
	expect(samples % 512).toBe(0);
	expect(f.events.find(e => e.type === "completed").interval.start).toBe((145 * 512 - samples) / 16000);
});

test("a weak opening survives eight seconds and replays in full after later agreement", async () => {
	const f = await fixture();
	let calls = 0;
	f.stream.engine.detect = x => {
		calls++;
		return { index: 1, score: x.length < 160000 ? 0.15 : 0.61 };
	};
	await f.stream.push(pcm(8 * 16000));
	expect(f.starts).toHaveLength(0);
	expect(f.events.some(e => e.type === "language")).toBe(false);
	await f.stream.push(pcm(2 * 16000));
	await f.stream.closeTurn();
	expect(f.starts).toEqual([1]);
	expect(joined(f.audio[0])).toEqual(pcm(160000));
	expect(calls).toBeLessThan(20);
});

test("filtered retry requires the same language and never changes model input", async () => {
	for (const retryIndex of [0,1]) {
		const f = await fixture();
		const audio = Float32Array.from({ length: 8 * 16000 }, (_, i) => i % 2 ? -0.75 : 0.75);
		let retries = 0;
		f.stream.engine.detect = x => {
			if (x[0] === 0.75) return { index: 1, score: 0.3 };
			retries++;
			return {index: retryIndex, score: 0.71};
		};
		await f.stream.push(audio);
		await f.stream.closeTurn();
		expect(retries).toBe(1);
		if (retryIndex === 1) {
			expect(joined(f.audio[0])).toEqual(audio);
			expect(f.starts).toEqual([1]);
		} else {
			expect(f.starts).toEqual([]);
			expect(f.events.find(e => e.type === "language").language).toBeNull();
		}
	}
});

test("the wide mask preserves all three words including the sign bits", async () => {
	const indices = [0,31,32,63,64,93];
	const codes = indices.map(i => TINYASR_LANGUAGES[i]);
	const f = await fixture("auto", [{index: 93, score: 1}], codes);
	await f.stream.push(pcm(25600));
	expect(f.masks).toEqual([[0x80000001,0x80000001,0x20000001]]);
	expect(f.events.find(e => e.type === "language").language).toBe("zh-Hant");
	await expect(fixture("auto", [], ["de", "zh-Hant", "zh-Hans"])).rejects.toThrow("Invalid");
});

test("the detector rejects an unrequested language even when the low bit matches", () => {
	const engine = new Engine(() => ({
		memory: { buffer: new ArrayBuffer(16) },
		pcm: () => 4,
		detect_wide: (n,a,b,c) => {
			expect([n,a,b,c]).toEqual([1,1,1,0]);
			return 2 * 64 + 0.9;
		},
	}));
	expect(() => engine.detect(pcm(1), [1,1,0])).toThrow("Invalid");
});

test("at most three recent packs stay reachable, with the detector kept independently", async () => {
	const files = [];
	const engine = new Engine(() => ({
		memory: { buffer: new ArrayBuffer(16) }, file_buf: () => 4, load: () => 1,
	}), () => {}, async file => { files.push(file); return new Uint8Array(1); });
	const detector = engine.api;
	for (const i of [0,1,2,3,4,2,5,3]) await engine.load(i);
	expect(engine.api).toBe(detector);
	expect([...engine.decoders.keys()]).toEqual([2,5,3]);
	expect(files).toEqual(["silero_vad.onnx","tinylid.bin","fr-de.tzf.gz","en-ru-uk.tzf.gz",
		"en-es-it-pt.tzf.gz","am.tzf.gz","en-ru-uk.tzf.gz"]);
});
