import { expect, test } from "bun:test";
import { Recognizer } from "../src/index";
import type { MoonshineHost } from "../src/moonshine";
import type { LanguageDetector, Prediction } from "../src/tinylid";
import type { RecognitionEvent } from "../src/types";
import { AdaptiveGain } from "../src/gain";

const options = {
	provider: "moonshine", sampleRate: 16000, language: "auto",
	runtimeBaseUrl: "/runtime/", tinyLidBaseUrl: "/lid/",
} as const;
const frame = 512, step = frame * 25;
const pcm = (n: number, level = 0.1) => new Float32Array(n).fill(level);
const de = (score = 0.9): Prediction => ({ language: "de", score });
const en = (score = 0.9): Prediction => ({ language: "en", score });
const silence: Prediction = { language: null, score: 0 };

function fixture(...probes: Prediction[]) {
	const events: RecognitionEvent[] = [];
	const loads: string[] = [], traces: string[] = [], sizes: number[] = [];
	const results: string[] = [];
	const data: Float32Array[][] = [];
	let current = -1;
	let listener!: Parameters<MoonshineHost["setListener"]>[1];
	const detector: LanguageDetector = {
		async prepare() {},
		async vad(block) { return block.some(Boolean) ? 0.9 : 0.05; },
		async detect(block) {
			sizes.push(block.length);
			return probes.shift() ?? silence;
		},
		async reset() { traces.push("reset"); },
		close() { traces.push("dispose detector"); },
	};
	const host: MoonshineHost = {
		async loadTranscriber({ transcriberId, source, modelArch, options }) {
			expect(modelArch).toBe(2);
			expect(options).toEqual({ vad_threshold: "0", vad_max_segment_duration: "30" });
			expect(Object.keys(source.files)).toHaveLength(8);
			loads.push(transcriberId);
		},
		async createStream(lang) {
			traces.push("select " + lang);
			data.push([]);
			current++;
		},
		setListener(_, value) { listener = value; },
		async start() { traces.push("start"); },
		addAudio(_, samples, rate) {
			expect(rate).toBe(16000);
			data[current].push(samples.slice());
		},
		queuedSeconds() { return 0; },
		async stop() {
			traces.push("stop");
			const text = results.shift() ?? "done";
			listener.onLineTextChanged({ line: { id: "same", isComplete: false, text } });
			listener.onLineCompleted({ line: {
				id: "same", isComplete: true, text, startTime: 0, duration: 0.1,
				words: [{ text: "done", start: 0.01, end: 0.09 }],
			} });
		},
		async closeStream() { traces.push("retire"); },
		close() { traces.push("dispose host"); },
	};
	const r = new Recognizer({
		loadMoonshineHost: async () => host, createDetector: () => detector,
		socketFactory: () => { throw new Error("unexpected audio upload"); },
	});
	r.subscribe(event => events.push(event));
	return { r, detector, host, traces, loads, events, sizes, data, results,
		get listener() { return listener; },
		languages: () => events.filter(e => e.type === "language").map(e => e.language) };
}

test("a whole line doubled only on stop keeps one copy and its final capture span", async () => {
	const f = fixture(en());
	const text = "We should take an earlier train home tomorrow.";
	const line = { id: "1", isComplete: false, startTime: 0, text };
	f.host.stop = async () => {
		f.listener.onLineTextChanged({ line: { ...line, duration: 2.2, text: text.slice(0, -1) } });
		f.listener.onLineTextChanged({ line: { ...line, duration: 2.8 } });
		f.listener.onLineCompleted({ line: {
			...line, duration: 3.2, isComplete: true, text: text + " " + text,
		} });
	};
	await f.r.prepare(options);
	f.r.feed(pcm(4 * step), { version: 1, startMs: 2000, endMs: 5200 });
	await f.r.finish();
	const previews = f.events.filter(e => e.type === "preview");
	expect(previews.map(e => e.text)).toEqual([text.slice(0, -1), text]);
	expect(f.events.filter(e => e.type === "completed")).toEqual([{
		type: "completed", id: previews[1].id, text,
		capture: { version: 1, startMs: 2000, endMs: 5200, granularity: "line" },
	}]);
});

test("replay includes every prefix sample once, even when the caller reuses the buffer", async () => {
	const f = fixture(en(0.52), de(0.61), de(0.67));
	await f.r.prepare(options);
	const input = Float32Array.from({ length: 3 * step + 723 }, (_, i) => (i % 64) / 64);
	const expected = input.slice();
	for (let i = 0; i < input.length; i += 701) {
		const chunk = input.subarray(i, i + 701);
		f.r.feed(chunk);
		chunk.fill(0);
	}
	const finishing = f.r.finish();
	expect(f.r.finish()).toBe(finishing);
	await finishing;
	expect(f.loads).toEqual(["de", "en"]);
	expect(f.sizes).toEqual([step, 2 * step, 3 * step]);
	expect(f.languages()).toEqual(["de"]);
	expect(f.data[0].flatMap(a => [...a])).toEqual([...expected]);
	expect(f.traces).toEqual(["select de", "start", "stop", "retire", "reset", "dispose detector", "dispose host"]);
});

test("automatic pause switches language, with distinct IDs and shifted line/word clocks", async () => {
	const f = fixture(de(), en());
	await f.r.prepare(options);
	const audio = pcm(3 * step);
	audio.fill(0, step, 2 * step);
	f.r.feed(audio, { version: 1, startMs: 2000, endMs: 4400 });
	await f.r.finish();
	expect(f.languages()).toEqual(["de", "en"]);
	const lines = f.events.filter(e => e.type === "completed");
	expect(lines.map(e => e.capture?.startMs)).toEqual([2000, 3600]);
	expect(lines[0].id).not.toBe(lines[1].id);
	expect(f.events.filter(e => e.type === "word").map(e => e.capture.startMs)).toEqual([2010, 3610]);
	expect(f.traces.indexOf("retire")).toBeLessThan(f.traces.indexOf("select en"));
});

test("explicit boundaries drain short clips, support immediate re-feed and keep both models loaded", async () => {
	const f = fixture(en(0.57), de(0.68));
	await f.r.prepare({ ...options, sampleRate: 48000 });
	f.r.feed(pcm(4801));
	const done = f.r.endUtterance();
	f.r.feed(pcm(4800));
	await done;
	await f.r.finish();
	expect(f.sizes).toEqual([1601, 1600]);
	expect(f.languages()).toEqual(["en", "de"]);
	expect(f.loads).toEqual(["de", "en"]);
});

test("a weak result and silence never open a decoder or inherit the last language", async () => {
	const f = fixture(de(), en(0.49), silence);
	await f.r.prepare(options);
	f.r.feed(pcm(6400));
	await f.r.endUtterance();
	f.r.feed(pcm(6400));
	await f.r.endUtterance();
	f.r.feed(pcm(1600, 0));
	await f.r.finish();
	expect(f.languages()).toEqual(["de", null]);
	expect(f.data).toHaveLength(1);
});

test("both decoders agree on weak speech without publishing either trial", async () => {
	const f = fixture(en(0.1), en(0.2), en(0.3));
	f.results.push("What is this?", "what IS this");
	await f.r.prepare(options);
	f.r.feed(pcm(2 * step));
	await f.r.finish();
	expect(f.traces.filter(x => x.startsWith("select"))).toEqual(["select en", "select de"]);
	expect(f.traces.filter(x => x === "retire")).toHaveLength(2);
	expect(f.events.filter(e => e.type === "language")).toEqual([
		{ type: "language", language: "en", score: 0.3, recovery: "agreement" },
	]);
	expect(f.events.some(e => e.type === "preview")).toBeFalse();
	expect(f.events.filter(e => e.type === "completed").map(e => e.text)).toEqual(["What is this?"]);
});

test("the more stable candidate retains original audio, IDs and capture times across turns", async () => {
	const f = fixture(en(), de(0.2), de(0.2), de(0.25), en());
	f.results.push("first", "Wir sind gleich da.", "a b c d", "wir sind schon da", "a x y z", "next");
	await f.r.prepare(options);
	f.r.feed(pcm(step), { version: 1, startMs: 1000, endMs: 1800 });
	await f.r.endUtterance();
	f.r.feed(pcm(2 * step), { version: 1, startMs: 1800, endMs: 3400 });
	await f.r.endUtterance();
	f.r.feed(pcm(step), { version: 1, startMs: 3400, endMs: 4200 });
	await f.r.finish();
	expect(f.languages()).toEqual(["en", "de", "en"]);
	expect(f.events.filter(e => e.type === "language")[1]?.recovery).toBe("stability");
	const lines = f.events.filter(e => e.type === "completed");
	expect(new Set(lines.map(e => e.id)).size).toBe(3);
	expect(lines.map(e => e.text)).toEqual(["first", "Wir sind gleich da.", "next"]);
	expect(lines.map(e => e.capture?.startMs)).toEqual([1000, 1800, 3400]);
	const starts = f.events.filter(e => e.type === "word").map(e => e.capture.startMs);
	expect(starts).toHaveLength(3);
	[1010, 1810, 3410].forEach((time, i) => expect(starts[i]).toBeCloseTo(time, 6));
	expect(f.data[3][0].slice(0, 800)).toEqual(pcm(800, 0));
	expect(f.data[3][0].slice(800)).toEqual(f.data[1][0].slice());
	expect(f.traces.filter(x => x === "retire")).toHaveLength(6);
});

test("both competing readings can corroborate an invariant transcript at two-thirds similarity", async () => {
	const text = "The new train to Berlin leaves from platform seven.";
	const f = fixture(en(0.1), en(0.2), en(0.21));
	f.results.push(
		text, "The old train to Bonn leaves from platform eight.",
		"the new train to berlin leaves from platform seven",
		"The old train to Bonn leaves from platform nine.",
	);
	await f.r.prepare(options);
	f.r.feed(pcm(2 * step), { version: 1, startMs: 2000, endMs: 3600 });
	await f.r.finish();
	expect(f.events.filter(e => e.type === "language")).toEqual([
		{ type: "language", language: "en", score: 0.21, recovery: "consensus" },
	]);
	expect(f.events.some(e => e.type === "preview")).toBeFalse();
	const lines = f.events.filter(e => e.type === "completed");
	expect(lines.map(e => e.text)).toEqual([text]);
	expect(lines[0].capture?.startMs).toBe(2000);
	expect(f.events.filter(e => e.type === "word").map(e => e.capture.startMs)).toEqual([2010]);
	expect(f.data.map(chunks => chunks[0].length)).toEqual([2 * step, 2 * step, 2 * step + 800, 2 * step + 800]);
	expect(f.traces.filter(x => x === "retire")).toHaveLength(4);
});

test("partial agreement cannot resolve ties, changing preferred words or weak support from either pass", async () => {
	const text = "eins zwei drei vier fünf sechs sieben acht";
	const near = "eins zwei drei vier fünf sechs neun zehn";
	const far = "eins zwei drei vier fünf elf neun zehn";
	const loop = "eins zwei drei vier eins zwei drei vier";
	const short = "eins zwei drei vier fünf sechs sieben";
	for (const results of [
		[text, near, text, near],
		[text, near, text.replace("acht", "neun"), near.replace("zehn", "elf")],
		[text, near, text, far],
		[text, far, text, near],
		[loop, loop + " fünf", loop, loop + " sechs"],
		[short, short + " acht", short, short + " neun"],
	]) {
		const f = fixture(de(0.1), de(0.2), de(0.3));
		f.results.push(...results);
		await f.r.prepare(options);
		f.r.feed(pcm(2 * step));
		await f.r.finish();
		expect(f.languages()).toEqual([null]);
		expect(f.events.some(e => ["word", "completed", "preview"].includes(e.type))).toBeFalse();
	}
});

const original = "Wir fahren morgen um acht mit dem Zug nach Berlin und zurück.";
const shifted = "Wir fahren heute um neun mit dem Bus nach Dresden und zurück.";
const third = "Wir fahren heute um neun mit dem Zug nach Berlin und zurück.";
const competing = "one two three four five six seven eight nine ten eleven twelve";
const unstable = "one two three four a b c d e f g h";

test("a third framing corroborates both borderline readings without shifting the committed text", async () => {
	const f = fixture(de(0.1), de(0.2), de(0.3));
	f.results.push(original, competing, shifted, third, unstable);
	await f.r.prepare(options);
	f.r.feed(pcm(2 * step), { version: 1, startMs: 1200, endMs: 2800 });
	await f.r.finish();
	expect(f.events.filter(e => e.type === "language")).toEqual([
		{ type: "language", language: "de", score: 0.3, recovery: "stability" },
	]);
	const lines = f.events.filter(e => e.type === "completed");
	expect(lines.map(e => e.text)).toEqual([original]);
	expect(lines[0].capture?.startMs).toBe(1200);
	expect(f.events.some(e => e.type === "preview")).toBeFalse();
	expect(f.traces.filter(x => x.startsWith("select"))).toEqual([
		"select de", "select en", "select de", "select de", "select en",
	]);
	expect(f.data[3][0].slice(0, 1600)).toEqual(pcm(1600, 0));
	expect(f.data[3][0].slice(1600)).toEqual(f.data[0][0].slice());
	expect(f.traces.filter(x => x === "retire")).toHaveLength(5);
});

test("borderline recovery rejects one-sided corroboration and repeatable or empty alternatives", async () => {
	for (const [extra, alternate, passes] of [
		[original, unstable, 4], [shifted, unstable, 4], ["", unstable, 4],
		[third, "one two three four five b c d e f g h", 5], [third, "", 5],
	] as const) {
		const f = fixture(de(0.1), de(0.2), de(0.3));
		f.results.push(original, competing, shifted, extra, alternate);
		await f.r.prepare(options);
		f.r.feed(pcm(2 * step));
		await f.r.finish();
		expect(f.data).toHaveLength(passes);
		expect(f.languages()).toEqual([null]);
		expect(f.events.some(e => ["word", "completed", "preview"].includes(e.type))).toBeFalse();
	}
});

test("unstable, short and repetitive candidates never get a third framing", async () => {
	for (const [first, second] of [
		[original, shifted.replace("fahren", "gehen")],
		["a b c d e f", "a b c d x y"],
		["a b c a b c a b c", "a b c a b c x y z"],
	]) {
		const f = fixture(en(0.1), en(0.2), en(0.3));
		f.results.push(first, competing, second);
		await f.r.prepare(options);
		f.r.feed(pcm(2 * step));
		await f.r.finish();
		expect(f.data).toHaveLength(3);
		expect(f.languages()).toEqual([null]);
	}
});

test("cancelling during the extra framing check prevents another pass or a late result", async () => {
	const f = fixture(de(0.1), de(0.2), de(0.3));
	f.results.push(original, competing, shifted, third, unstable);
	const stop = f.host.stop;
	f.host.stop = async id => {
		await stop(id);
		if (f.data.length === 4) f.r.cancel();
	};
	await f.r.prepare(options);
	f.r.feed(pcm(2 * step));
	await expect(f.r.endUtterance()).rejects.toThrow("cancelled");
	expect(f.data).toHaveLength(4);
	expect(f.events.some(e => ["word", "completed", "preview", "language"].includes(e.type))).toBeFalse();
});

test("ties, contradictions, insufficient evidence and repeated text do not qualify", async () => {
	for (const results of [
		["ein kurzer Satz", "unrelated short text", "ein kurzer Satz", "unrelated short text"],
		["ein kurzer Satz", "unrelated short text", "andere Wörter hier", "unrelated short text"],
		["ein kurzer Satz", "", "ein kurzer Satz", ""],
		["nein", "nein"],
		["nein nein nein", "nein nein nein"],
	]) {
		const f = fixture(de(0.1), de(0.1), de(0.2));
		f.results.push(...results);
		await f.r.prepare(options);
		f.r.feed(pcm(2 * step));
		await f.r.finish();
		expect(f.languages()).toEqual([null]);
		expect(f.events.some(e => ["word", "completed", "preview"].includes(e.type))).toBeFalse();
	}
});

test("opt-out, low scores, silence and absent detector labels bypass recovery", async () => {
	for (const [result, level, enabled] of [
		[de(0.4), 0.1, false], [de(0.049), 0.1, true], [de(0.2), 0, true], [silence, 0.1, true],
	] as const) {
		const f = fixture(result, result, result);
		await f.r.prepare({ ...options, recoverUncertain: enabled });
		f.r.feed(pcm(2 * step, level));
		await f.r.finish();
		expect(f.data).toHaveLength(0);
		expect(f.languages()).toEqual([null]);
	}
});

test("cancel during a comparison retires the host and never commits tentative text", async () => {
	const f = fixture(de(0.1), de(0.1), de(0.2));
	const stop = f.host.stop.bind(f.host);
	f.results.push("ein kurzer Satz", "ein kurzer Satz");
	f.host.stop = async id => { await stop(id); f.r.cancel(); };
	await f.r.prepare(options);
	f.r.feed(pcm(2 * step));
	await expect(f.r.endUtterance()).rejects.toThrow("cancelled");
	expect(f.traces.filter(x => x === "dispose host")).toHaveLength(1);
	expect(f.data).toHaveLength(1);
	expect(f.events.some(e => ["word", "completed", "preview", "language"].includes(e.type))).toBeFalse();
});

test("a weak first observation cannot qualify as a second confirming vote", async () => {
	const f = fixture(en(0.49), en(0.52), de(0.8));
	await f.r.prepare(options);
	f.r.feed(pcm(3 * step));
	await f.r.finish();
	expect(f.languages()).toEqual(["de"]);
});

test("full-turn verification replays raw audio and corrects one draft before committing", async () => {
	const f = fixture(de(), en(), de(0.8));
	f.results.push("vorher", "wrong draft", "die richtige Zeile");
	await f.r.prepare({ ...options, verifyLanguage: true });
	f.r.feed(pcm(step), { version: 1, startMs: 0, endMs: 800 });
	await f.r.endUtterance();
	const audio = pcm(2 * step + 311, 0.001);
	audio.fill(0.01, step, step + 640);
	f.r.feed(audio, { version: 1, startMs: 800, endMs: 800 + audio.length / 16 });
	await f.r.finish();
	expect(f.sizes).toEqual([step, step, audio.length]);
	expect(f.events.filter(e => e.type === "language").at(-1)).toEqual({
		type: "language", language: "de", score: 0.8, correction: true,
	});
	expect(f.data[1].flatMap(a => [...a])).not.toEqual([...audio]);
	expect(f.data[2]).toHaveLength(1);
	expect(f.data[2][0]).toEqual(audio);
	const lines = f.events.filter(e => e.type === "completed");
	const drafts = f.events.filter(e => e.type === "preview");
	expect(drafts.map(e => e.text)).toEqual(["vorher", "wrong draft"]);
	expect(lines.map(e => e.text)).toEqual(["vorher", "die richtige Zeile"]);
	expect(lines[1].id).toBe(drafts[1].id);
	expect(lines[1].capture?.startMs).toBe(800);
	expect(f.events.filter(e => e.type === "word").map(e => e.capture.startMs)).toEqual([10, 810]);
});

test("verification needs a strong opposite vote and a usable replacement", async () => {
	for (const [vote, enabled, passes] of [
		[de(), false, 1], [en(), true, 1], [silence, true, 1],
		[de(0.799), true, 1], [de(), true, 2],
	] as const) {
		const f = fixture(en(), vote);
		f.results.push("original", " ");
		await f.r.prepare({ ...options, verifyLanguage: enabled });
		f.r.feed(pcm(2 * step));
		await f.r.finish();
		expect(f.sizes).toEqual(enabled ? [step, 2 * step] : [step]);
		expect(f.data).toHaveLength(passes);
		expect(f.languages()).toEqual(["en"]);
		expect(f.events.filter(e => e.type === "completed").map(e => e.text)).toEqual(["original"]);
	}
});

test("verification skips long turns, committed lines and multiple stop completions", async () => {
	for (const mode of ["long", "committed", "multiple"] as const) {
		const f = fixture(en(), de());
		const extra = () => f.listener.onLineCompleted({
			line: { id: "extra", isComplete: true, text: "extra line" },
		});
		const stop = f.host.stop;
		if (mode === "multiple") f.host.stop = async id => { extra(); await stop(id); };
		await f.r.prepare({ ...options, verifyLanguage: true });
		for (let i = 0; i < (mode === "long" ? 4 : 1); i++) {
			f.r.feed(pcm(5 * step));
			await new Promise(resolve => setTimeout(resolve, 0));
		}
		if (mode === "committed") extra();
		await f.r.finish();
		expect(f.sizes).toEqual([step]);
		expect(f.languages()).toEqual(["en"]);
		expect(f.events.filter(e => e.type === "completed").map(e => e.text))
			.toEqual(mode === "long" ? ["done"] : ["extra line", "done"]);
	}
});

test("cancel on a corrected language never publishes either completion", async () => {
	const f = fixture(en(), de());
	f.r.subscribe(e => { if (e.type === "language" && e.correction) f.r.cancel(); });
	await f.r.prepare({ ...options, verifyLanguage: true });
	f.r.feed(pcm(2 * step));
	await expect(f.r.endUtterance()).rejects.toThrow("cancelled");
	expect(f.languages()).toEqual(["en", "de"]);
	expect(f.events.some(e => e.type === "completed" || e.type === "word")).toBeFalse();
});

test("long silence keeps a bounded pre-roll and shifts the capture interval", async () => {
	const f = fixture(...Array(7).fill(silence), de());
	await f.r.prepare(options);
	f.r.feed(pcm(5 * step, 0), { version: 1, startMs: 0, endMs: 4000 });
	await new Promise(resolve => setTimeout(resolve, 0));
	f.r.feed(pcm(2 * step, 0), { version: 1, startMs: 4000, endMs: 5600 });
	f.r.feed(pcm(step), { version: 1, startMs: 5600, endMs: 6400 });
	await f.r.finish();
	expect(f.languages()).toEqual(["de"]);
	expect(f.data[0][0].length).toBe(2 * step);
	expect(f.data[0][0].slice(0, step)).toEqual(pcm(step, 0));
	expect(f.events.find(e => e.type === "completed")?.capture?.startMs).toBe(4800);
});

test("unresolved speech stops at 29.6 s and does not leak into the next selection", async () => {
	const f = fixture(...Array(8).fill(en(0.1)), de());
	await f.r.prepare(options);
	for (let i = 0; i < 6; i++) {
		f.r.feed(pcm(6 * step));
		await new Promise(resolve => setTimeout(resolve, 0));
	}
	f.r.feed(pcm(2 * step));
	await f.r.finish();
	expect(f.sizes.slice(-2)).toEqual([37 * step, step]);
	expect(f.languages()).toEqual([null, "de"]);
	expect(f.data[0][0].length).toBe(step);
});

test("late language selection waits for replay ingestion before live backpressure", async () => {
	const f = fixture(...Array(6).fill(en(0.1)), de());
	f.host.queuedSeconds = () => f.data[0]?.length === 1 && lag-- > 0 ? 5.6 : 0;
	let lag = 1;
	await f.r.prepare(options);
	f.r.feed(pcm(4 * step));
	await new Promise(resolve => setTimeout(resolve, 10));
	f.r.feed(pcm(3 * step + frame));
	await f.r.finish();
	expect(f.languages()).toEqual(["de"]);
	expect(f.data[0].map(a => a.length)).toEqual([step * 7, frame]);
});

test("cancel while a prediction is pending discards speech and closes both resources", async () => {
	const f = fixture();
	let resolve!: (p: Prediction) => void;
	const entered = Promise.withResolvers<void>();
	f.detector.detect = async () => {
		entered.resolve();
		return new Promise(r => { resolve = r; });
	};
	await f.r.prepare(options);
	f.r.feed(pcm(step));
	await entered.promise;
	const flushing = f.r.endUtterance();
	f.r.cancel();
	resolve(de());
	await expect(flushing).rejects.toThrow("cancelled");
	expect(f.data).toHaveLength(0);
	expect(f.traces).toEqual(["dispose detector", "dispose host"]);
});

test("a detector failure closes the session without text or automatic fallback", async () => {
	const f = fixture();
	f.detector.detect = async () => { throw new Error("detector failure"); };
	await f.r.prepare(options);
	f.r.feed(pcm(123));
	await expect(f.r.endUtterance()).rejects.toThrow("detector failure");
	expect(f.events.filter(e => e.type === "error")).toHaveLength(1);
	expect(f.data).toHaveLength(0);
	expect(() => f.r.feed(pcm(frame))).toThrow("not ready");
});

test("invalid models, unrequested languages and overfull input fail closed", async () => {
	const f = fixture();
	for (const bad of [
		{ ...options, modelSize: "small" }, { ...options, tinyLidBaseUrl: "" },
		{ ...options, adaptiveGain: "es" }, { ...options, language: "de", adaptiveGain: "en" },
		{ ...options, modelBaseUrl: "https://example.test/" },
		{ ...options, modelBaseUrls: { en: "https://app.test/en", de: "https://app.test/de" } },
		{ provider: "ears", language: "auto", sampleRate: 16000 },
	]) await expect(f.r.prepare(bad as never)).rejects.toThrow();
	expect(f.loads).toHaveLength(0);
	await f.r.prepare(options);
	expect(() => f.r.feed(pcm(80001))).toThrow("falling behind");
	expect(f.traces).toContain("dispose host");
});

test("gain is optional, bounded and independent of packet size", async () => {
	const a = Float32Array.from({ length: 6400 }, (_, i) => i % 640 < 320 ? 0.0004 : -0.002);
	const once = a.slice(), chunks = a.slice();
	new AdaptiveGain().apply(once);
	const gain = new AdaptiveGain();
	for (let i = 0; i < chunks.length; i += 133) gain.apply(chunks.subarray(i, i + 133));
	expect(chunks).toEqual(once);
	expect(chunks.at(-1)).toBeCloseTo(-0.02, 5);
	const loud = Float32Array.of(1, -0.1, 0.005), original = loud.slice();
	gain.apply(loud);
	expect(loud).toEqual(original);
	const f = fixture(de(), en());
	await f.r.prepare(options);
	f.r.feed(a);
	await f.r.endUtterance();
	f.r.feed(a);
	await f.r.finish();
	expect(f.data[0][0]).toEqual(a);
	expect(f.data[1][0]).toEqual(once);
	const off = fixture(en());
	await off.r.prepare({ ...options, adaptiveGain: false });
	off.r.feed(a);
	await off.r.finish();
	expect(off.data[0][0]).toEqual(a);
});
