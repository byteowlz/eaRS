import { afterEach, beforeEach, expect, test } from "bun:test";
import { Recognizer } from "../src/index";

const options = { provider: "tinyasr", language: "auto", sampleRate: 16000, runtimeBaseUrl: "/asr/" };
const original = { Worker: globalThis.Worker, location: globalThis.location };
let workers;
class LocalWorker {
	messages = [];
	terminated = false;
	constructor(url, opts) {
		expect(url.href).toBe("https://test.local/asr/tinyasr-worker.js");
		expect(opts.type).toBe("module");
		workers.push(this);
	}
	postMessage(message, transfer) {
		const copy = structuredClone(message, { transfer });
		this.messages.push(copy);
		if (copy.type === "init") queueMicrotask(() => this.done());
		else this.reply?.(copy);
	}
	send(data) { this.onmessage?.({ data }); }
	done() { this.send({ done: true }); }
	terminate() { this.terminated = true; }
}
beforeEach(() => {
	workers = [];
	globalThis.location = new URL("https://test.local/app");
	globalThis.Worker = LocalWorker;
});
afterEach(() => {
	globalThis.Worker = original.Worker;
	if (original.location === undefined) delete globalThis.location;
	else globalThis.location = original.location;
});
const tick = () => new Promise(resolve => setTimeout(resolve, 0));
function setup() {
	const r = new Recognizer();
	const events = [];
	r.subscribe(e => events.push(e));
	return { r, events };
}

test("validate TinyASR language lists and asset origins before starting the worker", async () => {
	const { r } = setup();
	for (const bad of [
		{language: "it", languages: ["it", "en"]}, {language: "xx"}, {languages: ["de","de"]},
		{languages: ["de"]}, {languages: null}, {languages: ["de", "xx"]}, {languages: new Array(2)},
		{runtimeBaseUrl: "https://elsewhere.test/asr/"}, {runtimeBaseUrl: "/asr"},
		{runtimeBaseUrl: "https://name:test@test.local/"}, {runtimeBaseUrl: "/asr/?next=/"},
		{provider: "ears", language: "fr"}, {provider: "moonshine", language: "it"},
	]) await expect(r.prepare({ ...options, ...bad })).rejects.toThrow();
	expect(workers).toHaveLength(0);
});

test("resample and fence a partial block between turns, map words to the capture clock", async () => {
	const { r, events } = setup();
	await r.prepare({ ...options, sampleRate: 48000 });
	const [w] = workers;
	expect(w.messages[0]).toEqual({ type: "init", language: "auto", languages: ["de", "en"] });
	let id = 0;
	w.reply = ({ type }) => {
		if (type === "end") {
			const interval = { start: 0, end: 0.01, granularity: "word" };
			const line = { id: String(id++), text: "Ja", interval };
			w.send({ event: { type: "preview", ...line } });
			w.send({ event: { type: "completed", ...line, words: [{ text: line.text, interval }] } });
		}
		w.done();
	};
	const a = new Float32Array(4800).fill(0.25);
	r.feed(a, { version: 1, startMs: 500, endMs: 600 });
	const first = r.endUtterance();
	r.feed(new Float32Array(479));
	const finish = r.finish();
	expect(r.finish()).toBe(finish);
	await Promise.all([first,finish]);
	expect(a.length).toBe(4800);
	expect(w.messages.map(m => m.samples?.length ?? m.type)).toEqual(["init",1280,320,"end",160,"end"]);
	expect(w.messages[1].samples[0]).toBe(0.25);
	expect(events.find(e => e.type === "word").capture).toEqual({version: 1, startMs: 500, endMs: 510, granularity: "word"});
	expect(events.filter(e => e.type === "completed")).toHaveLength(2);
	expect(w.terminated).toBe(true);
});

test("no additional audio enters a busy worker and cancelling fences stale messages", async () => {
	const { r, events } = setup();
	await r.prepare(options);
	const [w] = workers;
	r.feed(new Float32Array(3200));
	const boundary = r.endUtterance();
	await tick();
	expect(w.messages.map(m => m.type)).toEqual(["init","audio"]);
	const stale = w.onmessage;
	r.cancel();
	await expect(boundary).rejects.toThrow(/cancelled/);
	expect(w.terminated).toBe(true);
	await r.prepare({ ...options, language: "fr" });
	stale({data:{event:{type:"completed",id:"stale",text:"lost"}}});
	expect(events.some(e => e.type === "completed")).toBe(false);
	expect(workers[1].messages[0].languages).toEqual(["fr"]);
	r.cancel();
});

test("failed lazy load closes the session without a fallback or stuck boundary", async () => {
	const { r, events } = setup();
	await r.prepare(options);
	const [w] = workers;
	w.reply = () => w.send({ error: "Wrong TinyASR checksum" });
	r.feed(new Float32Array(3000));
	await expect(r.endUtterance()).rejects.toThrow("Wrong TinyASR checksum");
	expect(w.terminated).toBe(true);
	expect(events.filter(e => e.type === "error")).toEqual([{type:"error",message:"Wrong TinyASR checksum"}]);
	expect(() => r.feed(new Float32Array(1))).toThrow(/not ready/);
	expect(workers).toHaveLength(1);
});

test("queued audio is bounded while an on-demand pack is being fetched", async () => {
	const { r } = setup();
	await r.prepare(options);
	r.feed(new Float32Array(1600));
	expect(() => r.feed(new Float32Array(30 * 16000))).toThrow(/falling behind/);
	expect(workers[0].terminated).toBe(true);
});

test("synchronous state listeners can cancel before worker construction or teardown", async () => {
	for (const state of ["preparing", "finishing"]) {
		const { r } = setup();
		r.subscribe(e => { if (e.type === "state" && e.state === state) r.cancel(); });
		if (state === "preparing") {
			await expect(r.prepare(options)).rejects.toMatchObject({ name: "AbortError" });
			expect(workers).toHaveLength(0);
		} else {
			await r.prepare(options);
			await expect(r.finish()).rejects.toMatchObject({ name: "AbortError" });
			expect(workers[0].terminated).toBe(true);
		}
	}
});

test("finish drains accepted audio even at the boundary limit", async () => {
	const { r } = setup();
	await r.prepare(options);
	const [w] = workers;
	w.reply = () => w.done();
	r.feed(new Float32Array(200));
	const turns = Array.from({ length: 32 }, () => r.endUtterance());
	const extra = r.endUtterance();
	const end = r.finish();
	await expect(extra).rejects.toThrow("Too many pending");
	await Promise.all([...turns, end]);
	expect(w.messages.filter(m => m.type === "end")).toHaveLength(33);
	expect(w.terminated).toBe(true);
});

test("changing caller configuration cannot bypass the queued audio bound", async () => {
	const { r } = setup();
	const mutable = { ...options };
	await r.prepare(mutable);
	mutable.sampleRate = 96000;
	expect(() => r.feed(new Float32Array(31 * 16000))).toThrow(/falling behind/);
});

test("finish preserves a failed pack's cause instead of reporting cancellation", async () => {
	const { r } = setup();
	await r.prepare(options);
	const [w] = workers;
	w.reply = () => w.send({ error: "Model fetch failed" });
	r.feed(new Float32Array(2400));
	await expect(r.finish()).rejects.toThrow("Model fetch failed");
});

test("shared speech classes require an explicit writing choice, and legacy workers only handle v1", async () => {
	const { r } = setup();
	for (const languages of [["sr","sr_latn"], ["zh-Hant","zh-Hans"], ["ar-EG","en","ar"], ["no-Nynorsk","no-Bokmål"]])
		await expect(r.prepare({ ...options, languages })).rejects.toThrow("one script");
	expect(workers).toHaveLength(0);
	await expect(r.prepare({ ...options, languages: ["de","zh-Hant"] })).rejects.toThrow("Update");
	expect(workers[0].terminated).toBe(true);
	globalThis.Worker = class extends LocalWorker {
		done() { this.send({ done: true, wide: true }); }
	};
	await r.prepare({ ...options, languages: ["ku-Kurmanji", "ku-Sorani", "zh-Hant"] });
	expect(workers[1].messages[0].languages).toEqual(["ku-Kurmanji", "ku-Sorani", "zh-Hant"]);
	r.cancel();
});
