// Self-host this module and its manifest beside the separately built WASM.
// Each worker owns a single serial recognizer. Only static asset GETs leave it.
import { ASSETS, LANGUAGES, DETECTORS, SLOTS, PACKS } from "./tinyasr-assets.js";

const RATE = 16000, FRAME = 512;
const FILES = ["silero_vad.onnx", "tinylid.bin", ...PACKS.map(name => name + ".tzf.gz")];
const decoder = new TextDecoder("utf-8", { fatal: true });

async function fetchFile(file) {
	const response = await fetch(new URL(file, import.meta.url), { mode: "same-origin", redirect: "error" });
	if (!response.ok) throw new Error(`Cannot load TinyASR ${file} (${response.status})`);
	return response;
}

async function checkedBytes(stream, file, size, hash, progress) {
	const bytes = new Uint8Array(size);
	const reader = stream.getReader();
	let count = 0, last = 0;
	try {
		for (;;) {
			const { value, done } = await reader.read();
			if (done) break;
			if (count + value.length > size) throw new Error(`Oversized TinyASR asset: ${file}`);
			bytes.set(value, count);
			count += value.length;
			if (progress && (count === size || count - last >= 1024 * 1024)) {
				progress({ type: "progress", file, loaded: count, total: size });
				last = count;
			}
		}
	} finally {
		if (count !== size) await reader.cancel();
		reader.releaseLock();
	}
	if (count !== size) throw new Error(`Incomplete TinyASR asset: ${file}`);
	const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
	if (Array.from(digest, b => b.toString(16).padStart(2, "0")).join("") !== hash)
		throw new Error(`Wrong TinyASR checksum: ${file}`);
	return bytes;
}

export async function readAsset(file, progress) {
	const pin = ASSETS[file];
	if (!pin?.rawSha256) throw new Error(`TinyASR asset not staged: ${file}`);
	const response = await fetchFile(file);
	const bytes = await checkedBytes(response.body, file, pin.bytes, pin.sha256, progress);
	if (!file.endsWith(".gz")) return bytes;
	const raw = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
	return checkedBytes(raw, file, pin.rawBytes, pin.rawSha256);
}

// A recognizer can live as long as its WASM instance. Keep the detector on
// its own instance, so evicting an idle pack never resets Silero mid-turn.
export class Engine {
	decoders = new Map();

	constructor(instantiate, emit, read = readAsset) {
		this.instantiate = instantiate;
		this.api = instantiate();
		this.emit = emit;
		this.read = read;
	}

	install(api, index, bytes) {
		const ptr = api.file_buf(bytes.length);
		if (!ptr) throw new Error("Cannot allocate TinyASR model buffer");
		new Uint8Array(api.memory.buffer, ptr, bytes.length).set(bytes);
		if (api.load(index) !== 1) throw new Error(`Cannot initialize TinyASR ${FILES[index]}`);
	}

	async load(index) {
		if (index < 2) {
			const bytes = await this.read(FILES[index], this.emit);
			this.install(this.api, index, bytes);
			if (index === 0) this.vadBytes = bytes;
			return;
		}
		let api = this.decoders.get(index);
		if (api) this.decoders.delete(index);
		else {
			if (this.decoders.size >= 3) this.decoders.delete(this.decoders.keys().next().value);
			const bytes = await this.read(FILES[index], this.emit);
			api = this.instantiate();
			this.install(api, 0, this.vadBytes);
			this.install(api, index, bytes);
		}
		this.decoders.set(index, api);
		return api;
	}

	copy(samples, api = this.api) {
		const ptr = api.pcm(samples.length);
		if (!ptr) throw new Error("Cannot allocate TinyASR audio buffer");
		new Float32Array(api.memory.buffer, ptr, samples.length).set(samples);
	}

	vad(frame) {
		this.copy(frame);
		const p = this.api.vad();
		if (!(p >= 0 && p <= 1)) throw new Error("Invalid TinyASR VAD result");
		return p;
	}

	reset() { this.api.reset_vad(); }

	detect(samples, mask) {
		this.copy(samples);
		const value = this.api.detect_wide
			? this.api.detect_wide(samples.length, ...mask)
			: this.api.detect(samples.length, mask[0]);
		if (value === -1) return null;
		const index = Math.floor(value / 2), score = value - 2 * index;
		if (!LANGUAGES[index] || !(mask[index >>> 5] & (1 << (index % 32))) || !(score >= 0 && score <= 1))
			throw new Error("Invalid TinyASR language prediction");
		return { index, score };
	}

	async start(index) {
		this.current = await this.load(2 + SLOTS[index]);
		if (this.current.start(index) !== 1) throw new Error("Cannot start TinyASR session");
	}

	decode(samples) {
		const api = this.current;
		if (samples) this.copy(samples, api);
		else this.current = undefined;
		const size = api.feed(samples?.length ?? 0);
		if (!size) throw new Error("TinyASR decoding failed");
		const ptr = api.output();
		return JSON.parse(decoder.decode(new Uint8Array(api.memory.buffer, ptr, size)));
	}
}

// A new session is required for a language change. Keep the undecided prefix
// for replay exactly once, with its own start on the continuous capture clock.
const FIRST = 1.6 * RATE, STEP = 0.4 * RATE, RETRY = 8 * RATE;
const REPLAY_BLOCK = 1280; // 80 ms at 16 kHz, matching the SDK input blocks.
// TinyLID accepts 30 seconds. Leave space for an incomplete frame. A weak
// opening must not cut off the first eight seconds of a longer sentence.
const LIMIT = 29.6 * RATE, PRE_ROLL = 13 * FRAME;

// Fourth-order Butterworth at 3.4 kHz, applied only to a copy for a guarded
// second detection on uncertain speech. The recognizer gets the original PCM.
function lowpass(samples) {
	const w = 2 * Math.PI * 3400 / RATE, c = Math.cos(w);
	for (const q of [0.541196100146197, 1.306562964876377]) {
		const a = Math.sin(w) / (2 * q);
		const b = (1 - c) / (2 * (1 + a)), a1 = -2 * c / (1 + a), a2 = (1 - a) / (1 + a);
		let u = 0, v = 0;
		samples = samples.map(x => {
			const y = b * x + u;
			u = 2 * b * x - a1 * y + v;
			v = b * x - a2 * y;
			return y;
		});
	}
	return samples;
}

export class TinyAsrStream {
	frame = new Float32Array(FRAME);
	filled = 0;
	prefix = new Float32Array(LIMIT + FRAME);
	next = FIRST;
	voiced = 0;
	quiet = 0;
	offset = 0;
	length = 0;
	active = false;
	serial = 0;
	preview = false;

	constructor(engine, emit, { language, languages }) {
		this.engine = engine;
		this.emit = emit;
		this.auto = language === "auto";
		this.index = LANGUAGES.indexOf(language);
		this.mask = new Uint32Array(3);
		const seen = new Set();
		for (const code of this.auto ? languages : [language]) {
			const index = LANGUAGES.indexOf(code);
			if (index < 0 || seen.has(DETECTORS[index])) throw new Error("Invalid TinyASR language list");
			if (!ASSETS[FILES[2 + SLOTS[index]]]) throw new Error(`TinyASR pack not staged for ${code}`);
			seen.add(DETECTORS[index]);
			this.mask[index >>> 5] |= 1 << (index % 32);
		}
		if (this.auto && seen.size < 2) throw new Error("TinyASR needs two or more languages");
	}

	async prepare() {
		await this.engine.load(0);
		if (this.auto) await this.engine.load(1);
		else await this.engine.load(2 + SLOTS[this.index]);
	}

	// Word times are relative to the engine session, including its initial
	// silence. Never infer them from the timing of worker replies.
	decode(samples) {
		const base = this.offset / RATE;
		const interval = (first, last, granularity) => {
			if (first && last && first.start >= 0 && last.end > first.start && last.end <= this.length / RATE)
				return { start: base + first.start, end: base + last.end, granularity };
		};
		for (const { type, words } of this.engine.decode(samples)) {
			let text = "";
			for (const word of words) text += (text && !word.join ? " " : "") + word.text;
			text = text.trim();
			if (!text && (type !== "preview" || !this.preview)) continue;
			const event = { type, text, id: String(this.serial), interval: interval(words[0], words.at(-1), "line") };
			if (type === "completed") {
				event.words = words.map(w => ({ text: w.text, interval: interval(w, w, "word") }));
				this.serial++;
				this.preview = false;
			} else this.preview = Boolean(text);
			this.emit(event);
		}
	}

	async choose(final) {
		const audio = this.prefix.subarray(0, this.length);
		let prediction = this.engine.detect(audio, this.mask);
		const retry = final ? this.length >= RETRY + 2 * RATE : this.length === RETRY;
		if (retry && prediction && prediction.index <= 1 && prediction.score >= 0.2 && prediction.score < 0.5) {
			const filtered = this.engine.detect(lowpass(audio), this.mask);
			if (filtered?.index === prediction.index && filtered.score >= 0.5) prediction = filtered;
		}
		const floor = final || this.length >= 4 * RATE ? 0.5 : 0.85;
		if (!prediction || prediction.score < floor) {
			if (final) this.emit({ type: "language", language: null, score: prediction?.score ?? 0 });
			return;
		}
		const { index, score } = prediction;
		await this.engine.start(index);
		this.active = true;
		this.emit({ type: "language", language: LANGUAGES[index], score });
		// A synchronous decoder call holds all its previews until it returns.
		// Stream the opening in short blocks unless the turn has already ended.
		if (final) return this.decode(audio);
		for (let i = 0; i < audio.length; i += REPLAY_BLOCK)
			this.decode(audio.subarray(i, i + REPLAY_BLOCK));
	}

	async frameIn(frame) {
		const p = this.engine.vad(frame);
		if (p >= 0.5) {
			if (!this.voiced) this.emit({ type: "speech", active: true });
			this.voiced++;
			this.quiet = 0;
		} else if (p < 0.35) this.quiet++;
		if (!this.active) this.prefix.set(frame, this.length);
		this.length += FRAME;
		if (this.active) this.decode(frame);
		else if (!this.voiced && this.length >= FIRST) {
			// Keep the detector on Silero's original 512-sample frame grid.
			// A partial-frame trim can change VAD and lose quiet openings.
			this.prefix.copyWithin(0, this.length - PRE_ROLL, this.length);
			this.offset += this.length - PRE_ROLL;
			this.length = PRE_ROLL;
		} else if (this.voiced >= 6 && this.length >= this.next && this.length < LIMIT) {
			this.next += this.next >= RETRY ? 2 * RATE : STEP;
			await this.choose(false);
		}
		if ((this.voiced && this.quiet >= 50) || (!this.active && this.length >= LIMIT))
			await this.closeTurn();
	}

	async push(samples) {
		if (!this.auto) {
			if (!this.active) {
				await this.engine.start(this.index);
				this.active = true;
			}
			this.length += samples.length;
			this.decode(samples);
			return;
		}
		for (let i = 0; i < samples.length;) {
			const n = Math.min(FRAME - this.filled, samples.length - i);
			this.frame.set(samples.subarray(i, i + n), this.filled);
			this.filled += n;
			i += n;
			if (this.filled === FRAME) {
				this.filled = 0;
				await this.frameIn(this.frame);
			}
		}
	}

	async closeTurn() {
		if (this.filled) {
			const tail = this.frame.subarray(0, this.filled);
			if (!this.active) this.prefix.set(tail, this.length);
			this.length += tail.length;
			if (this.active) this.decode(tail);
			this.filled = 0;
		}
		if (!this.active && this.voiced) await this.choose(true);
		if (this.active) this.decode(null);
		if (this.preview) this.emit({ type: "preview", id: String(this.serial), text: "" });
		if (this.voiced) this.emit({ type: "speech", active: false });
		if (this.auto) this.engine.reset();
		this.offset += this.length;
		this.length = this.voiced = this.quiet = 0;
		this.next = FIRST;
		this.active = this.preview = false;
		this.serial++;
	}
}

let stream;
const emit = event => self.postMessage({ event });
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
	self.onmessage = async ({ data }) => {
		try {
			if (data.type === "init" && !stream) {
				const code = await (await fetchFile("tinyasr.wasm")).arrayBuffer();
				const module = await WebAssembly.compile(code);
				const imports = { env: { seconds: () => performance.now() / 1000 } };
				const engine = new Engine(() => new WebAssembly.Instance(module, imports).exports, emit);
				stream = new TinyAsrStream(engine, emit, data);
				const wide = Boolean(engine.api.detect_wide);
				if (!wide && data.languages.some(code => LANGUAGES.indexOf(code) >= 8))
					throw new Error("Update tinyasr.wasm for additional languages");
				await stream.prepare();
				return self.postMessage({ done: true, wide });
			} else if (data.type === "audio") await stream.push(data.samples);
			else if (data.type === "end") await stream.closeTurn();
			else throw new Error("Unexpected TinyASR request");
			self.postMessage({ done: true });
		} catch (error) {
			self.postMessage({ error: String(error) });
		}
	};
}
