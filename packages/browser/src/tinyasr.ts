import { TINYASR_DETECTORS } from "./tinyasr-catalog";
import { PcmResampler } from "./audio";
import { TINYASR_LANGUAGES, type Emit, type RecognitionAdapter, type RecognitionOptions } from "./types";

type Options = Extract<RecognitionOptions, { provider: "tinyasr" }>;
const RATE = 16000;
const BLOCK = 1280; // 80 ms, also bounds the number of pending worker calls.
const MAX_AUDIO = 30 * RATE;
const DEFAULT_LANGUAGES = ["de", "en"] as const;

export function validateTinyAsr(options: Options) {
	if (typeof options.runtimeBaseUrl !== "string" || !options.runtimeBaseUrl.endsWith("/"))
		throw new Error("TinyASR needs a runtime directory URL with a trailing slash");
	if (options.language !== "auto") {
		if (options.languages !== undefined) throw new Error("Only automatic TinyASR accepts languages");
		return;
	}
	const enabled = options.languages === undefined ? DEFAULT_LANGUAGES : options.languages;
	if (!Array.isArray(enabled) || enabled.length < 2 || enabled.length > TINYASR_LANGUAGES.length ||
		new Set(enabled).size !== enabled.length || !Array.from(enabled).every(lang => TINYASR_LANGUAGES.includes(lang)))
		throw new Error("Automatic TinyASR requires at least two distinct supported languages");
	const detectors = enabled.map(lang => TINYASR_DETECTORS[TINYASR_LANGUAGES.indexOf(lang)]);
	if (new Set(detectors).size !== enabled.length)
		throw new Error("TinyASR accepts only one script or variant per spoken language");
}

/** Send one request at a time. While an automatic turn loads its first pack,
 * queue bounded PCM locally and keep the order of audio and explicit boundaries. */
export class TinyAsrAdapter implements RecognitionAdapter {
	readonly drainTimeoutMs = 180000;
	private readonly resampler: PcmResampler;
	private readonly sampleRate: number;
	private failure?: Error;
	private worker?: Worker;
	private queue = Promise.resolve();
	private pending = 0;
	private boundaries = 0;
	private block = new Float32Array(BLOCK);
	private filled = 0;
	private reject?: (error: Error) => void;

	constructor(private options: Options, private emit: Emit) {
		this.sampleRate = options.sampleRate;
		this.resampler = new PcmResampler(this.sampleRate, RATE);
	}

	async prepare() {
		const url = new URL(this.options.runtimeBaseUrl, location.href);
		if (url.origin !== location.origin || !["http:", "https:"].includes(url.protocol) ||
			url.username || url.password || url.search || url.hash || !url.pathname.endsWith("/"))
			throw new Error("TinyASR needs a same-origin directory URL");
		this.worker = new Worker(new URL("tinyasr-worker.js", url), { type: "module" });
		const { language, languages = DEFAULT_LANGUAGES } = this.options;
		const enabled = language === "auto" ? languages : [language];
		const needsWide = enabled.some(lang => TINYASR_LANGUAGES.indexOf(lang) >= 8);
		const wide = await this.request({ type: "init", language, languages: enabled });
		if (needsWide && !wide) throw new Error("Update the TinyASR runtime for additional languages");
	}

	private request(message: object, transfer: Transferable[] = []) {
		return new Promise<boolean>((resolve, reject) => {
			const worker = this.worker;
			if (!worker) throw this.failure ?? new DOMException("Recognition cancelled", "AbortError");
			const clear = () => {
				clearTimeout(timer);
				worker.onerror = worker.onmessage = worker.onmessageerror = null;
				this.reject = undefined;
			};
			const fail = (error: Error) => { clear(); reject(error); };
			const timer = setTimeout(() => fail(new Error("TinyASR worker timed out")), 120000);
			this.reject = fail;
			worker.onerror = e => fail(new Error(e.message || "TinyASR worker failed"));
			worker.onmessageerror = () => fail(new Error("Invalid TinyASR worker response"));
			worker.onmessage = ({ data }) => {
				if (data?.event) this.emit(data.event);
				else if (data?.done) { clear(); resolve(data.wide === true); }
				else fail(new Error(data?.error || "Invalid TinyASR worker response"));
			};
			try { worker.postMessage(message, transfer); }
			catch (error) { fail(error instanceof Error ? error : new Error(String(error))); }
		});
	}

	private enqueue(samples?: Float32Array) {
		const count = samples?.length ?? 0;
		this.pending += count;
		const item = this.queue.then(async () => {
			try {
				if (samples) await this.request({ type: "audio", samples }, [samples.buffer]);
				else await this.request({ type: "end" });
			} finally {
				this.pending -= count;
				if (!samples) this.boundaries--;
			}
		});
		this.queue = item.catch(error => {
			if (!this.worker) return;
			this.failure = error instanceof Error ? error : new Error(String(error));
			this.cancel();
			this.emit({ type: "error", message: this.failure.message });
		});
		return item;
	}

	feed(audio: Float32Array) {
		if (this.pending + this.filled + audio.length * RATE / this.sampleRate > MAX_AUDIO)
			throw new Error("TinyASR is falling behind");
		this.buffer(this.resampler.feed(audio));
	}

	private buffer(samples: Float32Array) {
		for (let i = 0; i < samples.length;) {
			const n = Math.min(BLOCK - this.filled, samples.length - i);
			this.block.set(samples.subarray(i, i + n), this.filled);
			this.filled += n;
			i += n;
			if (this.filled === BLOCK) this.flushBlock();
		}
	}

	private flushBlock() {
		if (!this.filled) return;
		void this.enqueue(this.block.subarray(0, this.filled));
		this.block = new Float32Array(BLOCK);
		this.filled = 0;
	}

	async endUtterance() {
		if (this.boundaries >= 32) throw new Error("Too many pending TinyASR boundaries");
		await this.flushTurn();
	}

	private flushTurn() {
		this.buffer(this.resampler.finish());
		this.flushBlock();
		this.boundaries++;
		return this.enqueue();
	}

	async finish() {
		// Reserve the terminal flush even when the caller filled the boundary queue.
		try { await this.flushTurn(); }
		finally { this.cancel(); }
	}

	cancel() {
		this.reject?.(new DOMException("Recognition cancelled", "AbortError"));
		this.worker?.terminate();
		this.worker = undefined;
	}
}
