import { AutoMoonshineAdapter } from "./auto-moonshine";
import type { LanguageDetector } from "./tinylid";
import { TinyAsrAdapter, validateTinyAsr } from "./tinyasr";
import { TINYASR_LANGUAGES } from "./types";
import { CaptureClock } from "./capture-clock";
import { EarsAdapter, type SocketFactory } from "./ears";
import { MoonshineAdapter, type MoonshineHostLoader } from "./moonshine";
import type {
	CaptureSpanV1,
	ProviderEvent,
	RecognitionAdapter,
	RecognitionEvent,
	RecognitionOptions,
	RecognitionState,
} from "./types";

export { TINYASR_LANGUAGES };
export { TINYASR_AUTO_LANGUAGES, TINYASR_PACKS } from "./tinyasr-catalog";
export type {
	EarsLanguage,
	TinyAsrLanguage,
	CaptureProvenanceV1,
	CaptureSpanV1,
	RecognitionEvent,
	RecognitionLanguage,
	RecognitionOptions,
	RecognitionProvider,
	RecognitionState,
} from "./types";
export { MOONSHINE_MODEL_BASES, MOONSHINE_SMALL_MODEL_BASES } from "./moonshine";

function validateOptions(options: RecognitionOptions) {
	const languages: Record<string, readonly string[]> = {
		moonshine: ["en", "de", "auto"],
		ears: ["en", "de", "es"],
		tinyasr: [...TINYASR_LANGUAGES, "auto"],
	};
	if (!Object.hasOwn(languages, options.provider) || !languages[options.provider].includes(options.language))
		throw new Error("Unsupported recognition provider or language");
	if (options.provider === "tinyasr") validateTinyAsr(options);
	if (
		options.provider === "moonshine" &&
		options.modelSize !== undefined &&
		!["tiny", "small"].includes(options.modelSize)
	) throw new Error("Unsupported Moonshine model size");
	if (options.provider === "moonshine" && options.adaptiveGain !== undefined &&
		typeof options.adaptiveGain !== "boolean" &&
		!(options.language === "auto" && ["de", "en"].includes(options.adaptiveGain)))
		throw new Error("Unsupported adaptive gain setting");
	if (options.provider === "moonshine" && options.language === "auto") {
		if (options.verifyLanguage !== undefined && typeof options.verifyLanguage !== "boolean")
			throw new Error("verifyLanguage must be a boolean");
		if (!options.tinyLidBaseUrl || (options.modelSize && options.modelSize !== "tiny") ||
			"modelBaseUrl" in options)
			throw new Error("Auto routing requires TinyLID and two Tiny model directories");
		const urls = options.modelBaseUrls;
		if (urls && (!urls.de || !urls.en ||
			new URL("encoder.ort", urls.de).href === new URL("encoder.ort", urls.en).href))
			throw new Error("Auto routing requires distinct German and English models");
	}
	if (
		!Number.isFinite(options.sampleRate) ||
		options.sampleRate < 8000 ||
		options.sampleRate > 96000
	) throw new Error("PCM sample rate must be between 8000 and 96000 Hz");
}

/** No microphone, UI, command execution, gateway or implicit provider fallback. */
export class Recognizer {
	private adapter?: RecognitionAdapter;
	private captureClock?: CaptureClock;
	private generation = 0;
	private state: RecognitionState = "idle";
	private completed = new Set<string>();
	private listeners = new Set<(event: RecognitionEvent) => void>();
	private cancelPending?: (error?: Error) => void;
	private finishPromise?: Promise<void>;
	constructor(
		private dependencies: {
			socketFactory?: SocketFactory;
			loadMoonshineHost?: MoonshineHostLoader;
			createDetector?: (baseUrl: string) => LanguageDetector;
		} = {},
	) {}
	subscribe(listener: (event: RecognitionEvent) => void): () => void {
		this.listeners.add(listener);
		return () => {
			this.listeners.delete(listener);
		};
	}
	private emit(event: RecognitionEvent) {
		for (const listener of this.listeners) listener(event);
	}
	private setState(state: RecognitionState) {
		this.state = state;
		this.emit({ type: "state", state });
	}
	private fail(error: unknown) {
		const message = error instanceof Error ? error.message : String(error);
		this.cancelPending?.(new Error(message));
		this.adapter?.cancel();
		this.setState("error");
		this.emit({ type: "error", message });
	}
	private async run(
		work: Promise<void>,
		generation: number,
		timeoutMs: number,
	) {
		let timer: ReturnType<typeof setTimeout> | undefined;
		const cancelled = new Promise<never>((_resolve, reject) => {
			this.cancelPending = error =>
				reject(error ?? new DOMException("Recognition cancelled", "AbortError"));
			timer = setTimeout(
				() => reject(new Error("Recognition operation timed out")),
				timeoutMs,
			);
		});
		try {
			await Promise.race([work, cancelled]);
		} finally {
			clearTimeout(timer);
			if (generation === this.generation) this.cancelPending = undefined;
		}
		if (generation !== this.generation)
			throw new DOMException("Recognition cancelled", "AbortError");
	}
	async prepare(options: RecognitionOptions) {
		this.cancel();
		validateOptions(options);
		const generation = this.generation;
		this.completed.clear();
		this.finishPromise = undefined;
		const captureClock = new CaptureClock(options.sampleRate);
		this.captureClock = captureClock;
		const receive = (event: ProviderEvent) => {
			if (
				generation !== this.generation ||
				this.state === "error" ||
				this.state === "idle"
			)
				return;
			if (event.type === "error") {
				this.fail(new Error(event.message));
				return;
			}
			if (event.type === "completed" || event.type === "preview" || event.type === "word") {
				this.receiveTranscript(event, generation, captureClock);
			} else this.emit(event);
		};
		this.setState("preparing");
		// A synchronous state listener may cancel or start another preparation.
		if (generation !== this.generation) throw new DOMException("Recognition cancelled", "AbortError");
		if (options.provider === "ears") {
			this.adapter = new EarsAdapter(options, receive, this.dependencies.socketFactory);
		} else if (options.provider === "tinyasr") {
			this.adapter = new TinyAsrAdapter(options, receive);
		} else if (options.language === "auto") {
			this.adapter = new AutoMoonshineAdapter(
				options, receive, this.dependencies.loadMoonshineHost, this.dependencies.createDetector,
			);
		} else {
			this.adapter = new MoonshineAdapter(options, receive, this.dependencies.loadMoonshineHost);
		}
		try {
			await this.run(this.adapter.prepare(), generation, 180000);
			if ((this.state as RecognitionState) === "error")
				throw new Error("Recognition preparation failed");
			this.setState("ready");
		} catch (error) {
			if (
				generation === this.generation &&
				(this.state as RecognitionState) !== "error"
			)
				this.fail(error);
			throw error;
		}
	}
	private receiveTranscript(
		event: Extract<ProviderEvent, { id: string }>,
		generation: number,
		clock: CaptureClock,
	) {
		// Scope IDs and the capture map to this preparation, even when a provider reuses IDs.
		const id = `${generation}:${event.id}`;
		const capture = clock.lookup(event.interval);
		if (event.type === "word") {
			if (capture) this.emit({ type: "word", id, text: event.text, capture });
			return;
		}
		if (this.completed.has(id)) return;
		if (event.type === "completed") {
			this.completed.add(id);
			for (const [i, word] of (event.words ?? []).entries()) {
				const wordCapture = clock.lookup(word.interval);
				if (generation !== this.generation) return;
				if (wordCapture && word.text.trim()) this.emit({ type: "word", id: `${id}:word:${i}`, text: word.text, capture: wordCapture });
			}
		}
		if (generation === this.generation) this.emit({ type: event.type, id, text: event.text, ...(capture ? { capture } : {}) });
	}
	feed(audio: Float32Array, capture?: CaptureSpanV1) {
		if (this.state !== "ready")
			throw new Error("Recognition is not ready for audio");
		try {
			if (
				!(audio instanceof Float32Array) ||
				audio.some((sample) => !Number.isFinite(sample) || Math.abs(sample) > 1)
			) {
				throw new Error("Audio must be mono normalized finite Float32 PCM");
			}
			this.captureClock?.append(audio.length, capture);
			this.adapter?.feed(audio);
		} catch (error) {
			this.fail(error);
			throw error;
		}
	}
	/** Flush an automatic Moonshine or TinyASR turn, keeping the models resident. */
	endUtterance(): Promise<void> {
		if (this.state !== "ready" || !this.adapter?.endUtterance)
			return Promise.reject(new Error("endUtterance requires ready automatic recognition"));
		return this.adapter.endUtterance();
	}
	finish(): Promise<void> {
		if (this.finishPromise) return this.finishPromise;
		if (this.state !== "ready" || !this.adapter)
			return Promise.reject(new Error("Recognition is not ready to finish"));
		const generation = this.generation;
		this.setState("finishing");
		if (generation !== this.generation)
			return Promise.reject(new DOMException("Recognition cancelled", "AbortError"));
		this.finishPromise = this.run(this.adapter.finish(), generation, this.adapter.drainTimeoutMs ?? 20000)
			.then(() => {
				this.setState("idle");
			})
			.catch((error) => {
				if (
					generation === this.generation &&
					(this.state as RecognitionState) !== "error"
				)
					this.fail(error);
				throw error;
			});
		return this.finishPromise;
	}
	cancel() {
		this.generation++;
		this.cancelPending?.();
		this.cancelPending = undefined;
		this.adapter?.cancel();
		this.adapter = undefined;
		this.captureClock = undefined;
		this.finishPromise = undefined;
		this.setState("idle");
	}
	dispose() {
		this.cancel();
		this.listeners.clear();
	}
}
