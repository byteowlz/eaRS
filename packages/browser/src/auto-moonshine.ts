import { PcmResampler } from "./audio";
import { guardFinalRepetition } from "./final-repetition";
import { AdaptiveGain } from "./gain";
import { decodeTrial, recoverTurn } from "./recovery";
import {
	listen, loadModel, loadMoonshineHost, MOONSHINE_MODEL_BASES,
	type MoonshineHost, type MoonshineHostLoader,
} from "./moonshine";
import { TinyLid, type LanguageDetector } from "./tinylid";
import type { Emit, MoonshineLanguage, ProviderEvent, RecognitionAdapter, RecognitionOptions } from "./types";

type Options = Extract<RecognitionOptions, { provider: "moonshine"; language: "auto" }>;
const RATE = 16000;
const FRAME = 512; // Silero frame, 32 ms
const STEP = 25 * FRAME; // Ask for a prediction every 800 ms.
const LAST_PREFIX = 7 * STEP;
// Stop at the last complete probe below the 30 s detector limit. Leave
// room for the fractional resampler tail on an explicit boundary.
const LIMIT = 37 * STEP;
const QUEUE_LIMIT = 5 * RATE;
const RECHECK_LIMIT = 15 * RATE;
type Completion = Extract<ProviderEvent, { type: "completed" }>;
type RoutedStream = {
	id: string;
	language: MoonshineLanguage;
	prefixLength: number;
	committed: boolean;
	stopping: boolean;
	pending?: Completion[];
};

/** One serial audio queue. The detector sees raw PCM, only the selected
 * decoder sees gain-adjusted audio. Stream IDs, clocks and gain reset per turn. */
export class AutoMoonshineAdapter implements RecognitionAdapter {
	private readonly resampler: PcmResampler;
	private readonly detector: LanguageDetector;
	private host?: MoonshineHost;
	private closed = false;
	private queue = Promise.resolve();
	private pending = 0;
	private frame = new Float32Array(FRAME);
	private filled = 0;
	private prefix = new Float32Array(LIMIT + FRAME);
	private length = 0;
	private start = 0;
	private previous?: MoonshineLanguage;
	private voiced = 0;
	private quiet = 0;
	private stream?: RoutedStream;
	private gain?: AdaptiveGain;

	constructor(
		private options: Options,
		private emit: Emit,
		private loadHost: MoonshineHostLoader = loadMoonshineHost,
		createDetector: (url: string) => LanguageDetector = url => new TinyLid(url),
	) {
		this.resampler = new PcmResampler(options.sampleRate, RATE);
		this.detector = createDetector(options.tinyLidBaseUrl);
	}

	private check() {
		if (this.closed) throw new Error("Recognition cancelled");
	}

	async prepare() {
		const host = await this.loadHost(this.options.runtimeBaseUrl);
		if (this.closed) { host.close(); this.check(); }
		this.host = host;
		if (!host.closeStream) throw new Error("Moonshine runtime cannot retire routed streams");
		host.onProgress = (id, loaded, total, file) => {
			if (!this.closed) this.emit({ type: "progress", loaded, total, file: id + "/" + file });
		};
		// Prepare before capture. Never select a model by sending a sample to a server.
		await this.detector.prepare();
		for (const language of ["de", "en"] as const) {
			this.check();
			// TinyLID gates speech and Silero ends each turn. A second VAD
			// inside Moonshine can split or discard already accepted speech.
			const base = (this.options.modelBaseUrls ?? MOONSHINE_MODEL_BASES)[language];
			await loadModel(host, language, base, {
				options: { vad_threshold: "0", vad_max_segment_duration: "30" },
			});
		}
		this.check();
	}

	private enqueue(work: () => Promise<void>) {
		const item = this.queue.then(async () => { this.check(); await work(); this.check(); });
		this.queue = item.catch(error => {
			if (!this.closed) {
				this.cancel();
				this.emit({ type: "error", message: error instanceof Error ? error.message : String(error) });
			}
		});
		return item;
	}

	feed(audio: Float32Array) {
		this.check();
		if (this.pending + audio.length * RATE / this.options.sampleRate > QUEUE_LIMIT)
			throw new Error("Automatic recognition is falling behind");
		const samples = this.resampler.feed(audio);
		for (let i = 0; i < samples.length;) {
			const n = Math.min(FRAME - this.filled, samples.length - i);
			this.frame.set(samples.subarray(i, i + n), this.filled);
			this.filled += n;
			i += n;
			if (this.filled === FRAME) {
				const frame = this.frame;
				this.frame = new Float32Array(FRAME);
				this.filled = 0;
				this.pending += FRAME;
				void this.enqueue(async () => {
					try { await this.process(frame); } finally { this.pending -= FRAME; }
				});
			}
		}
	}

	private async process(frame: Float32Array) {
		const p = await this.detector.vad(frame);
		this.check();
		if (p >= 0.5) {
			this.voiced++;
			this.quiet = 0;
		} else if (p < 0.35) {
			this.quiet++;
		}
		await this.accept(frame);
		// Keep short hesitations inside one utterance. Do not start a timer
		// from noise or manufacture an end while no speech has been observed.
		if ((this.voiced >= 4 || this.stream) && this.quiet >= 25)
			await this.endTurn();
	}

	private async accept(samples: Float32Array) {
		if (this.stream) {
			// Keep the raw signal for TinyLID before gain or worker transfer.
			if (this.options.verifyLanguage && this.length + samples.length <= RECHECK_LIMIT)
				this.prefix.set(samples, this.length);
			this.length += samples.length;
			this.send(samples);
			return;
		}
		this.prefix.set(samples, this.length);
		this.length += samples.length;
		if (this.length <= LAST_PREFIX && this.length % STEP === 0)
			await this.choose(false);
		if (!this.stream && this.length === LAST_PREFIX && !this.voiced) {
			// Bound leading silence while keeping pre-roll and the capture clock.
			this.prefix.copyWithin(0, this.length - STEP, this.length);
			this.start += this.length - STEP;
			this.length = STEP;
		}
		if (!this.stream && this.length >= LIMIT) await this.endTurn();
	}

	private send(pcm: Float32Array) {
		this.check();
		const host = this.host!;
		if (host.queuedSeconds(this.stream!.id) > 5)
			throw new Error("Moonshine is falling behind on routed speech");
		this.gain?.apply(pcm);
		host.addAudio(this.stream!.id, pcm, RATE);
	}

	private async choose(final: boolean) {
		const audio = this.prefix.slice(0, this.length);
		const { language, score } = await this.detector.detect(audio);
		this.check();
		// Isolated weak guesses can turn a German opening into English. Only
		// commit early on a strong score or two consecutive qualifying probes.
		const candidate = language && score >= 0.5 ? language : undefined;
		const stable = candidate && candidate === this.previous;
		this.previous = candidate;
		if (!candidate || !(final || score >= 0.8 || stable)) {
			// Limit the worst-case cost of the extra passes. A detector label
			// alone cannot admit silence, a very short sound or a long backlog.
			if (final && this.options.recoverUncertain !== false && language &&
				score >= 0.05 && this.voiced >= 8 && audio.length >= 2 * STEP &&
				audio.length <= RECHECK_LIMIT) {
				const result = await recoverTurn(this.host!, audio, this.start, language,
					this.options.adaptiveGain ?? "en", () => this.check());
				this.check();
				if (result) {
					this.emit({ type: "language", language, score, recovery: result.recovery });
					this.check();
					this.emit(result.line);
					return;
				}
			}
			if (final && (language || this.voiced))
				this.emit({ type: "language", language: null, score });
			return;
		}
		const host = this.host!;
		const id = "turn-" + this.start;
		this.emit({ type: "language", language, score });
		this.check();
		await host.createStream(candidate, id, { updateInterval: 0.3 });
		this.check();
		const stream: RoutedStream = {
			id, language: candidate, prefixLength: this.length, committed: false, stopping: false,
		};
		this.stream = stream;
		listen(host, id, guardFinalRepetition(event => {
			if (this.closed || this.stream !== stream) return;
			if (event.type === "completed") {
				if (stream.pending) { stream.pending.push(event); return; }
				stream.committed = true;
			}
			this.emit(event);
		}, () => stream.stopping), this.start / RATE, id + ":");
		await host.start(id);
		this.check();
		const gain = this.options.adaptiveGain ?? "en";
		if (gain === true || gain === candidate) this.gain = new AdaptiveGain();
		this.send(audio);
		// A late choice can replay >5 seconds in one go. Let the host ingest
		// that intentional burst before applying the normal live queue limit.
		const deadline = performance.now() + 5000;
		while (host.queuedSeconds(id) > 5) {
			this.check();
			if (performance.now() > deadline) throw new Error("Moonshine replay stalled");
			await new Promise(resolve => setTimeout(resolve, 10));
		}
	}

	private async verifyFinal(stream: RoutedStream, original: Completion) {
		const audio = this.prefix.slice(0, this.length);
		const { language, score } = await this.detector.detect(audio);
		this.check();
		if (!language || language === stream.language || score < 0.8) return original;
		const replacement = await decodeTrial(this.host!, audio, this.start, language,
			this.options.adaptiveGain ?? "en", () => this.check());
		this.check();
		if (!replacement) return original;
		this.emit({ type: "language", language, score, correction: true });
		// Replace the draft under its original ID, using only the new decoder's clocks.
		return { ...replacement, id: original.id };
	}

	private async stopStream(stream: RoutedStream) {
		// Only a single uncommitted line is replaceable. Skip a redundant
		// prediction when the first decision already used the entire turn.
		if (this.options.verifyLanguage && !stream.committed &&
			this.length > stream.prefixLength && this.length <= RECHECK_LIMIT)
			stream.pending = [];
		stream.stopping = true;
		await this.host!.stop(stream.id);
		this.check();
		this.stream = undefined;
		await this.host!.closeStream!(stream.id);
		this.check();
		if (!stream.pending) return;
		if (stream.pending.length === 1)
			stream.pending[0] = await this.verifyFinal(stream, stream.pending[0]);
		for (const line of stream.pending) {
			this.check();
			this.emit(line);
		}
	}

	private async endTurn() {
		if (!this.length) return;
		if (!this.stream) await this.choose(true);
		this.check();
		if (this.stream) await this.stopStream(this.stream);
		this.check();
		if (this.options.verifyLanguage) this.prefix.fill(0, 0, this.length);
		this.previous = undefined;
		this.gain = undefined;
		this.start += this.length;
		this.length = this.voiced = this.quiet = 0;
		await this.detector.reset();
	}

	endUtterance() {
		this.check();
		const tail = this.resampler.finish();
		const partial = new Float32Array(this.filled + tail.length);
		partial.set(this.frame.subarray(0, this.filled));
		partial.set(tail, this.filled);
		this.filled = 0;
		return this.enqueue(async () => {
			if (partial.length) await this.accept(partial);
			await this.endTurn();
		});
	}

	async finish() {
		await this.endUtterance();
		this.cancel();
	}

	cancel() {
		if (this.closed) return;
		this.closed = true;
		this.detector.close();
		this.host?.close();
		this.prefix = new Float32Array();
	}
}
