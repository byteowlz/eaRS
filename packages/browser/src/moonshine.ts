import { AdaptiveGain } from "./gain";
import { PcmResampler } from "./audio";
import { providerInterval } from "./capture-clock";
import type { Emit, MoonshineLanguage, RecognitionAdapter, RecognitionOptions } from "./types";

type MoonshineOptions = Extract<RecognitionOptions, { provider: "moonshine"; language: MoonshineLanguage }>;
type Line = {
	id: string;
	text: string;
	isComplete: boolean;
	startTime?: number;
	duration?: number;
	words?: { text: string; start: number; end: number }[];
};

function lineInterval(line: Line) {
	if (typeof line.startTime !== "number" || typeof line.duration !== "number") return;
	return providerInterval(line.startTime, line.startTime + line.duration, "line");
}
type Listener = {
	onLineStarted(event: { line: Line }): void;
	onLineTextChanged(event: { line: Line }): void;
	onLineCompleted(event: { line: Line }): void;
	onError(event: { error: Error }): void;
};
/** Narrow structural view of the pinned upstream host, not a second worker protocol. */
export interface MoonshineHost {
	onProgress?: (
		id: string,
		loaded: number,
		total: number | undefined,
		file: string,
	) => void;
	loadTranscriber(config: {
		transcriberId: string;
		modelArch: number;
		options?: Record<string, string>;
		source: { kind: "urls"; files: Record<string, string> };
	}): Promise<void>;
	createStream(
		transcriberId: string,
		streamId: string,
		options: { updateInterval: number },
	): Promise<void>;
	setListener(streamId: string, listener: Listener): void;
	start(streamId: string): Promise<void>;
	addAudio(streamId: string, audio: Float32Array, sampleRate: number): void;
	queuedSeconds(streamId: string): number;
	stop(streamId: string): Promise<void>;
	closeStream?(streamId: string): Promise<void>;
	close(): void;
}
export type MoonshineHostLoader = (base: string) => Promise<MoonshineHost>;

const MODEL_FILES = [
	"adapter.ort",
	"cross_kv.ort",
	"decoder_kv.ort",
	"encoder.ort",
	"frontend.model.ort",
	"frontend.weights.ort",
	"streaming_config.json",
	"tokenizer.bin",
];
export const MOONSHINE_MODEL_BASES = {
	en: "https://download.moonshine.ai/model/tiny-streaming-en/quantized_26_08_21/",
	de: "https://download.moonshine.ai/model/tiny-streaming-de/quantized_26_08_24/",
} as const;

export const MOONSHINE_SMALL_MODEL_BASES = {
	en: "https://download.moonshine.ai/model/small-streaming-en/quantized_26_08_21/",
	de: "https://download.moonshine.ai/model/small-streaming-de/quantized_26_08_24/",
} as const;

export async function loadMoonshineHost(
	runtimeBaseUrl: string,
): Promise<MoonshineHost> {
	if (
		!globalThis.isSecureContext ||
		!globalThis.crossOriginIsolated ||
		typeof Worker === "undefined"
	) {
		throw new Error(
			"Local speech requires HTTPS and cross-origin isolation (COOP/COEP). No audio was sent to a server.",
		);
	}
	const base = new URL(runtimeBaseUrl, location.href);
	if (base.origin !== location.origin)
		throw new Error(
			"Moonshine runtime assets must be hosted on the application origin",
		);
	const moduleUrl = new URL("stt-worker-host.js", base).href;
	// Preserve the upstream module tree: its worker/pthread paths use import.meta.url.
	const module = await import(/* @vite-ignore */ moduleUrl);
	return new module.SttWorkerHost(base.href) as MoonshineHost;
}

export function loadModel(
	host: MoonshineHost,
	id: string,
	base: string,
	config: { small?: boolean; options?: Record<string, string> } = {},
) {
	const files = Object.fromEntries(
		MODEL_FILES.map(file => [file, new URL(file, base).href]),
	);
	return host.loadTranscriber({
		transcriberId: id,
		modelArch: config.small ? 4 : 2,
		...(config.options && { options: config.options }),
		source: { kind: "urls", files },
	});
}

export function listen(host: MoonshineHost, streamId: string, emit: Emit, offset = 0, prefix = "") {
	const interval = (line: Line) => {
		const value = lineInterval(line);
		return value && { ...value, start: value.start + offset, end: value.end + offset };
	};
	const preview = ({ line }: { line: Line }) => {
		if (!line.isComplete)
			emit({ type: "preview", id: prefix + line.id, text: line.text, interval: interval(line) });
	};
	host.setListener(streamId, {
		onLineStarted: preview,
		onLineTextChanged: preview,
		onLineCompleted: ({ line }) => emit({
			type: "completed", id: prefix + line.id, text: line.text, interval: interval(line),
			words: line.words?.map(({ text, start, end }) => ({
				text, interval: providerInterval(start + offset, end + offset, "word"),
			})),
		}),
		onError: ({ error }) => emit({ type: "error", message: error.message }),
	});
}

export class MoonshineAdapter implements RecognitionAdapter {
	private host?: MoonshineHost;
	private closed = false;
	private readonly gain?: AdaptiveGain;
	private readonly resampler: PcmResampler;
	constructor(
		private options: MoonshineOptions,
		private emit: Emit,
		private loadHost: MoonshineHostLoader = loadMoonshineHost,
	) {
		if (options.adaptiveGain) this.gain = new AdaptiveGain();
		this.resampler = new PcmResampler(options.sampleRate, 16000);
	}
	private assertOpen() {
		if (this.closed) throw new Error("Recognition cancelled");
	}
	async prepare() {
		const host = await this.loadHost(this.options.runtimeBaseUrl);
		if (this.closed) {
			host.close();
			this.assertOpen();
		}
		this.host = host;
		host.onProgress = (_id, loaded, total, file) =>
			this.emit({ type: "progress", loaded, total, file });
		const small = this.options.modelSize === "small";
		const base = this.options.modelBaseUrl ??
			(small ? MOONSHINE_SMALL_MODEL_BASES : MOONSHINE_MODEL_BASES)[this.options.language];
		await loadModel(host, "ears", base, { small });
		this.assertOpen();
		await host.createStream("ears", "audio", { updateInterval: 0.3 });
		this.assertOpen();
		listen(host, "audio", event => { if (!this.closed) this.emit(event); });
		await host.start("audio");
		this.assertOpen();
	}
	feed(audio: Float32Array) {
		this.assertOpen();
		if (!this.host) throw new Error("Moonshine is not ready");
		if (this.host.queuedSeconds("audio") > 5)
			throw new Error(
				"Local recognition is falling behind; stopped rather than dropping audio",
			);
		const samples = this.resampler.feed(audio);
		this.gain?.apply(samples);
		if (samples.length) this.host.addAudio("audio", samples, 16000);
	}
	async finish() {
		this.assertOpen();
		const host = this.host;
		if (!host) throw new Error("Moonshine is not ready");
		const tail = this.resampler.finish();
		this.gain?.apply(tail);
		if (tail.length) host.addAudio("audio", tail, 16000);
		// Upstream stop forces a final pass and line completion before its RPC ack.
		await host.stop("audio");
		this.cancel();
	}
	cancel() {
		this.closed = true;
		this.host?.close();
	}
}
