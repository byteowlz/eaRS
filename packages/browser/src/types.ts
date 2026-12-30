/** The remote server and local engines have separate language sets. */
export type MoonshineLanguage = "en" | "de";
export type EarsLanguage = MoonshineLanguage | "es";
export const TINYASR_LANGUAGES = Object.freeze(["de", "en", "fr", "es", "it", "pt", "ru", "uk"] as const);
export type TinyAsrLanguage = typeof TINYASR_LANGUAGES[number];
export type RecognitionLanguage = EarsLanguage | TinyAsrLanguage;
export type RecognitionProvider = "moonshine" | "ears" | "tinyasr";
export type RecognitionState =
	| "idle"
	| "preparing"
	| "ready"
	| "finishing"
	| "error";
/** Bounds of one feed() block on the caller's monotonic capture clock (ms). */
export type CaptureSpanV1 = { version: 1; startMs: number; endMs: number };
export type CaptureProvenanceV1 = CaptureSpanV1 & {
	/** A line/segment may contain a word that started earlier than the client heard it. */
	granularity: "word" | "line" | "segment";
};
export type RecognitionEvent =
	| { type: "state"; state: RecognitionState }
	| { type: "progress"; loaded: number; total?: number; file: string }
	| { type: "preview"; id: string; text: string; capture?: CaptureProvenanceV1 }
	| { type: "completed"; id: string; text: string; capture?: CaptureProvenanceV1 }
	/** Append-only provider evidence with a verified interval, not a second completion. */
	| { type: "word"; id: string; text: string; capture: CaptureProvenanceV1 }
	| { type: "speech"; active: boolean }
	/** Null means no transcript was accepted. Score always comes from TinyLID. */
	| { type: "language"; language: TinyAsrLanguage | null; score: number; recovery?: "agreement" | "stability" | "consensus"; correction?: true }
	| { type: "error"; message: string };

export type RecognitionOptions = {
	/** Format of every feed() call: mono normalized Float32 PCM. */
	sampleRate: number;
} & (
	| {
			provider: "moonshine";
			language: MoonshineLanguage;
			runtimeBaseUrl: string;
			modelBaseUrl?: string;
			/** Select the matching native streaming architecture. Defaults to tiny. */
			modelSize?: "tiny" | "small";
			adaptiveGain?: boolean;
		}
	| {
			provider: "moonshine";
			language: "auto";
			runtimeBaseUrl: string;
			tinyLidBaseUrl: string;
			modelBaseUrls?: Record<MoonshineLanguage, string>;
			/** Two Tiny models share one worker. Small is explicit-language only. */
			modelSize?: "tiny";
			/** Defaults to English only. Pass false for neither, true for both. */
			adaptiveGain?: boolean | MoonshineLanguage;
			/** Recheck uncertain speech at the boundary with both Tiny models. */
			recoverUncertain?: boolean;
			/** Recheck a streaming decision on the full turn before committing. Off by default. */
			verifyLanguage?: boolean;
		}
	| {
			provider: "tinyasr";
			runtimeBaseUrl: string;
			language: TinyAsrLanguage;
			languages?: never;
		}
	| {
			provider: "tinyasr";
			runtimeBaseUrl: string;
			language: "auto";
			/** Narrow detection to these languages. Defaults to German and English. */
			languages?: readonly TinyAsrLanguage[];
		}
	| {
			provider: "ears";
			language: EarsLanguage;
			url: string;
			connectTimeoutMs?: number;
			finishTimeoutMs?: number;
	  }
);

/** Internal inference seam; callers supply audio, not a microphone. */
export interface RecognitionAdapter {
	/** Lazy local engines may still be fetching their selected language pack. */
	readonly drainTimeoutMs?: number;
	prepare(): Promise<void>;
	feed(audio: Float32Array): void;
	endUtterance?(): Promise<void>;
	finish(): Promise<void>;
	cancel(): void;
}
/** Provider times are seconds into the PCM stream, not result-delivery time. */
export type ProviderInterval = {
	start: number;
	end: number;
	granularity: CaptureProvenanceV1["granularity"];
};
type TranscriptType = "preview" | "completed" | "word";
type ProviderTranscript = { [K in TranscriptType]: {
	type: K;
	id: string;
	text: string;
	interval?: ProviderInterval;
	words?: { text: string; interval?: ProviderInterval }[];
} }[TranscriptType];
export type ProviderEvent = Exclude<RecognitionEvent, { type: TranscriptType }> | ProviderTranscript;
export type Emit = (event: ProviderEvent) => void;
