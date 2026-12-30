import type { CaptureProvenanceV1, CaptureSpanV1, ProviderInterval } from "./types";

// Coalesce contiguous, clocked PCM. Keep a bounded history for callers that
// omit playback intervals from the provider stream or mix timed/untimed feeds.
const MAX_SPANS = 512;
const SAMPLE_EPSILON = 0.001;
type Span = { first: number; last: number; startMs: number; endMs: number };

export class CaptureClock {
	private sent = 0;
	private spans: Span[] = [];
	constructor(private readonly sampleRate: number) {}

	append(samples: number, clock?: CaptureSpanV1) {
		if (samples === 0) return;
		const first = this.sent;
		this.sent += samples;
		if (!this.valid(samples, clock)) return;
		const { startMs, endMs } = clock;
		const previous = this.spans.at(-1);
		if (previous && startMs < previous.endMs - 0.001) return;
		if (previous && this.contiguous(previous, first, startMs, endMs)) {
			previous.last = this.sent;
			previous.endMs = endMs;
			return;
		}
		this.spans.push({ first, last: this.sent, startMs, endMs });
		if (this.spans.length > MAX_SPANS) this.spans.shift();
	}

	lookup(interval?: ProviderInterval): CaptureProvenanceV1 | undefined {
		if (!interval) return;
		const start = interval.start * this.sampleRate;
		const end = interval.end * this.sampleRate;
		if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return;
		// Ranges spanning an omitted or unclocked capture block are deliberately
		// not evidence. Do not extrapolate or substitute the reception time.
		for (let i = this.spans.length - 1; i >= 0; i--) {
			const span = this.spans[i];
			if (start + SAMPLE_EPSILON < span.first) continue;
			if (end > span.last + SAMPLE_EPSILON) return;
			const at = (sample: number) => span.startMs +
				(Math.min(span.last, Math.max(span.first, sample)) - span.first) *
				(span.endMs - span.startMs) / (span.last - span.first);
			const startMs = at(start), endMs = at(end);
			if (endMs > startMs) return { version: 1, startMs, endMs, granularity: interval.granularity };
			return;
		}
	}

	private contiguous(previous: Span, first: number, startMs: number, endMs: number) {
		const nominalMs = (this.sent - previous.first) * 1000 / this.sampleRate;
		const beforeMs = (first - previous.first) * 1000 / this.sampleRate;
		return previous.last === first && Math.abs(startMs - previous.endMs) <= 0.001 &&
			Math.abs(startMs - previous.startMs - beforeMs) <= 0.001 &&
			Math.abs(endMs - previous.startMs - nominalMs) <= 0.001;
	}

	private valid(samples: number, clock?: CaptureSpanV1): clock is CaptureSpanV1 {
		if (clock?.version !== 1 || !Number.isFinite(clock.startMs) || !Number.isFinite(clock.endMs)) return false;
		const duration = samples * 1000 / this.sampleRate;
		const actual = clock.endMs - clock.startMs;
		return clock.startMs >= 0 && actual > 0 && Math.abs(actual - duration) <= Math.max(0.25, duration * 0.001);
	}
}

export function providerInterval(start: unknown, end: unknown, granularity: ProviderInterval["granularity"]): ProviderInterval | undefined {
	if (typeof start !== "number" || typeof end !== "number" || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start) return;
	return { start, end, granularity };
}
