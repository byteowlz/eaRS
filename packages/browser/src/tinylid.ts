import type { MoonshineLanguage } from "./types";

export type Prediction = { language: MoonshineLanguage | null; score: number };
export interface LanguageDetector {
	prepare(): Promise<void>;
	vad(samples: Float32Array): Promise<number>;
	detect(samples: Float32Array): Promise<Prediction>;
	reset(): Promise<void>;
	close(): void;
}

export class TinyLid implements LanguageDetector {
	private worker?: Worker;
	private reject?: (err: Error) => void;

	constructor(private readonly baseUrl: string) {}

	prepare() {
		const base = new URL(this.baseUrl, location.href);
		if (base.origin !== location.origin || !base.pathname.endsWith("/"))
			throw new Error("TinyLID needs a same-origin directory URL with a trailing slash");
		this.worker = new Worker(new URL("tinylid-worker.js", base), { type: "module" });
		return this.call<void>("init");
	}

	private call<T>(type: string, samples?: Float32Array) {
		return new Promise<T>((resolve, reject) => {
			const worker = this.worker;
			if (!worker || this.reject) throw new Error("TinyLID worker is unavailable");
			const timer = setTimeout(() => fail(new Error("TinyLID worker timed out")), type === "init" ? 60000 : 10000);
			const clear = () => {
				clearTimeout(timer);
				this.reject = undefined;
				worker.onerror = worker.onmessage = worker.onmessageerror = null;
			};
			const fail = (error: Error) => { clear(); reject(error); };
			this.reject = fail;
			worker.onerror = e => fail(new Error(e.message || "TinyLID worker failed"));
			worker.onmessageerror = () => fail(new Error("Invalid TinyLID response"));
			worker.onmessage = ({ data }) => {
				if (data.error) return fail(new Error(data.error));
				clear();
				resolve(data.result);
			};
			try {
				worker.postMessage({ type, samples });
			} catch (error) {
				fail(error instanceof Error ? error : new Error(String(error)));
			}
		});
	}

	vad(samples: Float32Array) { return this.call<number>("vad", samples); }
	detect(samples: Float32Array) { return this.call<Prediction>("detect", samples); }
	reset() { return this.call<void>("reset"); }
	close() {
		this.reject?.(new Error("TinyLID cancelled"));
		this.worker?.terminate();
		this.worker = undefined;
	}
}
