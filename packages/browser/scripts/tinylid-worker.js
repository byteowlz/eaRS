// Same-origin module worker. The application supplies the compiled module and
// the two data files. Only static assets are fetched, never speech.
const assets = {
	"tinylid.bin": "fd4535843d26625a3267b5ca269e145007c62188da718672930bb409653e64bc",
	"silero_vad.onnx": "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
};

async function load(file) {
	const url = new URL(file, import.meta.url);
	const response = await fetch(url, { mode: "same-origin", redirect: "error" });
	if (!response.ok) throw new Error(`Cannot load ${file} (${response.status})`);
	const bytes = await response.arrayBuffer();
	if (assets[file]) {
		const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
		const hex = Array.from(hash, b => b.toString(16).padStart(2, "0")).join("");
		if (hex !== assets[file]) throw new Error(`Wrong TinyLID asset: ${file}`);
	}
	return bytes;
}

let api, handle, pcm, score;
async function init() {
	const [code, model, vad] = await Promise.all(
		["tinylid.wasm", "tinylid.bin", "silero_vad.onnx"].map(load),
	);
	const { instance } = await WebAssembly.instantiate(code, {});
	api = instance.exports;
	const put = bytes => {
		const ptr = api.tinylid_alloc(bytes.byteLength);
		if (!ptr) throw new Error("Cannot allocate TinyLID assets");
		new Uint8Array(api.memory.buffer, ptr, bytes.byteLength).set(new Uint8Array(bytes));
		return ptr;
	};
	const m = put(model), v = put(vad);
	handle = api.tinylid_load(m, model.byteLength, v, vad.byteLength);
	api.tinylid_dealloc(m, model.byteLength);
	api.tinylid_dealloc(v, vad.byteLength);
	if (!handle) throw new Error("TinyLID failed to load");
	pcm = api.tinylid_alloc(30 * 16000 * 4);
	score = api.tinylid_alloc(4);
	if (!pcm || !score) throw new Error("Cannot allocate TinyLID audio");
}

function infer(type, samples) {
	if (type === "reset") {
		api.tinylid_reset_vad(handle);
		return;
	}
	if (!(samples instanceof Float32Array) || !samples.length || samples.length > 480000)
		throw new Error("Invalid TinyLID audio length");
	new Float32Array(api.memory.buffer, pcm, samples.length).set(samples);
	if (type === "vad" && samples.length === 512) {
		const p = api.tinylid_vad(handle, pcm);
		if (!(p >= 0 && p <= 1)) throw new Error("Invalid speech probability");
		return p;
	}
	if (type !== "detect") throw new Error("Invalid TinyLID request");
	const id = api.tinylid_detect(handle, pcm, samples.length, score);
	if (id === 0) return { language: null, score: 0 };
	const value = new Float32Array(api.memory.buffer, score, 1)[0];
	if ((id !== 1 && id !== 2) || !(value >= 0 && value <= 1))
		throw new Error("Invalid TinyLID prediction");
	return { language: id === 1 ? "de" : "en", score: value };
}

// Caller serializes requests, including the initial load. Terminating this
// dedicated worker releases the entire WASM instance and all its allocations.
self.onmessage = async ({ data }) => {
	try {
		const result = data.type === "init" ? await init() : infer(data.type, data.samples);
		self.postMessage({ result });
	} catch (error) {
		self.postMessage({ error: String(error) });
	}
};
