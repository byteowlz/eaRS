import { AdaptiveGain } from "./gain";
import { listen, type MoonshineHost } from "./moonshine";
import type { MoonshineLanguage, ProviderEvent } from "./types";

type Completion = Extract<ProviderEvent, { type: "completed" }>;

function words(line?: Completion) {
	return line?.text.normalize("NFC").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
}

// Normalized word edit similarity. Bound the work even on decoder loops.
function agreement(a: string[], b: string[]) {
	if (!a.length || !b.length || a.length > 128 || b.length > 128) return 0;
	const row = Array.from({ length: b.length + 1 }, (_, i) => i);
	for (const [i, x] of a.entries()) {
		let diagonal = row[0];
		row[0] = i + 1;
		for (const [j, y] of b.entries()) {
			const above = row[j + 1];
			row[j + 1] = Math.min(row[j] + 1, above + 1, diagonal + Number(x !== y));
			diagonal = above;
		}
	}
	return 1 - row[b.length] / Math.max(a.length, b.length);
}

/** Run one isolated decoder pass. No trial events reach the caller. */
export async function decodeTrial(
	host: MoonshineHost,
	audio: Float32Array,
	start: number,
	lang: MoonshineLanguage,
	gain: boolean | MoonshineLanguage,
	check: () => void,
	shift = 0,
) {
	const id = `turn-${start}-check-${lang}-${shift}`;
	const pcm = new Float32Array(audio.length + shift);
	pcm.set(audio, shift);
	if (gain === true || gain === lang) new AdaptiveGain().apply(pcm);
	const lines: Completion[] = [];
	let error: string | undefined;
	check();
	await host.createStream(lang, id, { updateInterval: 0.3 });
	check();
	listen(host, id, event => {
		if (event.type === "error") error = event.message;
		if (event.type === "completed" && event.text.trim()) lines.push(event);
	}, start / 16000, id + ":");
	await host.start(id);
	check();
	host.addAudio(id, pcm, 16000);
	await host.stop(id);
	check();
	await host.closeStream!(id);
	check();
	if (error !== undefined) throw new Error(error);
	return lines.length === 1 ? lines[0] : undefined;
}

/** Recheck only at an undecided boundary. The eight-file models do not
 * supply word confidences. Never promote a result against the detector's
 * preference or emit any trial text before the comparison is complete. */
export async function recoverTurn(
	host: MoonshineHost,
	audio: Float32Array,
	start: number,
	language: MoonshineLanguage,
	gain: boolean | MoonshineLanguage,
	check: () => void,
) {
	const decode = (lang: MoonshineLanguage, shift = 0) =>
		decodeTrial(host, audio, start, lang, gain, check, shift);

	const other = language === "de" ? "en" : "de";
	const line = await decode(language);
	const a = words(line);
	if (!line || a.length < 3 || a.length > 128) return;
	const distinct = new Set(a).size;
	if (distinct < 2) return;
	const b = words(await decode(other));
	if (!b.length || b.length > 128) return;
	const shared = agreement(a, b);
	if (shared === 1) return { line, recovery: "agreement" as const };

	// A 50 ms lead-in changes the encoder framing. Compare each decoder
	// against itself and only keep the original, unshifted timestamps.
	const shifted = words(await decode(language, 800));
	const stable = agreement(a, shifted);
	const substantial = a.length >= 8 && distinct >= 5;
	if (stable < 0.75) {
		// Near the cutoff, a third framing must corroborate BOTH readings.
		// Keep the normal gate on short, repetitive or inconsistent text.
		if (!substantial || stable < 2 / 3) return;
		const third = words(await decode(language, 1600));
		if (agreement(a, third) < 0.75 || agreement(shifted, third) < 0.75) return;
	}
	const alternative = words(await decode(other, 800));
	if (!alternative.length || alternative.length > 128) return;
	const otherStable = agreement(b, alternative);
	// A borderline pair needs a substantially less stable competitor.
	if (stable < 0.75 ? otherStable <= 1 - 2 / 3 : stable - otherStable >= 0.2)
		return { line, recovery: "stability" as const };

	// Both specialists can recognize much of the same sentence. A small
	// stability lead is useful only when the preferred words are invariant
	// and both competing transcripts independently support that reading.
	if (stable === 1 && otherStable < 1 && substantial &&
		shared >= 2 / 3 && agreement(a, alternative) >= 2 / 3)
		return { line, recovery: "consensus" as const };
}
