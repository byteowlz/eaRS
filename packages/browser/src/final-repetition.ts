import type { Emit, ProviderEvent } from "./types";

type Preview = Extract<ProviderEvent, { type: "preview" }>;
type Completion = Extract<ProviderEvent, { type: "completed" }>;

// A Tiny decoder can append a second copy of the entire line on stop.
// Only remove an exact copy that appeared in too little audio to speak it.
function doubled(earlier: Preview, latest: Preview, final: Completion) {
	const a = earlier.interval, b = latest.interval, c = final.interval;
	if (!a || !b || !c || final.words?.length ||
		earlier.id !== final.id || latest.id !== final.id ||
		a.start !== c.start || b.start !== c.start ||
		b.end - a.end < 0.1 || c.end < b.end ||
		c.end - b.end > 0.5 || c.end - a.end > 1.25) return false;

	const copy = latest.text.trim();
	if (!copy || final.text.trim() !== copy + " " + copy) return false;
	const words = copy.split(/\s+/);
	if (words.length < 8 || new Set(copy.toLowerCase().split(/\s+/)).size < 5) return false;
	// Allow the last word to settle between the two independent previews.
	const prior = earlier.text.trim().split(/\s+/);
	return prior.length === words.length &&
		words.slice(0, -1).every((word, i) => word === prior[i]);
}

/** One listener per routed stream. Never synthesize a completion from a preview. */
export function guardFinalRepetition(emit: Emit, stopping: () => boolean): Emit {
	let earlier: Preview | undefined, latest: Preview | undefined;
	return event => {
		if (event.type === "preview") {
			earlier = latest;
			latest = event;
		} else {
			if (event.type === "completed" && stopping() && earlier && latest &&
				doubled(earlier, latest, event)) {
				const text = event.text.trim();
				event = { ...event, text: text.slice(0, (text.length - 1) / 2) };
			}
			earlier = latest = undefined;
		}
		emit(event);
	};
}
