import { expect, test } from "bun:test";
import { guardFinalRepetition } from "../src/final-repetition";
import type { ProviderEvent } from "../src/types";

const copy = "Wir fahren heute mit dem Zug nach Berlin.";
const twice = copy + " " + copy;
const time = (end: number, start = 0) => ({ start, end, granularity: "line" as const });
const first = { type: "preview", id: "a", interval: time(7.52), text: copy } as const;
const last = { ...first, interval: time(8.16) };
const final = { ...last, type: "completed", interval: time(8.512), text: twice } as const;

function unchanged(events: ProviderEvent[], stopping = true) {
	const seen: ProviderEvent[] = [];
	const emit = guardFinalRepetition(event => seen.push(event), () => stopping);
	for (const event of events) emit(event);
	expect(seen).toEqual(events);
}

test("keep repeated speech, partial repetitions, and lines carrying word evidence", () => {
	unchanged([first, { ...last, text: copy + " Wir fahren heute" }, final]);
	unchanged([first, { ...last, text: twice }, final]);
	unchanged([first, last, { ...final, text: twice.slice(0, -1) }]);
	unchanged([first, last, { ...final, words: [{ text: "Wir" }] }]);
	unchanged([{ ...first, text: copy.replace("heute", "morgen") }, last, final]);
	unchanged([first, last, final], false);
	for (const text of ["Bitte wiederholen.", "ja ja ja ja ja ja ja ja"])
		unchanged([{ ...first, text }, { ...last, text }, { ...final, text: text + " " + text }]);
});

test("require two fresh, independent updates of the same line and a valid final clock", () => {
	unchanged([last, final]);
	unchanged([last, last, final]);
	unchanged([first, last, { ...final, interval: undefined }]);
	unchanged([first, last, { ...final, interval: time(8) }]);
	unchanged([first, last, { ...final, interval: time(8.7) }]);
	unchanged([first, last, { ...final, interval: time(8.512, 1) }]);
	unchanged([{ ...first, interval: time(6) }, last, final]);
	unchanged([{ ...first, id: "other" }, last, final]);
	unchanged([first, last, { ...final, id: "other" }, final]);
});
