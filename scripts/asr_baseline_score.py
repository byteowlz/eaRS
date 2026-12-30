# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "num2words"]
# ///
"""Score ASR hypotheses (JSONL from asr_baseline_*.py) against FLEURS references.

Normalizations (applied identically to reference and hypothesis):

basic   FLEURS-style: Unicode NFKC, lowercase, every punctuation/symbol character
        (Unicode categories P*, S*) replaced by a space, whitespace collapsed.
        The reference is the raw FLEURS transcription, not FLEURS' own normalized
        column (which keeps hyphens), so both sides go through the same function.
german  basic plus German-aware folding, applied before punctuation stripping:
        German thousands separators removed (1.000 -> 1000), decimal commas spoken
        ("2,5" -> "2 komma 5"), "%" -> "prozent", digit runs spelled out with
        num2words(lang="de") (1100-1999 standalone as years: "neunzehnhundert..."),
        then ae/oe/ue/ss folding of umlauts and sharp s.

Corpus WER/CER = total edits / total reference words (chars, spaces excluded).
95% CIs: cluster bootstrap over FLEURS sentence ids (the same sentence is read by
several speakers), 2000 resamples, seed 0. Utterances with errors or no hypothesis
count as all-deletions (hypothesis = "") and are reported separately.

Usage: uv run scripts/asr_baseline_score.py --records records.jsonl \
          --ids subset.txt name=results.jsonl [name2=...] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata

import numpy as np
from num2words import num2words


def _strip_punct(text: str) -> str:
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        out.append(" " if cat[0] in "PS" else ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def norm_basic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    return _strip_punct(text)


def _spell(m: re.Match) -> str:
    s = m.group(0)
    try:
        n = int(s)
    except ValueError:
        return s
    if len(s) == 4 and 1100 <= n <= 1999:
        return " " + num2words(n, lang="de", to="year") + " "
    return " " + num2words(n, lang="de") + " "


def norm_german(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)          # 1.000 -> 1000
    text = re.sub(r"(?<=\d),(?=\d)", " komma ", text)         # 2,5 -> 2 komma 5
    text = text.replace("%", " prozent ")
    text = re.sub(r"\d+", _spell, text)
    text = text.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return _strip_punct(text)


NORMS = {"basic": norm_basic, "german": norm_german}


def edit_distance(ref: list, hyp: list) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ri != hyp[j - 1]))
        prev = cur
    return prev[m]


def score_pair(ref: str, hyp: str, norm) -> tuple[int, int, int, int]:
    r, h = norm(ref), norm(hyp)
    rw, hw = r.split(), h.split()
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    return edit_distance(rw, hw), len(rw), edit_distance(rc, hc), len(rc)


def cluster_bootstrap(clusters: np.ndarray, err: np.ndarray, tot: np.ndarray, n=2000, seed=0):
    uniq, inv = np.unique(clusters, return_inverse=True)
    ce = np.bincount(inv, weights=err)
    ct = np.bincount(inv, weights=tot)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n, len(uniq)))
    rates = ce[idx].sum(1) / ct[idx].sum(1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def load_results(path: str) -> dict[str, dict]:
    res = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        prev = res.get(r["id"])
        # keep the first successful run of an id (resume may append retries)
        if prev is None or (prev.get("error") is not None and r.get("error") is None):
            res[r["id"]] = r
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True)
    p.add_argument("--ids", help="restrict to these ids (one per line)")
    p.add_argument("--json", help="write summary JSON here")
    p.add_argument("--per-utt", help="write per-utterance scores JSONL here")
    p.add_argument("systems", nargs="+", help="name=results.jsonl")
    a = p.parse_args()

    recs = {json.loads(l)["id"]: json.loads(l) for l in open(a.records, encoding="utf-8")}
    ids = [l.strip() for l in open(a.ids)] if a.ids else sorted(recs)
    ids = [i for i in ids if i]
    summary = {}
    per_utt_fh = open(a.per_utt, "w", encoding="utf-8") if a.per_utt else None
    for spec in a.systems:
        name, path = spec.split("=", 1)
        res = load_results(path)
        missing = [i for i in ids if i not in res]
        failed = [i for i in ids if i in res and (res[i].get("error") or res[i].get("hyp") is None)]
        row = {"n": len(ids), "missing": len(missing), "failed": len(failed)}
        clusters = np.array([recs[i]["sentence_id"] for i in ids])
        dur = sum(recs[i]["duration_s"] for i in ids)
        for nname, norm in NORMS.items():
            we, wt, ce, ct = [], [], [], []
            for i in ids:
                r = res.get(i)
                failed_utt = r is None or r.get("hyp") is None or r.get("error")
                hyp = "" if failed_utt else r["hyp"]
                e_w, t_w, e_c, t_c = score_pair(recs[i]["text"], hyp, norm)
                we.append(e_w); wt.append(t_w); ce.append(e_c); ct.append(t_c)
                if per_utt_fh and nname == "basic":
                    per_utt_fh.write(json.dumps({"system": name, "id": i, "wer_err": e_w, "words": t_w,
                        "cer_err": e_c, "chars": t_c, "ref": norm(recs[i]["text"]), "hyp": norm(hyp)},
                        ensure_ascii=False) + "\n")
            we, wt, ce, ct = map(np.array, (we, wt, ce, ct))
            row[f"wer_{nname}"] = float(we.sum() / wt.sum())
            row[f"wer_{nname}_ci"] = cluster_bootstrap(clusters, we, wt)
            row[f"cer_{nname}"] = float(ce.sum() / ct.sum())
            row[f"cer_{nname}_ci"] = cluster_bootstrap(clusters, ce, ct)
            row[f"_we_{nname}"] = we.tolist()
            row[f"_wt_{nname}"] = wt.tolist()
        ok = [res[i] for i in ids if i in res and res[i].get("hyp") is not None and not res[i].get("error")]
        rtfs = [r["proc_rtf"] for r in ok if r.get("proc_rtf") is not None]
        lat = [r["finalize_latency_s"] for r in ok if r.get("finalize_latency_s") is not None]
        if rtfs:
            row["proc_rtf_median"] = float(np.median(rtfs))
        if lat:
            row["finalize_latency_p50_s"] = float(np.percentile(lat, 50))
            row["finalize_latency_p95_s"] = float(np.percentile(lat, 95))
        comp = [r["compute_s"] for r in ok if r.get("compute_s") is not None]
        if comp:
            row["compute_rtf"] = float(sum(comp) / sum(recs[r["id"]]["duration_s"] for r in ok if r.get("compute_s") is not None))
        row["audio_h"] = dur / 3600
        summary[name] = row

    # paired bootstrap of WER differences vs the first system
    names = list(summary)
    clusters = np.array([recs[i]["sentence_id"] for i in ids])
    uniq, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(1)
    boot = rng.integers(0, len(uniq), size=(2000, len(uniq)))
    for nname in NORMS:
        base = summary[names[0]]
        for n in names[1:]:
            s = summary[n]
            de = np.bincount(inv, weights=np.array(s[f"_we_{nname}"]))
            be = np.bincount(inv, weights=np.array(base[f"_we_{nname}"]))
            t = np.bincount(inv, weights=np.array(base[f"_wt_{nname}"]))
            diffs = (de[boot].sum(1) - be[boot].sum(1)) / t[boot].sum(1)
            s[f"wer_{nname}_diff_vs_{names[0]}_ci"] = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))

    for row in summary.values():
        for k in [k for k in row if k.startswith("_")]:
            del row[k]
    hdr = f"{'system':34s} {'n':>4s} {'fail':>4s} {'WER':>7s} {'95% CI':>15s} {'CER':>6s} {'WER-de':>7s} {'CER-de':>6s} {'RTF':>6s}"
    print(hdr)
    for name, r in summary.items():
        ci = r["wer_basic_ci"]
        print(f"{name:34s} {r['n']:4d} {r['failed'] + r['missing']:4d} {100*r['wer_basic']:6.2f}% "
              f"[{100*ci[0]:5.2f},{100*ci[1]:5.2f}] {100*r['cer_basic']:5.2f}% {100*r['wer_german']:6.2f}% "
              f"{100*r['cer_german']:5.2f}% {r.get('proc_rtf_median', r.get('compute_rtf', float('nan'))):6.3f}")
    if a.json:
        json.dump(summary, open(a.json, "w"), indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
