"""Build the clip records for the FLEURS de_de test baseline from the upstream TSV.

usage: uv run --no-project python -I scripts/asr_baseline_records.py raw/test.tsv records.jsonl

TSV columns (google/fleurs): sentence id, file, raw transcription, normalized
transcription, characters, num_samples (16 kHz), gender (upstream column is
unreliable for de_de: every row says MALE, so it is not carried over).
Paths are relative to the dataset version root (audio extracted to extracted/test/).
"""

import csv
import json
import sys

tsv, out = sys.argv[1], sys.argv[2]
with open(tsv, encoding="utf-8", newline="") as f, open(out, "w", encoding="utf-8") as o:
    for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
        sid, fn, raw, norm, _chars, ns, _gender = row
        o.write(json.dumps({"wav": f"extracted/test/{fn}", "id": fn[:-4], "sentence_id": int(sid),
            "split": "test", "text": raw, "text_fleurs_norm": norm, "num_samples": int(ns),
            "duration_s": round(int(ns) / 16000, 4)}, ensure_ascii=False) + "\n")
