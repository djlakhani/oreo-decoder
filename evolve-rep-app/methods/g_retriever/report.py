"""What reaches the LLM: retrieval survival, text lengths and truncation, per split.

Writes PCST_DIR/report-<llm>.json. Run with: .venv/bin/python evolve-rep-app/methods/g_retriever/report.py
"""
import argparse
import json

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from config import GRAPH_DIR, LLMS, PCST_DIR, SPLITS, Config

parser = argparse.ArgumentParser()
parser.add_argument("--llm", choices=LLMS, default="qwen3-4b")
args = parser.parse_args()
config, spec, result = Config(), LLMS[args.llm], {}
tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
labels = {q["id"]: q["label"] for q in pq.read_table(GRAPH_DIR / "questions.parquet").to_pylist()}
for split in SPLITS:
    rows = pq.read_table(PCST_DIR / f"{split}.parquet").to_pylist()
    encode = lambda texts: tokenizer(texts, add_special_tokens=False)["input_ids"]
    desc, answer = encode([r["desc"] for r in rows]), encode([labels[r["id"]] for r in rows])
    length, answer_length = (np.array([len(i) for i in x]) for x in (desc, answer))
    shown = tokenizer.batch_decode([ids[:config.max_txt_len] for ids in desc])
    # Whether answer labels appear in the text: in all of it, and in the part the LLM sees.
    in_full = np.array([any(a in r["desc"] for a in labels[r["id"]].split("|")) for r in rows])
    in_shown = np.array([any(a in text for a in labels[r["id"]].split("|")) for r, text in zip(rows, shown)])
    kept = np.array([r["answers_kept"] > 0 for r in rows])
    size = np.array([r["full_edges"] for r in rows])
    result[split] = {
        "questions": len(rows),
        "any_answer_kept": kept.mean(),
        "all_answers_kept": np.mean([r["answers_kept"] == r["n_answers"] for r in rows]),
        "all_gold_edges_kept": np.mean([r["gold_kept"] == r["n_gold"] for r in rows]),
        "any_answer_kept_by_full_edges": {f"{a}-{b - 1}": [round(float(kept[m].mean()), 4), int(m.sum())]
                                          for a, b in ((1, 11), (11, 101), (101, 1001), (1001, 10001), (10001, 20001))
                                          if (m := (size >= a) & (size < b)).any()},
        "answer_label_in_text": in_full.mean(), "answer_label_in_shown_text": in_shown.mean(),
        "text_tokens": dict(zip(("median", "p95", "max"), np.percentile(length, [50, 95, 100]).tolist())),
        "text_truncated": (length > config.max_txt_len).mean(),
        "answer_tokens": dict(zip(("median", "p95", "max"), np.percentile(answer_length, [50, 95, 100]).tolist())),
        "answer_truncated": (answer_length > config.max_new_tokens).mean(),
    }
text = json.dumps(result, indent=2, default=lambda x: round(float(x), 4))
(PCST_DIR / f"report-{args.llm}.json").write_text(text + "\n")
print(text)
