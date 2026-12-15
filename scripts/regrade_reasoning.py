"""Regrade saved reasoning runs with the current loopcd.metrics (strict + last-boxed) from their completions.

Usage: python scripts/regrade_reasoning.py IN_DIR OUT_DIR
IN_DIR holds <tag>.json and <tag>.completions.jsonl.gz (in IN_DIR or IN_DIR/completions/). Writes OUT_DIR/<tag>.json
with per_problem["correct"] / ["correct_last_boxed"] recomputed (texts without </think>, i.e. runs before
2026-12-04 where vLLM stripped the think tags: strict = finish_reason "stop" and last \\boxed{} correct), the old grades kept as "correct_old", and a new summary.
"""

import gzip
import json
import sys
import time
from pathlib import Path

from loopcd.metrics import is_correct, is_correct_last_boxed, summarize


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.json"))
    t0 = time.time()
    for i, jf in enumerate(files):
        d = json.loads(jf.read_text())
        cname = jf.name.replace(".json", ".completions.jsonl.gz")
        cf = src / cname if (src / cname).exists() else src / "completions" / cname
        comps = {}
        with gzip.open(cf, "rt") as fz:
            for line in fz:
                x = json.loads(line)
                comps[x["id"]] = x["completions"]
        for r in d["per_problem"]:
            texts = comps[r["id"]]
            assert len(texts) == len(r["correct"])
            r["correct_old"] = r["correct"]
            if any("</think>" in t for t in texts):
                r["correct"] = [is_correct(t, r["answer"]) for t in texts]
            else:  # runs before 2026-12-04: vLLM stripped <think>/</think>; finished = model stopped itself (EOS)
                r["correct"] = [f == "stop" and is_correct_last_boxed(t, r["answer"]) for t, f in zip(texts, r["finish"])]
            r["correct_last_boxed"] = [is_correct_last_boxed(t, r["answer"]) for t in texts]
        old = d["summary"]
        d["summary"] = {"bench": old["bench"], **summarize(d["per_problem"], d["args"]["n"]),
                        "minutes": old["minutes"], "pass@1_old": old["pass@1"], "pass@10_old": old["pass@10"]}
        (dst / jf.name).write_text(json.dumps(d, indent=1))
        s = d["summary"]
        print(f"[regrade] {i + 1}/{len(files)} {jf.stem[:60]}: pass@1 old {s['pass@1_old']:.2f} -> strict "
              f"{s['pass@1']:.2f} / last-boxed {s['pass@1_last_boxed']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[regrade] DONE {len(files)} runs -> {dst}", flush=True)


if __name__ == "__main__":
    main()
