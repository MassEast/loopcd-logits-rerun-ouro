"""Multiple-choice likelihood scoring with lm-eval-harness; one lm-eval pass per LoopCD arm.

Writes results/mc/<model>_<task>_<shots>shot.json: per arm the aggregate metrics and per-doc
acc/acc_norm (for paired bootstrap across arms).
"""

import argparse
import json
import time
from pathlib import Path

import lm_eval
import torch

from loopcd.device import best_device
from loopcd.lmeval_model import LoopCDOuroLM
from loopcd.metrics import mc_per_doc

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tasks", required=True, help="comma-separated lm-eval task names")
p.add_argument("--shots", type=int, required=True)
p.add_argument("--omega", type=float, required=True, help="fixed-rule strength (Table A4)")
p.add_argument("--omega-max", type=float, required=True, help="adaptive cap (Table A4)")
p.add_argument("--k", type=int, default=1)
p.add_argument("--limit", type=int)
p.add_argument("--batch-size", default="8")
p.add_argument("--dtype", default="bfloat16")
p.add_argument("--out-dir", default="results/mc")
a = p.parse_args()

arms = {"none": {"arm": "none"},
        "fixed": {"arm": "fixed", "omega": a.omega},
        "adaptive": {"arm": "adaptive", "omega_max": a.omega_max}}
dev = best_device()
lm = LoopCDOuroLM(a.model, k=a.k, device=dev, dtype=a.dtype, batch_size=a.batch_size)

summary = []
for task in a.tasks.split(","):
    t0 = time.time()
    out = {"args": vars(a), "arms": arms, "per_arm": {}}
    for arm in arms:
        print(f"[run_mc] {a.model} {task} {a.shots}-shot arm={arm} limit={a.limit} device={dev}", flush=True)
        lm.set_arm(**arms[arm])
        res = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=a.shots, limit=a.limit,
                                      log_samples=True, random_seed=0, numpy_random_seed=0,
                                      torch_random_seed=0, fewshot_random_seed=1234)
        metrics = {k: v for k, v in res["results"][task].items() if isinstance(v, (int, float))}
        per_doc = mc_per_doc(res["samples"], task)
        out["per_arm"][arm] = {"metrics": metrics, "per_doc": per_doc}
    out["seconds"] = time.time() - t0
    tag = f"{a.model.split('/')[-1]}_{task}_{a.shots}shot" + ("" if a.limit is None else f"_limit{a.limit}")
    path = Path(a.out_dir) / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    n = len(out["per_arm"]["none"]["per_doc"])
    print(f"[run_mc] {task} DONE in {out['seconds']/60:.1f} min, n={n} -> {path}", flush=True)
    for m in ("acc,none", "acc_norm,none"):
        if m in out["per_arm"]["none"]["metrics"]:
            v = {arm: 100 * out["per_arm"][arm]["metrics"][m] for arm in arms}
            summary.append(f"{task:16s} {m.split(',')[0]:9s} none {v['none']:6.2f}  "
                           f"fixed {v['fixed']:6.2f} ({v['fixed']-v['none']:+.2f})  "
                           f"adaptive {v['adaptive']:6.2f} ({v['adaptive']-v['none']:+.2f})")

print(f"\n[run_mc] SUMMARY {a.model} {a.shots}-shot omega={a.omega} omega_max={a.omega_max} k={a.k}", flush=True)
print("\n".join(summary), flush=True)
