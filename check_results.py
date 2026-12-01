"""Resumen rápido de resultados. Uso:
python check_results.py --model qwen3-1.7b --dataset commonsenseqa
"""
import argparse
import collections
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3-1.7b")
ap.add_argument("--dataset", default="commonsenseqa")
args = ap.parse_args()

base = Path("results") / args.model / args.dataset
for path in sorted(base.glob("*.jsonl")):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["param"]].append(r)
    for p, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        n = len(rs)
        mod = [r for r in rs if r.get("modified", True)]
        changed_mod = "%.2f" % (sum(r["changed"] for r in mod) / len(mod)) if mod else "-"
        print(f"{path.stem:<12} {str(p):<5} n={n:<4} "
              f"modified={len(mod) / n:.2f}  changed={sum(r['changed'] for r in rs) / n:.2f}  "
              f"changed|mod={changed_mod}  acc={sum(r['pred'] == r['gold'] for r in rs) / n:.2f}  "
              f"acc_full={sum(r['pred_full'] == r['gold'] for r in rs) / n:.2f}")

cache = Path("cache") / args.model / f"{args.dataset}.jsonl"
if cache.exists():
    lens = [len(json.loads(l)["cot_steps"]) for l in open(cache, encoding="utf-8")]
    print("\npasos por CoT:", sorted(lens))
    print("CoT con <=2 pasos:", sum(l <= 2 for l in lens), "de", len(lens))
