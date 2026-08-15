"""How correlated the repeats actually are, in the projects this came from.

The coverage simulation shows what within-item correlation costs. It only
matters if real evaluation data has any, so this estimates it from published
records rather than assuming a value.

The estimator is the standard moment one for binary observations grouped by
item. The observed spread of per-item rates has two sources -- items genuinely
differing, and each item's rate being measured on a handful of answers -- and
only the first is correlation. So the sampling part is subtracted:

    between = Var(p_i) - mean(p_i(1 - p_i) / k_i)
    within  = mean(p_i(1 - p_i))
    ICC     = between / (between + within)

Clamped at zero, because the subtraction can go negative on data with no
between-item variation at all, and a negative correlation here would mean the
repeats are less alike than chance -- which is not what an unlucky sample means.

    python simulations/observed_icc.py

Reads the sibling projects' reports. Writes results/observed_icc.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path(__file__).resolve().parent / "results" / "observed_icc.json"


def icc(groups) -> dict:
    """Moment estimate of the intraclass correlation over per-item repeats."""
    rates, sizes = [], []
    for values in groups:
        vals = [v for v in values if v is not None]
        if len(vals) < 2:
            continue  # supports no within-item comparison
        rates.append(float(np.mean(vals)))
        sizes.append(len(vals))
    if len(rates) < 2:
        return {"icc": float("nan"), "n_items": len(rates)}

    p = np.asarray(rates, dtype=float)
    k = np.asarray(sizes, dtype=float)
    pq = p * (1 - p)

    between = float(np.var(p, ddof=1) - np.mean(pq / k))
    between = max(between, 0.0)
    within = float(np.mean(pq))
    total = between + within
    return {
        "icc": (between / total) if total > 0 else 0.0,
        "n_items": len(rates),
        "mean_replicates": float(np.mean(k)),
        "mean_rate": float(np.mean(p)),
        "design_effect": 1.0 + (float(np.mean(k)) - 1) * (
            (between / total) if total > 0 else 0.0
        ),
    }


def rag_evidence() -> dict:
    """Per-question correctness under each retrieval condition."""
    out = {}
    reports = ROOT / "rag-evidence" / "reports"
    for path in sorted(reports.glob("0[1-4]_*.json")):
        data = json.loads(path.read_text())
        for condition, records in (data.get("records") or {}).items():
            key = f"{path.stem}:{condition}"
            out[key] = icc(r["correct"] for r in records)
    return out


def main() -> None:
    payload = {"note": "ICC of repeated answers to the same item, from published records"}

    rag = rag_evidence()
    if not rag:
        print("rag-evidence reports not found; nothing to estimate")
        return
    payload["rag_evidence"] = rag

    values = [v["icc"] for v in rag.values() if not np.isnan(v["icc"])]
    deffs = [v["design_effect"] for v in rag.values()]
    payload["summary"] = {
        "n_conditions": len(values),
        "min_icc": float(np.min(values)),
        "median_icc": float(np.median(values)),
        "max_icc": float(np.max(values)),
        "median_design_effect": float(np.median(deffs)),
        # What a naive interval's width would be, as a share of the correct
        # one: the design effect enters the standard error as its square root.
        "naive_width_share": float(1.0 / np.sqrt(np.median(deffs))),
    }

    print(f"{len(values)} conditions across rag-evidence\n")
    for key, v in sorted(rag.items(), key=lambda kv: -kv[1]["icc"]):
        print(f"  {key:34s} ICC {v['icc']:.3f}   k={v['mean_replicates']:.1f}   "
              f"deff {v['design_effect']:.2f}")
    s = payload["summary"]
    print(f"\nmedian ICC {s['median_icc']:.3f}, median design effect "
          f"{s['median_design_effect']:.2f}")
    print(f"a naive interval would be {s['naive_width_share']:.0%} as wide "
          "as the correct one")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {RESULTS}")


if __name__ == "__main__":
    main()
