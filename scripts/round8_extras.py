"""Round 8 evaluations beyond each run's own MSD test pass (see Round 8 in PREREGISTRATION.md).

    python scripts/round8_extras.py ssa  <run> [<run> ...]   # BraTS-SSA test set -> runs/<run>/ssa_metrics.csv
    python scripts/round8_extras.py mirror_off <run> ...     # arm M with the mirror blocks switched off, MSD test
    python scripts/round8_extras.py slice_weights <run> ...  # arm Z: mean attention on each slice, MSD test
    python scripts/round8_extras.py africa <run> ...         # round 9: fresh BraTS-Africa -> africa_metrics.csv
    python scripts/round8_extras.py ped <run> ...            # round 10: BraTS-PED -> ped_metrics.csv
Three-region models (round 9) are scored on their whole-tumour output on the external sets.
Finished outputs are skipped.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from seg.data import Slices  # noqa: E402
from seg.models import from_config  # noqa: E402
from seg.train import evaluate  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(run):
    d = ROOT / "runs" / run
    cfg = json.load(open(d / "config.json"))
    m = from_config(cfg)
    m.load_state_dict(torch.load(d / "final.pt", weights_only=True, map_location="cpu"))
    return d, cfg, m.to(DEVICE).eval()


@torch.no_grad()
def slice_weights(model, cfg, bs=32):
    """Mean attention on the slice below, the centre and the slice above, per encoder level, over all
    brain pixels and over true tumour pixels of the MSD test slices."""
    ds = Slices("test", context=1, gap=cfg.get("context_gap", 1))
    sums = {(lv, w): np.zeros(3) for lv in range(5) for w in ("brain", "tumour")}
    counts = {k: 0.0 for k in sums}
    for i in range(0, len(ds), bs):
        x, y = ds.batch(np.arange(i, min(i + bs, len(ds))))
        model(x.to(DEVICE))
        brain = (x[:, 3:6] != 0).any(1, keepdim=True).float()
        for lv, sa in enumerate(model.sattn):
            a = sa.last_attn.float().cpu()  # (B, 3, h, w)
            for w, mask in (("brain", brain), ("tumour", y)):
                m = F.adaptive_max_pool2d(mask, a.shape[-2:])
                sums[(lv, w)] += (a * m).sum((0, 2, 3)).numpy()
                counts[(lv, w)] += m.sum().item()
    return pd.DataFrame([{"level": lv, "where": w, "below": s[0] / counts[(lv, w)], "centre": s[1] / counts[(lv, w)],
                          "above": s[2] / counts[(lv, w)]} for (lv, w), s in sums.items()])


def main():
    job, runs = sys.argv[1], sys.argv[2:]
    for run in runs:
        d = ROOT / "runs" / run
        target = {"ssa": "ssa_metrics.csv", "africa": "africa_metrics.csv", "ped": "ped_metrics.csv", "mirror_off": "ablate_mirror_metrics.csv",
                  "slice_weights": "slice_weights.csv"}[job]
        if (d / target).exists():
            continue
        if not (d / "final.pt").exists():
            print(run, "has no weights, skipped", flush=True)
            continue
        d, cfg, model = load(run)
        ctx, gap = cfg.get("context", 0), cfg.get("context_gap", 1)
        if job in ("ssa", "africa", "ped"):
            df = evaluate(model, d, data=job, context=ctx, gap=gap, tag=job, keep_maps=0)
        elif job == "mirror_off":
            for blk in model.mirror.values():
                blk.off = True
            df = evaluate(model, d, context=ctx, gap=gap, tag="ablate_mirror", keep_maps=0)
        else:
            df = slice_weights(model, cfg)
            df.to_csv(d / target, index=False)
            print(run, "slice weights\n", df.round(3).to_string(), flush=True)
            continue
        print(f"{run} {job}: dice {df.dice.mean():.4f}, distant FP {df.fp_distant_ml.mean():.2f} mL, "
              f"median HD95 {df.hd95.median():.2f}", flush=True)


if __name__ == "__main__":
    main()
