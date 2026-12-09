"""Round 8: BraTS 2023 Sub-Saharan Africa (BraTS-SSA) training cases as a test-only dataset.

Each case goes through the MSD pipeline unchanged (scripts/prepare_data.process): FLAIR, T1gd and
T2w, z-scored inside the brain, cropped to 224, area-resampled to 128, slices with under 5% brain
dropped, whole tumour = any label. The in-plane orientation is then fixed as the one of the 8 flips
and rotations whose mean brain mask best overlaps the MSD test set's mean brain mask (decided before
any model sees these scans; the scores of all 8 are printed and stored in meta.json).

    python scripts/prepare_ssa.py <folder with BraTS-SSA-*/ case folders> [--out data/ssa_slices]
Round 9 (fresh BraTS-Africa): --require 95_Glioma keeps cases whose path contains that text, and
--exclude <csv with a case column> drops cases already used (the round 8 BraTS-SSA 60).
Round 10 (BraTS-PED): --pattern "BraTS-PED-*".
Writes test_x.bin, test_y.bin, test_index.csv and meta.json in the data/slices format.
"""
import argparse
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_data import process  # noqa: E402
from seg.data import DATA, Slices  # noqa: E402

# MSD modality order is FLAIR, T1w, T1gd, T2w; process() keeps 0, 2, 3
SUFFIX = ["t2f", "t1n", "t1c", "t2w"]


def load(path):
    img = nib.load(str(path))
    assert np.allclose(img.header.get_zooms()[:3], 1.0), (path, img.header.get_zooms())
    return np.asarray(img.dataobj)


def find(case_dir, key):
    hits = [p for p in case_dir.iterdir() if p.name.endswith((f"-{key}.nii", f"-{key}.nii.gz"))]
    assert len(hits) == 1, (case_dir, key, hits)
    return hits[0]


def dihedral(a, k):
    """The 8 in-plane flips and rotations of the last two axes."""
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return a[..., ::-1] if k >= 4 else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=str(ROOT / "data" / "ssa_slices"))
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--require", default="", help="keep only case folders whose path contains this")
    ap.add_argument("--exclude", default="", help="csv with a case column: cases to leave out")
    ap.add_argument("--pattern", default="BraTS-SSA-*", help="case folder names (round 10: BraTS-PED-*)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = sorted(p for p in Path(a.src).rglob(a.pattern) if p.is_dir() and any(p.iterdir()))
    cases = [c for c in cases if not any(q.is_dir() for q in c.iterdir())]  # leaf case folders only
    if a.require:
        cases = [c for c in cases if a.require in str(c)]
    if a.exclude:
        used = set(pd.read_csv(a.exclude).case)
        cases = [c for c in cases if c.name not in used]
    assert len({c.name for c in cases}) == len(cases), "duplicate case folders"
    if a.limit:
        cases = cases[:a.limit]
    print(len(cases), "cases", flush=True)
    xs, ys, rows = [], [], []
    for i, c in enumerate(cases):
        img = np.stack([load(find(c, s)) for s in SUFFIX], -1)
        lab = load(find(c, "seg"))
        assert img.shape[:3] == lab.shape == (240, 240, 155), (c, img.shape, lab.shape)
        x, y, b, zs = process(img, lab, a.size)
        xs.append(x)
        ys.append(y)
        for k, z in enumerate(zs):
            rows.append({"case": c.name, "z": int(z), "tumour_px": int(y[k].sum()), "brain_px": int(b[k].sum())})
        if i % 10 == 0:
            print(i, c.name, len(zs), "slices", flush=True)
    X, Y = np.concatenate(xs), np.concatenate(ys)
    ref = Slices("test", DATA)
    ref_mask = np.zeros((a.size, a.size))
    for j in range(0, len(ref), 2000):
        ref_mask += (np.asarray(ref.x[j:j + 2000]) != 0).any(1).sum(0)
    ref_mask /= len(ref)
    mask = (X != 0).any(1).mean(0)
    soft_iou = lambda p, q: float(np.minimum(p, q).sum() / np.maximum(p, q).sum())
    score = {k: soft_iou(dihedral(mask, k), ref_mask) for k in range(8)}
    best = max(score, key=score.get)
    print("orientation scores (overlap of mean brain masks):", {k: round(v, 3) for k, v in score.items()},
          "-> picked", best, flush=True)
    X, Y = np.ascontiguousarray(dihedral(X, best)), np.ascontiguousarray(dihedral(Y, best))
    X.astype(np.float16).tofile(out / "test_x.bin")
    Y.astype(np.uint8).tofile(out / "test_y.bin")
    pd.DataFrame(rows).to_csv(out / "test_index.csv", index=False)
    meta = json.load(open(DATA / "meta.json"))
    json.dump({**meta, "counts": {"test": len(X)}, "source": a.src, "require": a.require, "exclude": a.exclude,
               "pattern": a.pattern, "cases": len(cases), "orientation": best, "orientation_scores": score},
              open(out / "meta.json", "w"), indent=1)
    print(f"{len(cases)} cases, {len(X)} slices -> {out}", flush=True)


if __name__ == "__main__":
    main()
