"""Find scans that appear twice in MSD Task01 and rescore the headline results without them.

MSD Task01 holds 116 scans under two case IDs each. The split in prepare_data.py hashes the case
ID, so the two copies could land on different sides of it. This script

1. finds the pairs by comparing three axial slices of every case (needs data/slices), and writes
   results/duplicates.csv and results/clean_test_ids.txt;
2. rescores the saved per-patient metrics on the clean test scans: no copy in train or
   validation, and one copy of each scan repeated inside the test set. Writes
   results/clean_split.csv and results/clean_split.md. Needs only tracked files.

No model is retrained, so the clean scores still come from models that saw 41 repeated scans
twice during training.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SLICES = (60, 80, 100)
TOL = 0.02   # z-scored intensity; the 99.9th percentile difference of a pair must stay below this


def match_pairs(vectors, tol=TOL):
    """Index pairs (i < j) whose 99.9th percentile absolute difference is below tol."""
    pairs = []
    for i in range(len(vectors) - 1):
        d = np.abs(vectors[i + 1:] - vectors[i])
        for j in np.flatnonzero(np.quantile(d, 0.999, axis=1) < tol):
            pairs.append((i, i + 1 + int(j), float(d[j].max())))
    return pairs


def clean_test(pairs):
    """Test cases to drop: any with a copy in train or val, then the second of each test-test pair."""
    drop = set()
    for a, sa, b, sb in pairs:
        if sa == "test" and sb != "test":
            drop.add(a)
        if sb == "test" and sa != "test":
            drop.add(b)
    for a, sa, b, sb in pairs:
        if sa == sb == "test" and a not in drop:
            drop.add(b)
    return drop


def find_duplicates():
    vecs, ids, split = [], [], []
    for s in ("train", "val", "test"):
        ix = pd.read_csv(ROOT / f"data/slices/{s}_index.csv")
        x = np.memmap(ROOT / f"data/slices/{s}_x.bin", dtype=np.float16, mode="r", shape=(len(ix), 3, 128, 128))
        ix["row"] = np.arange(len(ix))
        rows = ix[ix.z.isin(SLICES)].pivot(index="case", columns="z", values="row")
        assert rows.notna().all().all(), "a case lacks one of the comparison slices"
        for case, r in rows.astype(int).iterrows():
            vecs.append(np.concatenate([np.asarray(x[r[z]], np.float32)[:, ::4, ::4].ravel() for z in SLICES]))
            ids.append(case)
            split.append(s)
    pairs = match_pairs(np.stack(vecs))
    pd.DataFrame([(ids[i], split[i], ids[j], split[j], round(m, 4)) for i, j, m in pairs],
                 columns=["case_a", "split_a", "case_b", "split_b", "max_abs_diff"]
                 ).to_csv(RES / "duplicates.csv", index=False)
    tests = {c for c, s in zip(ids, split) if s == "test"}
    drop = clean_test([(ids[i], split[i], ids[j], split[j]) for i, j, _ in pairs])
    (RES / "clean_test_ids.txt").write_text("\n".join(sorted(tests - drop)) + "\n")



ARMS = [
    ("nnU-Net, 3D", ["r9_nnunet", "r10_nnunet_s[12]"]),
    ("nnU-Net with gates", ["r10_nnunet_gated_s?"]),
    ("VGG-16 plain, full budget", ["r4_vgg16_plain_dice_bce_s?"]),
    ("VGG-16 gates, full budget", ["r4_vgg16_ag_dice_bce_s?"]),
    ("Slice attention", ["r8_vgg16_plain_dice_bce_s?_c1g4_sattn"]),
    ("Averaged slices", ["r9_vgg16_plain_dice_bce_s?_c1g4_savg"]),
    ("VGG-16 plain, 600 steps", ["vgg16_plain_dice_bce_s?"]),
    ("VGG-16 plain, 10% of patients", ["r5_vgg16_plain_dice_bce_s?_f10"]),
]
PAIRS = [("nnU-Net, 3D", "VGG-16 plain, full budget"), ("nnU-Net with gates", "nnU-Net, 3D"),
         ("VGG-16 gates, full budget", "VGG-16 plain, full budget"), ("Slice attention", "Averaged slices")]


def rescore():
    rng = np.random.default_rng(0)
    clean = (RES / "clean_test_ids.txt").read_text().split()
    dup = pd.read_csv(RES / "duplicates.csv")
    twin = {a for a, sa, b, sb in dup.iloc[:, :4].values if sa == "test" and sb == "train"} | \
           {b for a, sa, b, sb in dup.iloc[:, :4].values if sb == "test" and sa == "train"}

    def ci(d):
        d = d.to_numpy()
        return np.quantile(d[rng.integers(0, len(d), (5000, len(d)))].mean(1), [.025, .975])

    scores, rows = {}, []
    for name, pats in ARMS:
        s = pd.concat([pd.read_csv(f).set_index("case").dice for p in pats
                       for f in sorted((ROOT / "runs").glob(f"{p}/test_metrics.csv"))], axis=1)
        assert len(s) == 117, name
        scores[name] = m = s.mean(axis=1)
        rows.append({"arm": name, "runs": s.shape[1], "all_117": m.mean(),
                     "copy_in_train": m[m.index.isin(twin)].mean(), "clean": m[clean].mean()})
    t = pd.DataFrame(rows)
    t.to_csv(RES / "clean_split.csv", index=False, float_format="%.4f")
    out = ["# Rescoring without duplicate scans", "",
           f"{len(dup)} pairs. Test cases with a copy in train: {len(twin)}. Clean test scans: {len(clean)}.", "",
           t.round(3).to_markdown(index=False), "", "| Dice difference | all 117 | clean |", "|---|---|---|"]
    for a, b in PAIRS:
        d = scores[a] - scores[b]
        c = d[clean]
        (l1, h1), (l2, h2) = ci(d), ci(c)
        out.append(f"| {a} minus {b} | {d.mean():+.3f} [{l1:+.3f}, {h1:+.3f}] | {c.mean():+.3f} [{l2:+.3f}, {h2:+.3f}] |")
    cov = pd.read_csv(RES / "round6_conformal.csv")
    out += ["", "| 90% volume range, coverage on MSD test | all 117 | clean |", "|---|---|---|"]
    for name, g in cov[cov.setting.str.contains("MSD test")].groupby("setting"):
        out.append(f"| {name} | {g.covered.mean():.1%} | {g[g.case.isin(clean)].covered.mean():.1%} |")
    out += ["", "Other pre-registered checks that move:", "", "| check | all 117 | clean |", "|---|---|---|"]

    def dice(run):
        return pd.read_csv(ROOT / f"runs/{run}/test_metrics.csv").set_index("case")

    def line(name, d):
        c = d[d.index.isin(clean)]
        (l1, h1), (l2, h2) = ci(d), ci(c)
        out.append(f"| {name} | {d.mean():+.3f} [{l1:+.3f}, {h1:+.3f}] | {c.mean():+.3f} [{l2:+.3f}, {h2:+.3f}] |")

    et = "msd-et_inceptionv3_{}_{}_s0"
    for loss in ("dice_bce", "tversky"):
        line(f"H5a, gates on enhancing tumour, {loss}", dice(et.format("ag", loss)).dice - dice(et.format("plain", loss)).dice)
    small = dice("r4_vgg16_plain_dice_bce_s0").gt_ml <= 47.3
    mean3 = lambda p: sum(dice(p.format(s)).dice for s in range(3)) / 3
    base = "r4_vgg16_plain_dice_bce_s{}"
    line("H22c, small minus full-size plants, small tumours",
         (mean3("r7_vgg16_plain_dice_bce_s{}_bank_small") - mean3("r7_vgg16_plain_dice_bce_s{}_bank_native"))[small])
    line("nnU-Net minus 2D, small tumours", (scores["nnU-Net, 3D"] - mean3(base))[small])
    x2, v = dice("inceptionv3_plain_dice_bce_s0_x2").dice, dice("vgg16_plain_dice_bce_s0").dice
    out.append(f"| H7b, InceptionV3 at 2x input, Dice (VGG-16 on the same scans) | {x2.mean():.3f} ({v.mean():.3f}) | "
               f"{x2[clean].mean():.3f} ({v[clean].mean():.3f}) |")
    (RES / "clean_split.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore-only", action="store_true", help="reuse the tracked duplicate list")
    a = ap.parse_args()
    if not a.rescore_only:
        find_duplicates()
    rescore()
