"""Write sub-region masks aligned row for row with the existing slice arrays.

prepare_data.py kept only whole tumour (label > 0). This re-reads the label volumes,
applies the same crop, resampling and slice selection, and writes {split}_et.bin
(label 3, enhancing tumour) and, with --targets et tc, {split}_tc.bin (labels 2 and 3,
tumour core). As a check it rebuilds the whole-tumour mask the same way and asserts it
matches {split}_y.bin exactly, so the rows cannot drift.

    python scripts/prepare_labels.py [--tar ...] [--slices data/slices] [--out same] [--targets et tc]
"""
import argparse
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from prepare_data import CROP, ROOT, load_nii, split_of


def resample(mask, size):
    m = torch.from_numpy(mask[CROP, CROP].astype(np.float32)).permute(2, 0, 1)[:, None]
    return (F.interpolate(m, size=(size, size), mode="area") >= 0.5)[:, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=str(ROOT / "data/raw/Task01_BrainTumour.tar"))
    ap.add_argument("--slices", default=str(ROOT / "data/slices"), help="folder with the slice arrays")
    ap.add_argument("--out", default="", help="where to write the masks (default: --slices)")
    ap.add_argument("--targets", nargs="+", default=["et"], choices=["et", "tc"])
    a = ap.parse_args()
    out = Path(a.slices)
    dst = Path(a.out or a.slices)
    dst.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(out / "meta.json"))
    size = meta["size"]

    tf = tarfile.open(a.tar)
    members = {m.name: m for m in tf.getmembers() if m.isfile() and "/._" not in m.name}
    labels = json.loads(tf.extractfile(members["Task01_BrainTumour/dataset.json"]).read())["labels"]
    print("labels:", labels)
    assert labels["3"].lower().startswith("enhancing"), labels
    assert "non-enhancing" in labels["2"].lower(), labels

    import pandas as pd
    index = {s: pd.read_csv(out / f"{s}_index.csv") for s in ["train", "val", "test"]}
    ys = {s: np.memmap(out / f"{s}_y.bin", dtype=np.uint8, mode="r", shape=(meta["counts"][s], size, size))
          for s in index}
    files = {(s, t): open(dst / f"{s}_{t}.bin", "wb") for s in index for t in a.targets}
    label_of = {"et": lambda lab: lab == 3, "tc": lambda lab: (lab == 2) | (lab == 3)}
    pos = {s: 0 for s in index}
    for s in index:  # cases were written in sorted order within each split
        index[s]["order"] = np.arange(len(index[s]))
    cases = sorted(set().union(*[set(index[s].case) for s in index]))
    for i, case in enumerate(cases):
        s = split_of(case)
        rows = index[s][index[s].case == case]
        assert rows.order.iloc[0] == pos[s], (case, "rows out of order")
        lab, _ = load_nii(tf.extractfile(members[f"Task01_BrainTumour/labelsTr/{case}.nii.gz"]).read())
        zs = rows.z.to_numpy()
        wt = resample(lab > 0, size)[zs]
        assert np.array_equal(wt, ys[s][pos[s]:pos[s] + len(zs)].astype(bool)), (case, "whole tumour mismatch")
        for t in a.targets:
            m = resample(label_of[t](lab), size)[zs]
            files[(s, t)].write(np.ascontiguousarray(m.astype(np.uint8)).tobytes())
        pos[s] += len(zs)
        if i % 50 == 0:
            print(i, case, s, flush=True)
    for (s, t), f in files.items():
        f.close()
        assert pos[s] == meta["counts"][s], s
    print("done; every whole-tumour row matched")


if __name__ == "__main__":
    main()
