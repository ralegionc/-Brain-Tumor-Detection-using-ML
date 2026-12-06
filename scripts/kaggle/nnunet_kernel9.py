"""Kaggle GPU notebook: round 9 arm N, the nnU-Net reference (see Round 9 in PREREGISTRATION.md).

nnU-Net v2, 3d_fullres, region-based (whole tumour, tumour core, enhancing tumour), inputs FLAIR,
T1gd and T2w, trained on the round 1 training patients with the validation patients as its
validation fold, one seed. The test patients are predicted at 1 mm and then put through the same
crop, area resampling and slice selection as the 2D data, so they are scored on the same pixels.
Output: /kaggle/working/runs/r9_nnunet/{test,test_tc,test_et,native}_metrics.csv, the training log.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np

SMOKE = False  # True: 30 training cases, 2 epochs, 3 test patients (plumbing and timing only)
EPOCHS = 2 if SMOKE else 100  # fixed in the round 9 addendum from the smoke run's timing
LIMIT_H = 11.5
T0 = time.time()
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
W, BTA, NN = Path("/kaggle/working"), Path("/tmp/bta"), Path("/tmp/nn")
RAW, PRE, RES = NN / "raw" / "Dataset001_BTA", NN / "pre", W / "nnunet_results"
OUT = W / "runs" / "r9_nnunet"
TEST_IN, TEST_LAB, PRED = NN / "imagesTs", NN / "labelsTs", NN / "pred"
os.environ.update(nnUNet_raw=str(NN / "raw"), nnUNet_preprocessed=str(PRE), nnUNet_results=str(RES),
                  nnUNet_n_proc_DA="4", nnUNet_compile="f", BTA_EPOCHS=str(EPOCHS))

TRAINER = '''import os
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_BTA(nnUNetTrainer):
    """Round 9: a fixed number of epochs, a checkpoint every 5 epochs, no fold validation at the end
    (the test set is scored separately)."""

    # nnU-Net records its constructor's arguments by name, so __init__ is left alone; the epoch count
    # is set before initialize() builds the learning-rate schedule from it
    def initialize(self):
        self.num_epochs = int(os.environ["BTA_EPOCHS"])
        self.save_every = 5
        super().initialize()

    def perform_actual_validation(self, save_probabilities=False):
        self.print_to_log_file("fold validation skipped")
'''


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), **kw)


def find_dir(test):
    for root, dirs, files in os.walk("/kaggle/input"):
        if test(Path(root), dirs, files):
            return Path(root)
    raise SystemExit("input not found")


def setup():
    code = find_dir(lambda r, d, f: r.name == "scripts" and "prepare_labels.py" in f).parent
    shutil.copytree(code, BTA, ignore=shutil.ignore_patterns("__pycache__"))
    slices = find_dir(lambda r, d, f: "meta.json" in f and "test_x.bin" in f and "ssa" not in str(r))
    sh([sys.executable, "-m", "pip", "install", "-q", "nnunetv2"], check=True)
    import nnunetv2
    dst = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "nnUNetTrainer_BTA.py"
    dst.write_text(TRAINER)
    sh(["nvidia-smi"])
    return slices


def convert(slices):
    """MSD tar -> nnU-Net raw folders; test patients go to imagesTs/labelsTs."""
    import nibabel as nib
    import pandas as pd
    sys.path.insert(0, str(BTA / "scripts"))
    from prepare_data import split_of
    tar = Path("/tmp/msd.tar")
    if not tar.exists():
        print("downloading", URL, flush=True)
        with urllib.request.urlopen(URL) as r, open(tar, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
    test_cases = sorted(set(pd.read_csv(slices / "test_index.csv").case))
    for d in [RAW / "imagesTr", RAW / "labelsTr", TEST_IN, TEST_LAB]:
        d.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "val": [], "test": []}
    tf = tarfile.open(tar)
    members = {m.name: m for m in tf.getmembers() if m.isfile() and "/._" not in m.name}
    cases = sorted(Path(n).name[:-7] for n in members if "/imagesTr/" in n and n.endswith(".nii.gz"))
    tmp = Path("/tmp/case.nii.gz")
    for i, case in enumerate(cases):
        s = split_of(case)
        if SMOKE and ((s == "test" and len(splits["test"]) >= 3) or (s != "test" and len(splits[s]) >= {"train": 25, "val": 5}[s])):
            continue
        splits[s].append(case)
        img_dir, lab_dir = (TEST_IN, TEST_LAB) if s == "test" else (RAW / "imagesTr", RAW / "labelsTr")
        tmp.write_bytes(tf.extractfile(members[f"Task01_BrainTumour/imagesTr/{case}.nii.gz"]).read())
        img = nib.load(str(tmp))
        data = np.asarray(img.dataobj)
        for k, c in enumerate([0, 2, 3]):  # FLAIR, T1gd, T2w, as the 2D models
            nib.save(nib.Nifti1Image(data[..., c].astype(np.float32), img.affine), str(img_dir / f"{case}_{k:04d}.nii.gz"))
        lab = tf.extractfile(members[f"Task01_BrainTumour/labelsTr/{case}.nii.gz"]).read()
        (lab_dir / f"{case}.nii.gz").write_bytes(lab)
        if i % 50 == 0:
            print(i, case, s, f"{(time.time() - T0) / 60:.0f} min", flush=True)
    assert set(splits["test"]) == set(test_cases) or SMOKE, "test patients differ from the 2D split"
    json.dump({"channel_names": {"0": "FLAIR", "1": "T1gd", "2": "T2w"},
               "labels": {"background": 0, "whole tumour": [1, 2, 3], "tumour core": [2, 3], "enhancing tumour": [3]},
               "regions_class_order": [1, 2, 3], "numTraining": len(splits["train"]) + len(splits["val"]),
               "file_ending": ".nii.gz"}, open(RAW / "dataset.json", "w"), indent=1)
    tmp.unlink()
    tar.unlink()  # 7.6 GB; everything needed is converted
    return splits


def train(splits):
    sh(["nnUNetv2_plan_and_preprocess", "-d", "1", "-c", "3d_fullres", "-np", "4", "--verify_dataset_integrity"],
       check=True)
    json.dump([{"train": splits["train"], "val": splits["val"]}], open(PRE / "Dataset001_BTA" / "splits_final.json", "w"))
    print("preprocessed after", f"{(time.time() - T0) / 60:.0f} min", flush=True)
    left = LIMIT_H * 3600 - (time.time() - T0) - (0.4 if SMOKE else 1.6) * 3600  # keep time to predict and score
    p = subprocess.Popen(["nnUNetv2_train", "1", "3d_fullres", "0", "-tr", "nnUNetTrainer_BTA"], start_new_session=True)
    try:
        p.wait(timeout=left)
    except subprocess.TimeoutExpired:
        print("training stopped by the time limit", flush=True)
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(30)
        os.killpg(p.pid, signal.SIGKILL)
    fold = next(RES.rglob("fold_0"))
    chk = "checkpoint_final.pth" if (fold / "checkpoint_final.pth").exists() else "checkpoint_latest.pth"
    print("using", chk, flush=True)
    for f in fold.glob("training_log*.txt"):
        shutil.copy(f, OUT / f.name)
    shutil.copy(fold / "progress.png", OUT / "progress.png") if (fold / "progress.png").exists() else None
    return chk


def predict(chk):
    sh(["nnUNetv2_predict", "-i", TEST_IN, "-o", PRED, "-d", "1", "-c", "3d_fullres", "-f", "0",
        "-tr", "nnUNetTrainer_BTA", "-chk", chk, "-npp", "2", "-nps", "2"], check=True)


def score(slices):
    """Predictions and truth through the 2D pipeline (crop, area resampling per region, the stored
    slice rows), scored with seg.metrics; plus plain 3D Dice at 1 mm."""
    import nibabel as nib
    import pandas as pd
    sys.path.insert(0, str(BTA))
    sys.path.insert(0, str(BTA / "scripts"))
    from prepare_labels import resample
    from seg.metrics import error_patterns, volume_metrics
    meta = json.load(open(slices / "meta.json"))
    size, spacing = meta["size"], tuple(meta["spacing_mm"][::-1])
    index = pd.read_csv(slices / "test_index.csv")
    index["row"] = np.arange(len(index))
    y = np.memmap(slices / "test_y.bin", dtype=np.uint8, mode="r", shape=(meta["counts"]["test"], size, size))
    regions = {"wt": lambda l: l > 0, "tc": lambda l: (l == 2) | (l == 3), "et": lambda l: l == 3}
    rows = {r: [] for r in regions}
    native = []
    for f in sorted(PRED.glob("*.nii.gz")):
        case = f.name[:-7]
        pred = np.asarray(nib.load(str(f)).dataobj).astype(np.uint8)
        lab = np.asarray(nib.load(str(TEST_LAB / f.name)).dataobj).astype(np.uint8)
        assert pred.shape == lab.shape == (240, 240, 155), (case, pred.shape)
        g = index[index.case == case].sort_values("z")
        zs, rr = g.z.to_numpy(), g.row.to_numpy()
        nat = {"case": case}
        for r, fn in regions.items():
            p2, t2 = resample(fn(pred), size)[zs], resample(fn(lab), size)[zs]
            if r == "wt":
                assert np.array_equal(t2, y[rr].astype(bool)), (case, "whole tumour rows do not match the 2D data")
            rows[r].append({"case": case, **volume_metrics(p2, t2, spacing), **error_patterns(p2, t2, spacing)})
            a, b = fn(pred), fn(lab)
            nat[f"dice_{r}"] = 1.0 if a.sum() + b.sum() == 0 else 2 * (a & b).sum() / (a.sum() + b.sum())
        native.append(nat)
        print(case, {k: round(v, 3) for k, v in nat.items() if k != "case"}, flush=True)
    for r in regions:
        pd.DataFrame(rows[r]).to_csv(OUT / ("test_metrics.csv" if r == "wt" else f"test_{r}_metrics.csv"), index=False)
    pd.DataFrame(native).to_csv(OUT / "native_metrics.csv", index=False)
    print("128 px whole-tumour Dice", round(pd.DataFrame(rows["wt"]).dice.mean(), 4), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    slices = setup()
    splits = convert(slices)
    print({k: len(v) for k, v in splits.items()}, flush=True)
    json.dump(splits, open(OUT / "splits.json", "w"), indent=1)
    chk = train(splits)
    t = time.time()
    predict(chk)
    print(f"predicted {len(list(PRED.glob('*.nii.gz')))} test patients in {(time.time() - t) / 60:.1f} min", flush=True)
    score(slices)
    (OUT / "config.json").write_text(json.dumps({"model": "nnU-Net v2 3d_fullres", "epochs": EPOCHS, "checkpoint": chk,
                                                 "channels": ["FLAIR", "T1gd", "T2w"]}))
    print(f"done in {(time.time() - T0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
