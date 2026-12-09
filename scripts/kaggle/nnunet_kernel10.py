"""Kaggle GPU notebook: round 10 nnU-Net runs (see Round 10 in PREREGISTRATION.md).

Two lanes, one per T4. A "train" job trains plain nnU-Net (N, nnUNetTrainer_BTA) or nnU-Net with
attention gates (NG, nnUNetTrainer_BTAG) for 100 epochs, both lanes at once, then predicts the
MSD test patients and three shifted test sets (35 fresh BraTS-Africa, the round 8 BraTS-SSA 60,
BraTS-PED 99). A "shift0" job predicts the shifted sets with round 9's run N0 (attached from the
bta-r9-nnunet output). Every prediction goes through the same crop, area resampling, slice
selection and orientation as that set's 2D data and is scored on the same pixels.

SESSION picks the jobs: 1 = (NG0, N1), 2 = (NG1, N2), 3 = (NG2, N0 on the shifted sets).
Output: /kaggle/working/runs/<run>/{test,test_tc,test_et,native,africa,ssa,ped}_metrics.csv,
gate_profile.csv for NG runs, training logs; the 2D meta files of the shifted sets.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

SMOKE = False  # True: 30 training cases, 2 epochs, 3 test patients per set (plumbing and timing only)
SESSION = 1
EPOCHS = 2 if SMOKE else 100  # as round 9's N0
LIMIT_H = 11.5
T0 = time.time()
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
W, BTA, NN = Path("/kaggle/working"), Path("/tmp/bta"), Path("/tmp/nn")
RAW, PRE, RES = NN / "raw" / "Dataset001_BTA", NN / "pre", W / "nnunet_results"
TEST_IN, TEST_LAB = NN / "imagesTs", NN / "labelsTs"
SETS = ["africa", "ssa", "ped"]
os.environ.update(nnUNet_raw=str(NN / "raw"), nnUNet_preprocessed=str(PRE), nnUNet_results=str(RES),
                  nnUNet_n_proc_DA="3", nnUNet_compile="f", BTA_EPOCHS=str(EPOCHS))
TRAINER = {"N": "nnUNetTrainer_BTA", "NG": "nnUNetTrainer_BTAG"}
NAME = {("N", 1): "r10_nnunet_s1", ("N", 2): "r10_nnunet_s2", ("NG", 0): "r10_nnunet_gated_s0",
        ("NG", 1): "r10_nnunet_gated_s1", ("NG", 2): "r10_nnunet_gated_s2"}
PLAN = {1: [[("train", "NG", 0)], [("train", "N", 1)]],
        2: [[("train", "NG", 1)], [("train", "N", 2)]],
        3: [[("train", "NG", 2)], [("shift0",)]]}
LANES = [[("train", "NG", 0)], [("train", "N", 1), ("shift0",)]] if SMOKE else PLAN[SESSION]
RESERVE_H = 0.5 if SMOKE else 1.6  # kept for predicting and scoring after training
pre_ok, shift_ok = threading.Event(), threading.Event()
SEG_OF = {}  # (set, case) -> label file


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), **kw)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.0f} min]", *a, flush=True)


def find_dir(test, root="/kaggle/input"):
    for r, dirs, files in os.walk(root):
        if test(Path(r), dirs, files):
            return Path(r)
    raise SystemExit(f"input not found under {root}")


def setup():
    code = find_dir(lambda r, d, f: r.name == "scripts" and "prepare_labels.py" in f).parent
    shutil.copytree(code, BTA, ignore=shutil.ignore_patterns("__pycache__"))
    assert (BTA / "scripts" / "kaggle" / "gated_unet3d.py").exists(), "stale code dataset"
    slices = find_dir(lambda r, d, f: "meta.json" in f and "test_x.bin" in f and "ssa" not in str(r))
    (BTA / "data" / "slices").mkdir(parents=True)
    for f in slices.iterdir():
        os.symlink(f, BTA / "data" / "slices" / f.name)
    sh([sys.executable, "-m", "pip", "install", "-q", "nnunetv2"], check=True)
    import nnunetv2
    dst = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer"
    for f in ["gated_unet3d.py", "nnunet_trainers.py"]:
        shutil.copy(BTA / "scripts" / "kaggle" / f, dst / f)
    sh(["nvidia-smi"])
    src = {"africa": find_dir(lambda r, d, f: r.name == "BraTS-Africa" and "95_Glioma" in d),
           "ssa": find_dir(lambda r, d, f: "brats2023-ssa" in str(r).lower() and any(x.startswith("BraTS-SSA-") for x in d)),
           "ped": find_dir(lambda r, d, f: any(x.startswith("BraTS-PED-") for x in d))}
    return slices, src


def convert_msd(slices):
    """MSD tar -> nnU-Net raw folders; test patients go to imagesTs/labelsTs (as round 9)."""
    import nibabel as nib
    import pandas as pd
    sys.path.insert(0, str(BTA / "scripts"))
    from prepare_data import split_of
    tar = Path("/tmp/msd.tar")
    log("downloading", URL)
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
        if SMOKE and len(splits[s]) >= {"train": 25, "val": 5, "test": 3}[s]:
            continue
        splits[s].append(case)
        img_dir, lab_dir = (TEST_IN, TEST_LAB) if s == "test" else (RAW / "imagesTr", RAW / "labelsTr")
        tmp.write_bytes(tf.extractfile(members[f"Task01_BrainTumour/imagesTr/{case}.nii.gz"]).read())
        img = nib.load(str(tmp))
        data = np.asarray(img.dataobj)
        for k, c in enumerate([0, 2, 3]):  # FLAIR, T1gd, T2w, as the 2D models
            nib.save(nib.Nifti1Image(data[..., c].astype(np.float32), img.affine), str(img_dir / f"{case}_{k:04d}.nii.gz"))
        (lab_dir / f"{case}.nii.gz").write_bytes(tf.extractfile(members[f"Task01_BrainTumour/labelsTr/{case}.nii.gz"]).read())
        if i % 50 == 0:
            log(i, case, s)
    assert set(splits["test"]) == set(test_cases) or SMOKE, "test patients differ from the 2D split"
    json.dump({"channel_names": {"0": "FLAIR", "1": "T1gd", "2": "T2w"},
               "labels": {"background": 0, "whole tumour": [1, 2, 3], "tumour core": [2, 3], "enhancing tumour": [3]},
               "regions_class_order": [1, 2, 3], "numTraining": len(splits["train"]) + len(splits["val"]),
               "file_ending": ".nii.gz"}, open(RAW / "dataset.json", "w"), indent=1)
    tmp.unlink()
    tar.unlink()
    return splits


def prepare_shift(src):
    """2D slices of each shifted set (scripts/prepare_ssa.py, as the 2D models see them), then the
    same cases as nnU-Net inputs: FLAIR (t2f), T1gd (t1c), T2w (t2w)."""
    import nibabel as nib
    import pandas as pd
    try:
        extra = {"africa": ["--require", "95_Glioma", "--exclude", "scripts/kaggle/ssa60_cases.csv"],
                 "ssa": [], "ped": ["--pattern", "BraTS-PED-*"]}
        for s in SETS:
            sh([sys.executable, "-u", "scripts/prepare_ssa.py", src[s], "--out", f"data/{s}_slices", *extra[s],
                *(["--limit", "3"] if SMOKE else [])], cwd=BTA, check=True,
               stdout=open(W / f"prepare_{s}.log", "w"), stderr=subprocess.STDOUT)
            meta = json.load(open(BTA / "data" / f"{s}_slices" / "meta.json"))
            log(s, meta["cases"], "cases, orientation", meta["orientation"])
            cases = sorted(set(pd.read_csv(BTA / "data" / f"{s}_slices" / "test_index.csv").case))
            dirs = {p.name: p for p in Path(src[s]).rglob("BraTS-*") if p.is_dir() and p.name in cases
                    and (s != "africa" or "95_Glioma" in str(p))}
            out = NN / "shift" / s
            out.mkdir(parents=True, exist_ok=True)
            for case in cases:
                d = dirs[case]
                for k, key in enumerate(["t2f", "t1c", "t2w"]):
                    f = next(p for p in d.iterdir() if p.name.endswith((f"-{key}.nii", f"-{key}.nii.gz")))
                    img = nib.load(str(f))
                    nib.save(nib.Nifti1Image(np.asarray(img.dataobj).astype(np.float32), img.affine),
                             str(out / f"{case}_{k:04d}.nii.gz"))
                SEG_OF[(s, case)] = next(p for p in d.iterdir() if p.name.endswith(("-seg.nii", "-seg.nii.gz")))
            shutil.copy(BTA / "data" / f"{s}_slices" / "meta.json", W / f"{s}_meta.json")
            shutil.copy(BTA / "data" / f"{s}_slices" / "test_index.csv", W / f"{s}_index.csv")
        shift_ok.set()
    except Exception as e:  # noqa: BLE001
        log("shifted sets failed:", repr(e))


def preprocess(splits):
    sh(["nnUNetv2_plan_and_preprocess", "-d", "1", "-c", "3d_fullres", "-np", "4", "--verify_dataset_integrity"],
       check=True)
    json.dump([{"train": splits["train"], "val": splits["val"]}], open(PRE / "Dataset001_BTA" / "splits_final.json", "w"))
    log("preprocessed")
    pre_ok.set()


def model_dir(trainer):
    return RES / "Dataset001_BTA" / f"{trainer}__nnUNetPlans__3d_fullres"


def train(arm, run, gpu):
    out = W / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    pre_ok.wait()
    left = LIMIT_H * 3600 - (time.time() - T0) - RESERVE_H * 3600
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log(f"gpu{gpu} training {run} for up to {left / 3600:.1f} h")
    p = subprocess.Popen(["nnUNetv2_train", "1", "3d_fullres", "0", "-tr", TRAINER[arm]], start_new_session=True, env=env,
                         stdout=open(out / "train_stdout.log", "w"), stderr=subprocess.STDOUT)
    try:
        p.wait(timeout=left)
    except subprocess.TimeoutExpired:
        log(f"gpu{gpu} {run}: training stopped by the time limit")
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(30)
        os.killpg(p.pid, signal.SIGKILL)
    fold = model_dir(TRAINER[arm]) / "fold_0"
    chk = "checkpoint_final.pth" if (fold / "checkpoint_final.pth").exists() else "checkpoint_latest.pth"
    for f in list(fold.glob("training_log*.txt")) + list(fold.glob("progress.png")):
        shutil.copy(f, out / f.name)
    times = [float(line.split("Epoch time:")[1].split("s")[0]) for f in fold.glob("training_log*.txt")
             for line in open(f) if "Epoch time:" in line]
    log(f"gpu{gpu} {run}: {len(times)} epochs, mean epoch {np.mean(times) if times else float('nan'):.0f} s, using {chk}")
    (out / "config.json").write_text(json.dumps({"model": f"nnU-Net v2 3d_fullres, {TRAINER[arm]}", "epochs": EPOCHS,
                                                 "epochs_done": len(times), "checkpoint": chk,
                                                 "channels": ["FLAIR", "T1gd", "T2w"]}))
    return model_dir(TRAINER[arm]), chk


def predict(mdir, chk, inp, outp, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    t = time.time()
    sh(["nnUNetv2_predict_from_modelfolder", "-i", inp, "-o", outp, "-m", mdir, "-f", "0", "-chk", chk,
        "-npp", "2", "-nps", "2"], check=True, env=env, stdout=subprocess.DEVNULL)
    log(f"gpu{gpu} predicted {len(list(Path(outp).glob('*.nii.gz')))} cases from {inp} in {(time.time() - t) / 60:.1f} min")


def score(pred, run, which):
    """which: "test" (MSD, three regions plus native 3D Dice) or a shifted set (whole tumour)."""
    import nibabel as nib
    import pandas as pd
    sys.path[:0] = [str(BTA), str(BTA / "scripts")]
    from prepare_labels import resample
    from prepare_ssa import dihedral
    from seg.metrics import error_patterns, volume_metrics
    sl = BTA / "data" / ("slices" if which == "test" else f"{which}_slices")
    meta = json.load(open(sl / "meta.json"))
    size, spacing, orient = meta["size"], tuple(meta["spacing_mm"][::-1]), meta.get("orientation", 0)
    index = pd.read_csv(sl / "test_index.csv")
    index["row"] = np.arange(len(index))
    y = np.memmap(sl / "test_y.bin", dtype=np.uint8, mode="r", shape=(meta["counts"]["test"], size, size))
    regions = ({"wt": lambda l: l > 0, "tc": lambda l: (l == 2) | (l == 3), "et": lambda l: l == 3}
               if which == "test" else {"wt": lambda l: l > 0})
    rows, native = {r: [] for r in regions}, []
    for f in sorted(Path(pred).glob("*.nii.gz")):
        case = f.name[:-7]
        p = np.asarray(nib.load(str(f)).dataobj).astype(np.uint8)
        lab_file = TEST_LAB / f.name if which == "test" else SEG_OF[(which, case)]
        lab = np.asarray(nib.load(str(lab_file)).dataobj).astype(np.uint8)
        assert p.shape == lab.shape == (240, 240, 155), (case, p.shape, lab.shape)
        g = index[index.case == case].sort_values("z")
        zs, rr = g.z.to_numpy(), g.row.to_numpy()
        nat = {"case": case}
        for r, fn in regions.items():
            p2 = dihedral(resample(fn(p), size)[zs], orient)
            t2 = dihedral(resample(fn(lab), size)[zs], orient)
            if r == "wt":
                assert np.array_equal(t2, y[rr].astype(bool)), (which, case, "whole tumour rows do not match the 2D data")
            rows[r].append({"case": case, **volume_metrics(p2, t2, spacing), **error_patterns(p2, t2, spacing)})
            a, b = fn(p), fn(lab)
            nat[f"dice_{r}"] = 1.0 if a.sum() + b.sum() == 0 else 2 * (a & b).sum() / (a.sum() + b.sum())
        native.append(nat)
    out = W / "runs" / run
    out.mkdir(parents=True, exist_ok=True)
    for r in regions:
        name = f"{which}_metrics.csv" if r == "wt" else f"test_{r}_metrics.csv"
        pd.DataFrame(rows[r]).to_csv(out / name, index=False)
    pd.DataFrame(native).to_csv(out / ("native_metrics.csv" if which == "test" else f"{which}_native_metrics.csv"), index=False)
    log(f"{run} {which}: 128 px whole-tumour Dice {pd.DataFrame(rows['wt']).dice.mean():.4f} over {len(native)} patients")


def gate_probe(mdir, chk, run, gpu, n=20):
    """Descriptive: the finest gate's mean value inside the tumour and at 0-5, 5-15 and >15 mm from it,
    on a 128 voxel cube around the tumour of the first n MSD test patients (nnU-Net preprocessing)."""
    import pandas as pd
    import torch
    from scipy.ndimage import distance_transform_edt
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.training.nnUNetTrainer.gated_unet3d import finest_gate
    torch.cuda.set_device(gpu)
    pr = nnUNetPredictor(device=torch.device("cuda", gpu))
    pr.initialize_from_trained_model_folder(str(mdir), (0,), chk)
    net = pr.network
    net.load_state_dict(pr.list_of_parameters[0])
    net.to(pr.device)
    net.eval()
    net.decoder.deep_supervision = False
    gate = finest_gate(net)
    gate.keep = True
    prep = pr.configuration_manager.preprocessor_class(verbose=False)
    rows = []
    for case in sorted(f.name[:-7] for f in TEST_LAB.glob("*.nii.gz"))[:n]:
        imgs = [str(TEST_IN / f"{case}_{k:04d}.nii.gz") for k in range(3)]
        data, seg, _ = prep.run_case(imgs, str(TEST_LAB / f"{case}.nii.gz"), pr.plans_manager,
                                     pr.configuration_manager, pr.dataset_json)
        pad = [(0, 0)] + [(0, max(0, 128 - s)) for s in data.shape[1:]]
        data, seg = np.pad(data, pad), np.pad(seg, pad, constant_values=-1)
        tum = seg[0] > 0
        c = np.round(np.argwhere(tum).mean(0)).astype(int)
        lo = [min(max(0, ci - 64), s - 128) for ci, s in zip(c, tum.shape)]
        cut = tuple(slice(l, l + 128) for l in lo)
        with torch.no_grad(), torch.autocast("cuda"):
            net(torch.from_numpy(np.ascontiguousarray(data[(slice(None),) + cut]))[None].float().to(pr.device))
        a = gate.last_alpha[0, 0].float().cpu().numpy()
        t, brain = tum[cut], seg[0][cut] >= 0
        dist = distance_transform_edt(~t)
        bins = {"in_tumour": t, "0_5mm": brain & ~t & (dist <= 5), "5_15mm": brain & (dist > 5) & (dist <= 15),
                "beyond_15mm": brain & (dist > 15)}
        rows += [{"model": run, "case": case, "bin": k, "n": int(m.sum()), "mean": float(a[m].mean()) if m.any() else np.nan}
                 for k, m in bins.items()]
    df = pd.DataFrame(rows)
    df.to_csv(W / "runs" / run / "gate_profile.csv", index=False)
    log(run, "finest gate:", df.groupby("bin")["mean"].mean().round(3).to_dict())


def lane(gpu, jobs):
    for job in jobs:
        try:
            if job[0] == "train":
                arm, s = job[1], job[2]
                run = NAME[(arm, s)]
                mdir, chk = train(arm, run, gpu)
                sets = [("test", TEST_IN)] + [(x, NN / "shift" / x) for x in SETS]
            else:
                run = "r9_nnunet"
                mdir = find_dir(lambda r, d, f: r.name.startswith("nnUNetTrainer_BTA__") and "plans.json" in f)
                chk = "checkpoint_final.pth"
                sets = [(x, NN / "shift" / x) for x in SETS]
            for which, inp in sets:
                if which != "test":
                    shift_ok.wait(timeout=max(1, LIMIT_H * 3600 - (time.time() - T0) - 1800))
                    if not shift_ok.is_set():
                        log(f"gpu{gpu} {run}: shifted sets not ready, skipped")
                        break
                outp = NN / "pred" / run / which
                predict(mdir, chk, inp, outp, gpu)
                score(outp, run, which)
            if job[0] == "train" and job[1] == "NG":
                gate_probe(mdir, chk, run, gpu, n=3 if SMOKE else 20)
        except Exception as e:  # noqa: BLE001
            log(f"gpu{gpu} job {job} failed:", repr(e))
            import traceback
            traceback.print_exc()


def main():
    (W / "runs").mkdir(exist_ok=True)
    slices, src = setup()
    shift = threading.Thread(target=prepare_shift, args=(src,))
    shift.start()
    lanes = [threading.Thread(target=lane, args=(g, jobs)) for g, jobs in enumerate(LANES)]
    for t in lanes:
        t.start()
    try:
        preprocess(convert_msd(slices))
    except Exception as e:  # noqa: BLE001
        log("MSD conversion or preprocessing failed:", repr(e))
        pre_ok.set()  # release the lanes; their training then fails and is reported
    for t in lanes + [shift]:
        t.join()
    shutil.rmtree(NN / "pred", ignore_errors=True)
    for d in sorted((W / "runs").iterdir()):
        log(d.name, sorted(p.name for p in d.iterdir()))
    log(f"done in {(time.time() - T0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
