"""Kaggle GPU notebook: round 9 2D arms (see Round 9 in PREREGISTRATION.md).

At the start three CPU jobs run in the background: the MSD tar is downloaded and the tumour-core
and enhancing masks are written next to the slice arrays (scripts/prepare_labels.py), and the
round 8 BraTS-SSA 60 and the 35 fresh BraTS-Africa gliomas are prepared (scripts/prepare_ssa.py).
Two lanes, one per T4, then take jobs in order: the new training runs (A averaged slices, F gates
with a floor, RP/RG/RS three-region models; three seeds each; the region runs wait for the masks),
then every arm on fresh BraTS-Africa (the reused round 4, 5 and 8 weights included), the new arms
on BraTS-SSA, F's gate profile and F's planting grid, and A's planting grid if time is left.
Output: /kaggle/working/runs/r9_* and africa/ssa files in the reused run folders,
plants/plants_{F,A}.csv, round9/gate_profile.csv, africa_meta.json, africa_index.csv.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

LIMIT_H = 11.5
SMOKE = False  # True: 60 steps per run, 3 test patients, 1 planting recipient (checks the plumbing only)
T0 = time.time()
W, BTA = Path("/kaggle/working"), Path("/tmp/bta")
os.environ["TORCH_HOME"] = "/tmp/torch"
URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar"
TRAIN = ["--steps", "60", "--warmup", "10", "--eval-limit", "3"] if SMOKE else ["--steps", "24500", "--warmup", "300"]
ARMS = {"A": ("r9_vgg16_plain_dice_bce_s{}_c1g4_savg", ["--context", "1", "--context-gap", "4", "--slice-attn", "--slice-avg"], 115),
        "F": ("r9_vgg16_ag_dice_bce_s{}_gsup_floor20", ["--attention", "--gate-sup", "0.25", "--gate-floor", "0.2"], 55),
        "RP": ("r9_reg_vgg16_plain_dice_bce_s{}", ["--target", "reg"], 55),
        "RG": ("r9_reg_vgg16_ag_dice_bce_s{}", ["--target", "reg", "--attention"], 60),
        "RS": ("r9_reg_vgg16_ag_dice_bce_s{}_gsup", ["--target", "reg", "--attention", "--gate-sup", "0.25"], 60)}
REUSED = {"P": "r4_vgg16_plain_dice_bce_s{}", "G": "r4_vgg16_ag_dice_bce_s{}", "C": "r5_vgg16_plain_dice_bce_s{}_c1",
          "M": "r8_vgg16_plain_dice_bce_s{}_mirror", "Z": "r8_vgg16_plain_dice_bce_s{}_c1g4_sattn",
          "S": "r8_vgg16_ag_dice_bce_s{}_gsup"}
runs_of = lambda pat: [pat.format(s) for s in range(3)]
NEW = {k: runs_of(v[0]) for k, v in ARMS.items()}
REGION = {r for k in ("RP", "RG", "RS") for r in NEW[k]}

# (name, kind, runs it waits for, command or extra arguments, estimated minutes on a T4)
QUEUE = []
for s, arm in [(0, "A"), (1, "A"), (0, "F"), (1, "F"), (2, "F"), (2, "A"), (0, "RP"), (0, "RG"), (0, "RS"),
               (1, "RP"), (1, "RG"), (1, "RS"), (2, "RP"), (2, "RG"), (2, "RS")]:
    QUEUE.append((NEW[arm][s], "train", [], ARMS[arm][1], ARMS[arm][2]))
every_new = sum(NEW.values(), [])
every = [r for pat in REUSED.values() for r in runs_of(pat)] + every_new
QUEUE += [("africa", "extra", every_new, ["scripts/round8_extras.py", "africa", *every], 25),
          ("ssa", "extra", every_new, ["scripts/round8_extras.py", "ssa", *every_new], 20),
          ("gate_profile", "extra", NEW["F"], ["scripts/gate_probe.py", "2", "--intact-only", "--profile",
                                               "results/round9/gate_profile.csv", "--models", *NEW["F"]], 10),
          ("plants_F", "plant", NEW["F"], ["--pattern", ARMS["F"][0]], 90),
          ("plants_A", "plant", NEW["A"], ["--pattern", ARMS["A"][0]], 100)]


def find_dir(test):
    for root, dirs, files in os.walk("/kaggle/input"):
        if test(Path(root), dirs, files):
            return Path(root)
    raise SystemExit("input not found")


prep = {}


def prepare_labels(log):
    """Download the MSD tar and write {split}_tc.bin and {split}_et.bin into data/slices."""
    tar, ok = Path("/tmp/msd.tar"), False
    try:
        with open(log, "w") as f:
            print("downloading", URL, file=f, flush=True)
            with urllib.request.urlopen(URL) as r, open(tar, "wb") as g:
                shutil.copyfileobj(r, g, 1 << 24)
            r = subprocess.run([sys.executable, "-u", "scripts/prepare_labels.py", "--tar", str(tar), "--slices",
                                "data/slices", "--targets", "et", "tc"], cwd=BTA, stdout=f, stderr=subprocess.STDOUT)
            ok = r.returncode == 0
    except Exception as e:  # noqa: BLE001
        print("label preparation failed:", e, flush=True)
    finally:
        tar.unlink(missing_ok=True)
        (BTA / ("LABELS_OK" if ok else "LABELS_FAILED")).touch()


def setup():
    code = find_dir(lambda r, d, f: r.name == "scripts" and "round8_extras.py" in f).parent
    slices = find_dir(lambda r, d, f: "meta.json" in f and "test_x.bin" in f and "ssa" not in str(r))
    ssa = find_dir(lambda r, d, f: "brats2023-ssa" in str(r).lower() and any(x.startswith("BraTS-SSA-") for x in d))
    africa = find_dir(lambda r, d, f: r.name == "BraTS-Africa" and "95_Glioma" in d)
    shutil.copytree(code, BTA, ignore=shutil.ignore_patterns("__pycache__"))
    assert "--gate-floor" in (BTA / "seg" / "train.py").read_text(), "stale code dataset"
    (BTA / "data" / "slices").mkdir(parents=True)  # a real folder, so the new masks can sit beside the links
    for f in slices.iterdir():
        os.symlink(f, BTA / "data" / "slices" / f.name)
    (W / "runs").mkdir(exist_ok=True)
    os.symlink(W / "runs", BTA / "runs")
    (BTA / "results").mkdir(exist_ok=True)
    for sub, link in [("plants", "round6"), ("round9", "round9")]:
        (W / sub).mkdir(exist_ok=True)
        os.symlink(W / sub, BTA / "results" / link)
    for pat in REUSED.values():  # weights from the round 4, 5 and 8 notebook outputs, linked in
        for name in runs_of(pat):
            src = find_dir(lambda r, d, f, n=name: r.name == n and "final.pt" in f)
            (W / "runs" / name).mkdir(exist_ok=True)
            for f in ["final.pt", "config.json"]:
                if not (W / "runs" / name / f).exists() and (src / f).exists():
                    os.symlink(src / f, W / "runs" / name / f)
            if not (W / "runs" / name / "config.json").exists():  # older outputs may lack it
                cfg = {"encoder": "vgg16", "attention": "_ag_" in name, "context": 1 if name.endswith("_c1") else 0}
                (W / "runs" / name / "config.json").write_text(json.dumps(cfg))
    threading.Thread(target=prepare_labels, args=(W / "prepare_labels.log",), daemon=True).start()
    for key, src, extra in [("ssa", ssa, []),
                            ("africa", africa, ["--require", "95_Glioma", "--exclude", "scripts/kaggle/ssa60_cases.csv"])]:
        prep[key] = subprocess.Popen([sys.executable, "-u", "scripts/prepare_ssa.py", str(src), "--out",
                                      f"data/{key}_slices", *extra], cwd=BTA,
                                     stdout=open(W / f"prepare_{key}.log", "w"), stderr=subprocess.STDOUT)
    subprocess.run(["nvidia-smi"])


lock, todo = threading.Lock(), list(QUEUE)


def run(cmd, log, env):
    with open(log, "a") as f:
        r = subprocess.run(cmd, cwd=BTA, stdout=f, stderr=subprocess.STDOUT, env=env)
    tail = Path(log).read_text().strip().splitlines()[-3:]
    return r.returncode, tail


def wait_for(runs):
    """True once every run is finished; False if one failed."""
    dirs = [W / "runs" / r for r in runs]
    while any(not (d / "final.pt").exists() and not (d / "FAILED").exists() for d in dirs):
        time.sleep(60)
    return not any((d / "FAILED").exists() for d in dirs)


def lane(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    while True:
        with lock:
            if not todo:
                return
            name, kind, needs, args, est = todo.pop(0)
        if (time.time() - T0) / 60 + est * 1.15 > LIMIT_H * 60:
            print(f"[gpu{gpu}] no time left for {name}", flush=True)
            continue
        if needs and not wait_for(needs) and kind != "extra":  # extras run on whatever finished
            print(f"[gpu{gpu}] skip {name}: a run it needs failed", flush=True)
            continue
        t = time.time()
        print(f"[gpu{gpu}] start {name}", flush=True)
        if kind == "train":
            d = W / "runs" / name
            if (d / "test_metrics.csv").exists():
                continue
            if name in REGION:
                while not any((BTA / f).exists() for f in ("LABELS_OK", "LABELS_FAILED")):
                    time.sleep(30)
                if (BTA / "LABELS_FAILED").exists():
                    print(f"[gpu{gpu}] skip {name}: the region masks failed", flush=True)
                    continue
            d.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "seg.train", "--encoder", "vgg16", "--loss", "dice_bce",
                   "--seed", name.split("_s")[1][0], "--val-every", "500", "--ckpt-every", "1000", "--threads", "2",
                   "--amp", "--ram", "--out", f"runs/{name}", *TRAIN, *args]
            code, tail = run(cmd, d / "stdout.log", env)
            if code != 0:
                (d / "FAILED").touch()
        elif kind == "plant":
            code, tail = run([sys.executable, "-u", "scripts/plant.py", "--seeds", "0", "1", "2", "--threads", "2",
                              "--out", f"{name}.csv", *args, *(["--limit", "1"] if SMOKE else [])],
                             W / "plants" / f"{name}.log", env)
        else:
            if name in prep:
                prep[name].wait()
                if prep[name].returncode != 0:
                    print(f"[gpu{gpu}] preparing {name} failed, skip", flush=True)
                    continue
            code, tail = run([sys.executable, "-u", *args], W / "round9" / f"{name}.log", env)
        print(f"[gpu{gpu}] {name} exit {code} after {(time.time() - t) / 60:.1f} min (estimate {est:.0f})",
              *tail, sep="\n  ", flush=True)


def main():
    setup()
    lanes = [threading.Thread(target=lane, args=(g,)) for g in range(2)]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    for key, p in prep.items():
        p.wait()
        d = BTA / "data" / f"{key}_slices"
        if (d / "meta.json").exists():
            shutil.copy(d / "meta.json", W / f"{key}_meta.json")
            shutil.copy(d / "test_index.csv", W / f"{key}_index.csv")
    for pat in REUSED.values():  # the reused weights were only linked in; keep them out of the output
        for name in runs_of(pat):
            for f in ["final.pt", "config.json"]:
                p = W / "runs" / name / f
                if p.is_symlink():
                    p.unlink()
    done = sorted(p.name for p in (W / "runs").iterdir() if (p / "test_metrics.csv").exists())
    print(f"finished {len(done)} runs in {(time.time() - T0) / 3600:.2f} h:", *done, sep="\n  ")
    print("plants:", *sorted(p.name for p in (W / "plants").glob("plants_*.csv")))


if __name__ == "__main__":
    main()
