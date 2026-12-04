"""Kaggle GPU notebook: round 8 (see Round 8 in PREREGISTRATION.md).

At the start a CPU process prepares the BraTS-SSA test set (scripts/prepare_ssa.py). Two lanes, one
per T4, then take jobs in order: the nine new training runs (arms M, Z and S, three seeds each),
then the extra evaluations: every arm on BraTS-SSA (the reused round 4 and 5 weights included),
arm M with its mirror blocks off, arm Z's slice weights, the gate profile of arms G and S, and the
round 6 planting grid for arms M, S and Z. A job waits for the runs it needs. Finished runs found
in an attached earlier version are carried over.
Output: /kaggle/working/runs/r8_* and the extra files in the reused run folders, plants/plants_{M,S,Z}.csv,
round8/gate_profile.csv, ssa_meta.json.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

LIMIT_H = 11.5
SMOKE = False  # True: 60 steps per run, 3 test patients, 1 planting recipient (checks the plumbing only)
T0 = time.time()
W, BTA = Path("/kaggle/working"), Path("/tmp/bta")
os.environ["TORCH_HOME"] = "/tmp/torch"
TRAIN = ["--steps", "60", "--warmup", "10", "--eval-limit", "3"] if SMOKE else ["--steps", "24500", "--warmup", "300"]
ARMS = {"M": ("r8_vgg16_plain_dice_bce_s{}_mirror", ["--mirror"], 60),
        "Z": ("r8_vgg16_plain_dice_bce_s{}_c1g4_sattn", ["--context", "1", "--context-gap", "4", "--slice-attn"], 130),
        "S": ("r8_vgg16_ag_dice_bce_s{}_gsup", ["--attention", "--gate-sup", "0.25"], 60)}
REUSED = {"P": "r4_vgg16_plain_dice_bce_s{}", "G": "r4_vgg16_ag_dice_bce_s{}", "C": "r5_vgg16_plain_dice_bce_s{}_c1"}
runs_of = lambda pat: [pat.format(s) for s in range(3)]
NEW = {k: runs_of(v[0]) for k, v in ARMS.items()}

# (name, kind, runs it waits for, command or extra arguments, estimated minutes on a T4)
QUEUE = []
for s, arm in [(0, "Z"), (1, "Z"), (0, "M"), (0, "S"), (2, "Z"), (1, "M"), (1, "S"), (2, "M"), (2, "S")]:
    QUEUE.append((NEW[arm][s], "train", [], ARMS[arm][1], ARMS[arm][2]))
every = [r for pat in REUSED.values() for r in runs_of(pat)] + [r for v in NEW.values() for r in v]
QUEUE += [("ssa", "extra", sum(NEW.values(), []), ["scripts/round8_extras.py", "ssa", *every], 40),
          ("mirror_off", "extra", NEW["M"], ["scripts/round8_extras.py", "mirror_off", *NEW["M"]], 15),
          ("slice_weights", "extra", NEW["Z"], ["scripts/round8_extras.py", "slice_weights", *NEW["Z"]], 10),
          ("gate_profile", "extra", NEW["S"], ["scripts/gate_probe.py", "2", "--intact-only", "--profile",
                                               "results/round8/gate_profile.csv", "--models",
                                               *runs_of(REUSED["G"]), *NEW["S"]], 20),
          ("plants_M", "plant", NEW["M"], ["--pattern", ARMS["M"][0]], 90),
          ("plants_S", "plant", NEW["S"], ["--pattern", ARMS["S"][0]], 90),
          ("plants_Z", "plant", NEW["Z"], ["--pattern", ARMS["Z"][0]], 150)]


def find_dir(test):
    for root, dirs, files in os.walk("/kaggle/input"):
        if test(Path(root), dirs, files):
            return Path(root)
    raise SystemExit("input not found")


prep = None


def setup():
    global prep
    code = find_dir(lambda r, d, f: r.name == "scripts" and "round8_extras.py" in f).parent
    slices = find_dir(lambda r, d, f: "meta.json" in f and "test_x.bin" in f and "ssa" not in str(r))
    ssa = find_dir(lambda r, d, f: any(x.startswith("BraTS-SSA-") for x in d))
    shutil.copytree(code, BTA, ignore=shutil.ignore_patterns("__pycache__"))
    assert "--slice-attn" in (BTA / "seg" / "train.py").read_text(), "stale code dataset"
    (BTA / "data").mkdir(exist_ok=True)
    os.symlink(slices, BTA / "data" / "slices")
    (W / "runs").mkdir(exist_ok=True)
    os.symlink(W / "runs", BTA / "runs")
    (BTA / "results").mkdir(exist_ok=True)
    for sub, link in [("plants", "round6"), ("round8", "round8")]:
        (W / sub).mkdir(exist_ok=True)
        os.symlink(W / sub, BTA / "results" / link)
    for pat in REUSED.values():  # weights from the round 4 and 5 notebook outputs, linked in
        for name in runs_of(pat):
            src = find_dir(lambda r, d, f, n=name: r.name == n and "final.pt" in f)
            (W / "runs" / name).mkdir(exist_ok=True)
            for f in ["final.pt", "config.json"]:
                if not (W / "runs" / name / f).exists() and (src / f).exists():
                    os.symlink(src / f, W / "runs" / name / f)
            if not (W / "runs" / name / "config.json").exists():  # older outputs may lack it
                cfg = {"encoder": "vgg16", "attention": "_ag_" in name, "context": 1 if name.endswith("_c1") else 0}
                (W / "runs" / name / "config.json").write_text(json.dumps(cfg))
    for root, dirs, files in os.walk("/kaggle/input"):  # resume from an earlier version's output
        r = Path(root)
        if "test_metrics.csv" in files and r.name.startswith("r8_") and not (W / "runs" / r.name).exists():
            shutil.copytree(r, W / "runs" / r.name)
            print("carried over", r.name, flush=True)
        for f in files:
            if f.startswith("plants_") and f.endswith(".csv") and r.name == "plants":
                shutil.copy(r / f, W / "plants" / f)  # plant.py resumes from a partial file
    log = open(W / "prepare_ssa.log", "w")
    prep = subprocess.Popen([sys.executable, "-u", "scripts/prepare_ssa.py", str(ssa)], cwd=BTA, stdout=log,
                            stderr=subprocess.STDOUT)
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
            if name == "ssa":
                prep.wait()
                if prep.returncode != 0:
                    print(f"[gpu{gpu}] BraTS-SSA preparation failed, skip ssa", flush=True)
                    continue
            code, tail = run([sys.executable, "-u", *args], W / "round8" / f"{name}.log", env)
        print(f"[gpu{gpu}] {name} exit {code} after {(time.time() - t) / 60:.1f} min (estimate {est:.0f})",
              *tail, sep="\n  ", flush=True)


def main():
    setup()
    lanes = [threading.Thread(target=lane, args=(g,)) for g in range(2)]
    for t in lanes:
        t.start()
    for t in lanes:
        t.join()
    prep.wait()
    if (BTA / "data" / "ssa_slices" / "meta.json").exists():
        shutil.copy(BTA / "data" / "ssa_slices" / "meta.json", W / "ssa_meta.json")
        shutil.copy(BTA / "data" / "ssa_slices" / "test_index.csv", W / "ssa_index.csv")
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
