"""Score round 10 (H32 to H35) against PREREGISTRATION.md, with the Holm correction over 13 tests.
Arms: P plain 2D, RP three-region 2D, RW three-region with the loss on whole tumour only (three seeds
each); N plain nnU-Net (runs N0 from round 9, N1, N2); NG nnU-Net with attention gates (NG0 to NG2).
Other 2D arms of rounds 4 to 9 are descriptive. Per patient, metrics are averaged over seeds or runs.
Writes results/verdicts_round10.md and results/round10/{verdicts,summary,spread,gate_profile}.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_round9 import ARMS as ARMS9, boot, fmt, holm, p_above, p_below  # noqa: E402

RES = ROOT / "results"
R10 = RES / "round10"
runs3 = lambda pat: [pat.format(s) for s in range(3)]
ARMS = {k: runs3(v) for k, v in ARMS9.items() if k != "N"}
ARMS.update({"RW": runs3("r10_reg_vgg16_plain_dice_bce_s{}_wtonly"),
             "N": ["r9_nnunet", "r10_nnunet_s1", "r10_nnunet_s2"], "N0": ["r9_nnunet"],
             "NG": runs3("r10_nnunet_gated_s{}")})
COLS = ["dice", "hd95", "fp_distant_ml", "fp_boundary_ml", "sensitivity", "precision"]
SMALL_ML = 47.3  # the round 7 to 9 small quarter (30 MSD test patients)


def per_patient(file):
    """Per arm: metrics per patient averaged over the arm's runs (only arms with every run present)."""
    out = {}
    for arm, runs in ARMS.items():
        fs = [ROOT / "runs" / r / file for r in runs]
        if not all(f.exists() for f in fs):
            continue
        d = [pd.read_csv(f).set_index("case").sort_index() for f in fs]
        assert all(x.index.equals(d[0].index) for x in d), (arm, file, "patients differ between runs")
        out[arm] = sum(x[COLS] for x in d) / len(d)
        out[arm]["gt_ml"] = d[0].gt_ml
    return out


def spread(file):
    """Run-to-run spread of mean Dice for the nnU-Net arms."""
    rows = []
    for arm in ["N", "NG"]:
        ms = [pd.read_csv(ROOT / "runs" / r / file).dice.mean() for r in ARMS[arm] if (ROOT / "runs" / r / file).exists()]
        if ms:
            rows.append({"arm": arm, "file": file, "runs": len(ms), "dice_per_run": " ".join(f"{m:.4f}" for m in ms),
                         "sd": np.std(ms, ddof=1) if len(ms) > 1 else np.nan})
    return rows


def main():
    R, ET, TC = (per_patient(f) for f in ["test_metrics.csv", "test_et_metrics.csv", "test_tc_metrics.csv"])
    AF, SS, PD = (per_patient(f) for f in ["africa_metrics.csv", "ssa_metrics.csv", "ped_metrics.csv"])
    P = R["P"]
    small = P.gt_ml <= SMALL_ML
    L = ["# Round 10 verdicts\n", "Scored by scripts/analyze_round10.py against PREREGISTRATION.md (Round 10). A test "
         "is supported when its threshold holds and its Holm-adjusted p (13 tests) is below 0.05; the uncorrected "
         "verdict is shown too. Every arm is the per-patient mean of three seeds or runs.\n",
         f"MSD test: {len(P)} patients, small quarter {small.sum()}. Fresh BraTS-Africa: {len(AF.get('P', []))}. "
         f"BraTS-PED: {len(PD.get('P', []))}. BraTS-SSA: {len(SS.get('P', []))}.\n"]
    T = []

    def add(h, thr, raw, p, text):
        T.append((h, bool(thr), bool(raw), p, text))

    def above(h, d, text, bar=None):
        b = boot(d)
        thr = True if bar is None else b["m"] >= bar
        add(h, thr, thr and b["lo"] > 0, p_above(b), text.format(fmt(b)))

    def below(h, d, text):
        b = boot(d)
        add(h, True, b["hi"] < 0, p_below(b), text.format(fmt(b, 2)))

    # H32, nnU-Net under a shift
    if "N" in AF:
        above("H32a", AF["N"].dice - AF["P"].dice,
              f"Fresh BraTS-Africa Dice, N minus P: {{}} (P {AF['P'].dice.mean():.4f}, N {AF['N'].dice.mean():.4f}).")
    if "N" in PD:
        above("H32b", PD["N"].dice - PD["P"].dice,
              f"BraTS-PED Dice, N minus P: {{}} (P {PD['P'].dice.mean():.4f}, N {PD['N'].dice.mean():.4f}).")
    if "N" in AF and "N" in R:
        ba, bm = boot(AF["N"].dice - AF["P"].dice, seed=1), boot(R["N"].dice - P.dice, seed=2)
        b = {"m": ba["m"] - bm["m"], "s": ba["s"] - bm["s"]}
        b["lo"], b["hi"] = np.percentile(b["s"], [2.5, 97.5])
        add("H32c", True, b["lo"] > 0, p_above(b),
            f"N's lead on fresh BraTS-Africa minus its lead on the MSD test: {fmt(b)} "
            f"(Africa {ba['m']:+.3f}, MSD {bm['m']:+.3f}).")
    # H33, attention gates in 3D
    if "NG" in R and "N" in R:
        above("H33a", R["NG"].dice - R["N"].dice,
              f"Dice, NG minus N: {{}} (N {R['N'].dice.mean():.4f}, NG {R['NG'].dice.mean():.4f}).", 0.005)
        above("H33b", (R["NG"].dice - R["N"].dice)[small],
              f"Small quarter, NG minus N: {{}} (N {R['N'].dice[small].mean():.3f}, NG {R['NG'].dice[small].mean():.3f}).",
              0.01)
        below("H33c", R["NG"].fp_distant_ml - R["N"].fp_distant_ml,
              f"Distant false alarms (mL), NG minus N: {{}} (N {R['N'].fp_distant_ml.mean():.2f}, "
              f"NG {R['NG'].fp_distant_ml.mean():.2f}).")
    if "NG" in ET and "N" in ET:
        above("H33d", ET["NG"].dice - ET["N"].dice,
              f"Enhancing-tumour Dice, NG minus N: {{}} (N {ET['N'].dice.mean():.3f}, NG {ET['NG'].dice.mean():.3f}).", 0.01)
    if "NG" in AF and "N" in AF:
        below("H33e", AF["NG"].fp_distant_ml - AF["N"].fp_distant_ml,
              f"Fresh BraTS-Africa distant false alarms (mL), NG minus N: {{}} (N {AF['N'].fp_distant_ml.mean():.2f}, "
              f"NG {AF['NG'].fp_distant_ml.mean():.2f}).")
    # H34, the three-region retest
    if "RP" in PD:
        above("H34a", PD["RP"].dice - PD["P"].dice, f"BraTS-PED Dice, RP minus P: {{}} (RP {PD['RP'].dice.mean():.4f}).")
    if "RW" in PD:
        above("H34b", PD["RP"].dice - PD["RW"].dice, f"BraTS-PED Dice, RP minus RW: {{}} (RW {PD['RW'].dice.mean():.4f}).")
    if "RW" in AF:
        above("H34c", AF["RP"].dice - AF["RW"].dice,
              f"Fresh BraTS-Africa Dice, RP minus RW: {{}} (RP {AF['RP'].dice.mean():.4f}, RW {AF['RW'].dice.mean():.4f}).")
    # H35, round 9's nnU-Net tests with three runs
    if "N" in R:
        above("H35a", R["N"].dice - P.dice, f"Dice, N minus P: {{}} (P {P.dice.mean():.4f}, N {R['N'].dice.mean():.4f}).",
              0.01)
        above("H35b", (R["N"].dice - P.dice)[small],
              f"Small quarter, N minus P: {{}} (P {P.dice[small].mean():.3f}, N {R['N'].dice[small].mean():.3f}).", 0.02)

    adj = dict(zip([t[0] for t in T], holm([t[3] for t in T])))
    v = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    rows = []
    for h, thr, raw, p, text in sorted(T):
        final = thr and adj[h] < 0.05
        L.append(f"**{h} {v(final)}** (uncorrected: {v(raw).lower()}; p {p:.4f}, Holm {adj[h]:.4f}). {text}\n")
        rows.append({"test": h, "supported": final, "uncorrected": raw, "p": p, "p_holm": adj[h]})
    if len(T) < 13:
        L.append(f"Only {len(T)} of the 13 tests could be scored; the Holm correction above is over those only.\n")
    R10.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(R10 / "verdicts.csv", index=False)

    L.append("## Descriptive\n")
    S = []
    for arm in ARMS:
        if arm not in R and arm not in AF:
            continue
        g = lambda T_, c="dice", f=np.mean: f(T_[arm][c]) if arm in T_ else np.nan
        S.append({"arm": arm, "dice": g(R), "dice_small": R[arm].dice[small].mean() if arm in R else np.nan,
                  "hd95_median": g(R, "hd95", np.nanmedian), "fp_distant_ml": g(R, "fp_distant_ml"),
                  "tc_dice": g(TC) if arm not in ("RW",) else np.nan, "et_dice": g(ET) if arm not in ("RW",) else np.nan,
                  "africa_dice": g(AF), "africa_fp_distant_ml": g(AF, "fp_distant_ml"),
                  "ped_dice": g(PD), "ped_hd95_median": g(PD, "hd95", np.nanmedian), "ped_fp_distant_ml": g(PD, "fp_distant_ml"),
                  "ssa_dice": g(SS)})
    Sdf = pd.DataFrame(S)
    Sdf.to_csv(R10 / "summary.csv", index=False)
    L.append("Every arm (HD95 in mm, false alarms in mL per patient; N0 is round 9's single nnU-Net run; RW's "
             "untrained sub-region outputs are not scored; HD95 is undefined when a run finds no tumour, which happened for one BraTS-PED patient in 3 of 42 runs, and those patients are left out of HD95 only):\n")
    L.append(Sdf.round(4).to_markdown(index=False) + "\n")
    sp = pd.DataFrame(sum((spread(f) for f in ["test_metrics.csv", "africa_metrics.csv", "ped_metrics.csv"]), []))
    if len(sp):
        sp.to_csv(R10 / "spread.csv", index=False)
        L.append("Run-to-run spread of mean Dice (nnU-Net arms):\n")
        L.append(sp.round(4).to_markdown(index=False) + "\n")
    gp = [pd.read_csv(ROOT / "runs" / r / "gate_profile.csv") for r in ARMS["NG"]
          if (ROOT / "runs" / r / "gate_profile.csv").exists()]
    if gp:
        g = pd.concat(gp)
        g.to_csv(R10 / "gate_profile.csv", index=False)
        t = g.groupby(["model", "bin"])["mean"].mean().unstack()[["in_tumour", "0_5mm", "5_15mm", "beyond_15mm"]]
        L.append("Finest 3D gate, mean value by distance from the tumour (20 MSD test patients, 128-voxel cube "
                 "around the tumour):\n")
        L.append(t.round(3).to_markdown() + "\n")
    for name, T_ in [("MSD test", R), ("Fresh BraTS-Africa", AF), ("BraTS-PED", PD)]:
        for a, b_ in [("N", "P"), ("NG", "N"), ("RP", "P")]:
            if a in T_ and b_ in T_:
                b = boot(T_[a].hd95 - T_[b_].hd95)
                L.append(f"{name} HD95, {a} minus {b_}: {fmt(b, 2)} mm.\n")
    for f in ["test", "africa", "ssa", "ped"]:
        for arm in ["N", "NG"]:
            nat = [ROOT / "runs" / r / ("native_metrics.csv" if f == "test" else f"{f}_native_metrics.csv") for r in ARMS[arm]]
            if all(p.exists() for p in nat):
                m = np.mean([pd.read_csv(p).dice_wt.mean() for p in nat])
                L.append(f"{arm} on {f}, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): {m:.4f}.\n")
    (RES / "verdicts_round10.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
