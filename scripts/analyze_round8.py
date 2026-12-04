"""Score round 8 (H23 to H26, new kinds of attention) against PREREGISTRATION.md.
Arms: P plain, G gates (round 4), C 2.5D with 1 mm neighbours (round 5), M mirror attention,
Z slice attention, S supervised gates (round 8); three seeds each.
Writes results/verdicts_round8.md and results/round8/summary.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.analyze import boot_ci  # noqa: E402
from scripts.analyze_round2 import fmt  # noqa: E402
from scripts.analyze_round7 import boot90  # noqa: E402

RES = ROOT / "results"
R8 = RES / "round8"
ARMS = {"P": "r4_vgg16_plain_dice_bce_s{}", "G": "r4_vgg16_ag_dice_bce_s{}", "C": "r5_vgg16_plain_dice_bce_s{}_c1",
        "M": "r8_vgg16_plain_dice_bce_s{}_mirror", "Z": "r8_vgg16_plain_dice_bce_s{}_c1g4_sattn",
        "S": "r8_vgg16_ag_dice_bce_s{}_gsup"}
COLS = ["dice", "hd95", "fp_distant_ml", "fp_boundary_ml", "sensitivity", "precision"]
PLANTS = {"P": RES / "round7" / "plants_B.csv", "M": R8 / "plants_M.csv", "Z": R8 / "plants_Z.csv",
          "S": R8 / "plants_S.csv"}


def per_patient(file):
    """Per arm: seed-mean metrics per patient, and the per-seed tables."""
    out, seeds = {}, {}
    for arm, pat in ARMS.items():
        fs = [ROOT / "runs" / pat.format(s) / file for s in range(3)]
        if not all(f.exists() for f in fs):
            print(f"missing {file} for arm {arm}")
            continue
        d = [pd.read_csv(f).set_index("case").sort_index() for f in fs]
        out[arm] = sum(x[COLS] for x in d) / 3
        out[arm]["gt_ml"] = d[0].gt_ml
        seeds[arm] = d
    return out, seeds


def plants():
    P = {}
    for arm, f in PLANTS.items():
        if not f.exists():
            print("missing", f)
            continue
        d = pd.read_csv(f)
        d = d[d.placed == True].copy()  # noqa: E712
        d["dice"] = d[["dice_s0", "dice_s1", "dice_s2"]].mean(1)
        P[arm] = d.set_index(["recipient", "donor", "kind", "target_ml"])
    return P


def gate_means(prof, model, level=1):
    g = prof[(prof.model == model) & (prof.level == level)].dropna(subset=["mean"])
    w = lambda bins: np.average(g[g.bin.isin(bins)]["mean"], weights=g[g.bin.isin(bins)].n)
    return w(["in_deep", "in_edge"]), w(["out_edge"]), w(["out_mid"]), w(["out_far"])


def main():
    L = ["# Round 8 verdicts\n", "Scored by scripts/analyze_round8.py against PREREGISTRATION.md (Round 8).\n"]
    v = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    gain = lambda ci: ci[0] >= 0.01 and ci[1] > 0
    R, seeds = per_patient("test_metrics.csv")
    X, xseeds = per_patient("ssa_metrics.csv")
    P = R["P"]
    small = P.gt_ml <= 47.3
    L.append(f"MSD test: {len(P)} patients; small quarter {small.sum()} (true volume at most 47.3 mL). "
             f"BraTS-SSA: {len(X.get('P', []))} patients.\n")
    PL = plants()
    key = None
    if PL:
        key = PL["P"].index
        for k in PL:
            key = key.intersection(PL[k].index)
        sel = key.get_level_values("target_ml").isin([5, 10]) & key.get_level_values("kind").isin(["small", "large"])

    def planted(arm):
        if arm not in PL:
            return None
        return (PL[arm].loc[key].dice - PL["P"].loc[key].dice)[sel].mean()

    def block(arm, name, ref="P"):
        out = []
        if arm not in R:
            return [f"Arm {arm} has no results.\n"]
        a = boot_ci((R[arm].dice - R[ref].dice)[small])
        out.append(("a", gain(a), f"{name}: small quarter Dice, {arm} minus {ref}: {fmt(a)} "
                                  f"({ref} {R[ref].dice[small].mean():.3f}, {arm} {R[arm].dice[small].mean():.3f})."))
        b = boot90(R[arm].dice - R[ref].dice)
        out.append(("b", b[1] > -0.005, f"No harm: overall Dice, {arm} minus {ref}: {b[0]:+.4f}, 90% CI "
                                         f"[{b[1]:+.4f}, {b[2]:+.4f}] ({ref} {R[ref].dice.mean():.4f}, "
                                         f"{arm} {R[arm].dice.mean():.4f})."))
        return out

    # H23, mirror
    if "M" in R:
        a, b = block("M", "Mirror")
        L.append(f"**H23a {v(a[1])}.** {a[2]}\n")
        L.append(f"**H23b {v(b[1])}.** {b[2]}\n")
        c = planted("M")
        if c is not None:
            L.append(f"**H23c {v(c >= 0.05)}.** Planted 5 and 10 mL tumours, M minus P mean Dice: {c:+.3f} "
                     f"({sel.sum()} plants; P {PL['P'].loc[key].dice[sel].mean():.3f}, "
                     f"M {PL['M'].loc[key].dice[sel].mean():.3f}).\n")
        if "M" in X:
            d = boot_ci(X["M"].dice - X["P"].dice)
            L.append(f"**H23d {v(gain(d))}.** BraTS-SSA Dice, M minus P: {fmt(d)} "
                     f"(P {X['P'].dice.mean():.3f}, M {X['M'].dice.mean():.3f}).\n")
    # H24, slice attention
    if "Z" in R:
        a, b = block("Z", "Slice attention")
        L.append(f"**H24a {v(a[1])}.** {a[2]}\n")
        L.append(f"**H24b {v(b[1])}.** {b[2]}\n")
        c = boot_ci(R["Z"].dice - R["C"].dice)
        L.append(f"**H24c {v(c[1] > 0)}.** Overall Dice, Z minus C (round 5 2.5D): {fmt(c, 4)} "
                 f"(C {R['C'].dice.mean():.4f}, Z {R['Z'].dice.mean():.4f}).\n")
    # H25, supervised gates
    prof_f = R8 / "gate_profile.csv"
    if "S" in R:
        if prof_f.exists():
            prof = pd.read_csv(prof_f)
            ok, parts = True, []
            for s in range(3):
                i, _, _, far = gate_means(prof, ARMS["S"].format(s))
                ok &= i >= 0.7 and far <= 0.1
                parts.append(f"seed {s}: inside {i:.2f}, beyond 15 mm {far:.2f}")
            L.append(f"**H25a {v(ok)}.** Finest gate of S, " + "; ".join(parts) + ".\n")
        b = boot_ci(R["S"].fp_distant_ml - R["P"].fp_distant_ml)
        L.append(f"**H25b {v(b[2] < 0)}.** Distant false alarms, S minus P: {fmt(b, 2)} mL "
                 f"(P {R['P'].fp_distant_ml.mean():.2f}, S {R['S'].fp_distant_ml.mean():.2f}).\n")
        a, _ = block("S", "Supervised gates")
        L.append(f"**H25c {v(a[1])}.** {a[2]}\n")
        d = boot_ci(R["S"].dice - R["G"].dice)
        L.append(f"**H25d {v(d[1] > 0)}.** Overall Dice, S minus G: {fmt(d, 4)} "
                 f"(G {R['G'].dice.mean():.4f}, S {R['S'].dice.mean():.4f}).\n")
    # H26, shift
    if "G" in X:
        a = boot_ci(X["G"].fp_distant_ml - X["P"].fp_distant_ml)
        per_seed = [xseeds["G"][s].fp_distant_ml.mean() - xseeds["P"][s].fp_distant_ml.mean() for s in range(3)]
        L.append(f"**H26a {v(a[2] < 0 and all(x < 0 for x in per_seed))}.** BraTS-SSA distant false alarms, "
                 f"G minus P: {fmt(a, 2)} mL (P {X['P'].fp_distant_ml.mean():.2f}, G {X['G'].fp_distant_ml.mean():.2f}); "
                 f"per seed " + ", ".join(f"{x:+.2f}" for x in per_seed) + ".\n")
        b = boot_ci(X["G"].dice - X["P"].dice)
        L.append(f"**H26b {v(gain(b))}.** BraTS-SSA Dice, G minus P: {fmt(b)}.\n")
        if "S" in X:
            c = boot_ci(X["S"].fp_distant_ml - X["P"].fp_distant_ml)
            L.append(f"**H26c {v(c[2] < 0)}.** BraTS-SSA distant false alarms, S minus P: {fmt(c, 2)} mL "
                     f"(S {X['S'].fp_distant_ml.mean():.2f}).\n")

    L.append("## Descriptive\n")
    rows = []
    for arm in ARMS:
        if arm not in R:
            continue
        d, x = R[arm], X.get(arm)
        rows.append({"arm": arm, "dice": d.dice.mean(), "dice_small": d.dice[small].mean(),
                     "hd95_median": d.hd95.median(), "hd95_small_median": d.hd95[small].median(),
                     "fp_distant_ml": d.fp_distant_ml.mean(), "fp_boundary_ml": d.fp_boundary_ml.mean(),
                     **{f"dice_s{s}": seeds[arm][s].dice.mean() for s in range(3)},
                     "ssa_dice": x.dice.mean() if x is not None else np.nan,
                     "ssa_hd95_median": x.hd95.median() if x is not None else np.nan,
                     "ssa_fp_distant_ml": x.fp_distant_ml.mean() if x is not None else np.nan,
                     "planted_5_10": PL[arm].loc[key].dice[sel].mean() if arm in PL else np.nan})
    T = pd.DataFrame(rows)
    R8.mkdir(parents=True, exist_ok=True)
    T.to_csv(R8 / "summary.csv", index=False)
    L.append("Every arm, seed means (HD95 in mm, false alarms in mL per patient):\n")
    L.append(T.round(4).to_markdown(index=False))
    L.append("")
    if "M" in R:
        hd = boot_ci(R["M"].hd95 - R["P"].hd95)
        L.append(f"HD95, M minus P (mean per patient): {fmt(hd, 2)} mm.\n")
    if "Z" in R:
        hd = boot_ci(R["Z"].hd95 - R["P"].hd95)
        L.append(f"HD95, Z minus P: {fmt(hd, 2)} mm.\n")
    if "S" in R:
        hd = boot_ci(R["S"].hd95 - R["P"].hd95)
        L.append(f"HD95, S minus P: {fmt(hd, 2)} mm.\n")
    if "G" in X:
        hd = boot_ci(X["G"].hd95 - X["P"].hd95)
        L.append(f"BraTS-SSA HD95, G minus P: {fmt(hd, 2)} mm.\n")
    offs = [ROOT / "runs" / ARMS["M"].format(s) / "ablate_mirror_metrics.csv" for s in range(3)]
    if all(f.exists() for f in offs):
        off = sum(pd.read_csv(f).set_index("case").sort_index().dice for f in offs) / 3
        L.append(f"Arm M with its mirror blocks switched off at test time: Dice {off.mean():.4f} "
                 f"(intact {R['M'].dice.mean():.4f}), small quarter {off[small].mean():.3f} "
                 f"(intact {R['M'].dice[small].mean():.3f}).\n")
    sw = [ROOT / "runs" / ARMS["Z"].format(s) / "slice_weights.csv" for s in range(3)]
    if all(f.exists() for f in sw):
        W = pd.concat([pd.read_csv(f).assign(seed=s) for s, f in enumerate(sw)])
        L.append("Arm Z, mean attention on each slice (4 mm below, centre, 4 mm above), seeds pooled:\n")
        L.append(W.groupby(["level", "where"])[["below", "centre", "above"]].mean().round(3).to_markdown())
        L.append("")
    if prof_f.exists():
        prof = pd.read_csv(prof_f)
        g = []
        for arm in ["G", "S"]:
            for s in range(3):
                i, e, m, far = gate_means(prof, ARMS[arm].format(s))
                g.append({"arm": arm, "seed": s, "inside": i, "out_0_5mm": e, "out_5_15mm": m, "out_15mm_plus": far})
        L.append("Finest gate, mean value by distance from the true tumour (MSD test):\n")
        L.append(pd.DataFrame(g).round(3).to_markdown(index=False))
        L.append("")
    if PL:
        def by_size(d):
            d = d.reset_index()
            d = d[d.kind != "native"]
            return d.groupby(["kind", "target_ml"]).dice.mean()
        G = pd.DataFrame({arm: by_size(PL[arm].loc[key]) for arm in PL})
        L.append("Planted tumours, seed-mean Dice by donor kind and target volume (mL):\n")
        L.append(G.round(3).to_markdown())
        L.append("")
    text = "\n".join(L)
    (RES / "verdicts_round8.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
