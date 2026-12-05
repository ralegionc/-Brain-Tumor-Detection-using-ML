"""Score round 9 (H27 to H31) against PREREGISTRATION.md, with the Holm correction.
Arms: P plain, G gates (round 4), C 2.5D (round 5), M mirror, Z slice attention, S supervised gates
(round 8), A averaged slices, F gates with a floor, RP/RG/RS three-region models (round 9), three
seeds each; N, nnU-Net 3d_fullres, one seed.
Writes results/verdicts_round9.md and results/round9/summary.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_round8 import gate_means  # noqa: E402

RES = ROOT / "results"
R9 = RES / "round9"
ARMS = {"P": "r4_vgg16_plain_dice_bce_s{}", "G": "r4_vgg16_ag_dice_bce_s{}", "C": "r5_vgg16_plain_dice_bce_s{}_c1",
        "M": "r8_vgg16_plain_dice_bce_s{}_mirror", "Z": "r8_vgg16_plain_dice_bce_s{}_c1g4_sattn",
        "S": "r8_vgg16_ag_dice_bce_s{}_gsup", "A": "r9_vgg16_plain_dice_bce_s{}_c1g4_savg",
        "F": "r9_vgg16_ag_dice_bce_s{}_gsup_floor20", "RP": "r9_reg_vgg16_plain_dice_bce_s{}",
        "RG": "r9_reg_vgg16_ag_dice_bce_s{}", "RS": "r9_reg_vgg16_ag_dice_bce_s{}_gsup", "N": "r9_nnunet"}
COLS = ["dice", "hd95", "fp_distant_ml", "fp_boundary_ml", "sensitivity", "precision"]
PLANTS = {"S": RES / "round8" / "plants_S.csv", "F": R9 / "plants_F.csv", "Z": RES / "round8" / "plants_Z.csv",
          "A": R9 / "plants_A.csv", "P": RES / "round7" / "plants_B.csv"}
SMALL_ML = 47.3  # the round 7 and 8 small quarter
B = 10000


def per_patient(file):
    """Per arm: seed-mean metrics per patient (N has one seed)."""
    out = {}
    for arm, pat in ARMS.items():
        fs = [ROOT / "runs" / pat.format(s) / file for s in range(3)] if "{}" in pat else [ROOT / "runs" / pat / file]
        if not all(f.exists() for f in fs):
            continue
        d = [pd.read_csv(f).set_index("case").sort_index() for f in fs]
        out[arm] = sum(x[COLS] for x in d) / len(d)
        out[arm]["gt_ml"] = d[0].gt_ml
    return out


def boot(v, seed=0):
    """Mean, 95% CI, 90% CI and the bootstrap distribution of the mean."""
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    s = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return {"m": v.mean(), "lo": np.percentile(s, 2.5), "hi": np.percentile(s, 97.5), "lo90": np.percentile(s, 5),
            "hi90": np.percentile(s, 95), "s": s, "n": len(v)}


def p_above(b, x=0.0, two_sided=True):
    """p for 'mean above x'. two_sided=True matches a 95% CI (p < 0.05 when the CI clears x);
    False matches a 90% CI."""
    p = ((b["s"] <= x).sum() + 1) / (B + 1)
    return min(1.0, 2 * p) if two_sided else p


def p_below(b, x=0.0, two_sided=True):
    p = ((b["s"] >= x).sum() + 1) / (B + 1)
    return min(1.0, 2 * p) if two_sided else p


def holm(ps):
    """Holm step-down adjusted p-values."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def fmt(b, d=3):
    return f"{b['m']:+.{d}f} [{b['lo']:+.{d}f}, {b['hi']:+.{d}f}]"


def fmt90(b, d=4):
    return f"{b['m']:+.{d}f}, 90% CI [{b['lo90']:+.{d}f}, {b['hi90']:+.{d}f}]"


def plants():
    P = {}
    for arm, f in PLANTS.items():
        if f.exists():
            d = pd.read_csv(f)
            d = d[d.placed == True].copy()  # noqa: E712
            d["dice"] = d[["dice_s0", "dice_s1", "dice_s2"]].mean(1)
            P[arm] = d.set_index(["recipient", "donor", "kind", "target_ml"]).dice
    return P


def round8_holm():
    """Round 8's tests with p-values and the Holm correction, after the fact."""
    R, X = per_patient("test_metrics.csv"), per_patient("ssa_metrics.csv")
    small = R["P"].gt_ml <= SMALL_ML
    d = lambda T, a, b, c="dice", m=None: (T[a][c] - T[b][c])[m] if m is not None else T[a][c] - T[b][c]
    tests = []  # (id, threshold holds, p)
    for h, arm in [("H23a", "M"), ("H24a", "Z"), ("H25c", "S")]:
        b = boot(d(R, arm, "P", m=small))
        tests.append((h, b["m"] >= 0.01, p_above(b)))
    for h, arm in [("H23b", "M"), ("H24b", "Z")]:
        b = boot(d(R, arm, "P"))
        tests.append((h, True, p_above(b, -0.005, False)))
    b = boot(d(X, "M", "P"))
    tests.append(("H23d", b["m"] >= 0.01, p_above(b)))
    tests.append(("H24c", True, p_above(boot(d(R, "Z", "C")))))
    tests.append(("H25b", True, p_below(boot(d(R, "S", "P", "fp_distant_ml")))))
    tests.append(("H25d", True, p_above(boot(d(R, "S", "G")))))
    tests.append(("H26a", True, p_below(boot(d(X, "G", "P", "fp_distant_ml")))))
    b = boot(d(X, "G", "P"))
    tests.append(("H26b", b["m"] >= 0.01, p_above(b)))
    tests.append(("H26c", True, p_below(boot(d(X, "S", "P", "fp_distant_ml")))))
    adj = holm([t[2] for t in tests])
    rows = [{"test": t[0], "threshold": t[1], "p": t[2], "p_holm": a, "holds_after_holm": bool(t[1] and a < 0.05)}
            for t, a in zip(tests, adj)]
    return pd.DataFrame(rows)


def main():
    R = per_patient("test_metrics.csv")
    ET = per_patient("test_et_metrics.csv")
    TC = per_patient("test_tc_metrics.csv")
    AF = per_patient("africa_metrics.csv")
    SS = per_patient("ssa_metrics.csv")
    PL = plants()
    P = R["P"]
    small = P.gt_ml <= SMALL_ML
    L = ["# Round 9 verdicts\n", "Scored by scripts/analyze_round9.py against PREREGISTRATION.md (Round 9). "
         "A test is supported when its threshold holds and its Holm-adjusted p is below 0.05; the uncorrected "
         "verdict is shown too. Arm N (nnU-Net) is one seed; every other arm is the mean of three.\n"]
    L.append(f"MSD test: {len(P)} patients, small quarter {small.sum()}. Fresh BraTS-Africa: "
             f"{len(AF.get('P', []))} patients.\n")
    T = []  # (id, threshold holds, raw CI verdict, p, text); p None = not in the Holm family

    def add(h, thr, raw, p, text):
        T.append((h, bool(thr), bool(raw), p, text))

    # H27, nnU-Net reference
    if "N" in R:
        b = boot(R["N"].dice - P.dice)
        add("H27a", b["m"] >= 0.01, b["m"] >= 0.01 and b["lo"] > 0, p_above(b),
            f"Whole-tumour Dice, N minus P: {fmt(b)} (P {P.dice.mean():.4f}, N {R['N'].dice.mean():.4f}).")
        b = boot((R["N"].dice - P.dice)[small])
        add("H27b", b["m"] >= 0.02, b["m"] >= 0.02 and b["lo"] > 0, p_above(b),
            f"Small quarter, N minus P: {fmt(b)} (P {P.dice[small].mean():.3f}, N {R['N'].dice[small].mean():.3f}).")
        if "N" in ET and "RP" in ET:
            b = boot(ET["N"].dice - ET["RP"].dice)
            add("H27c", b["m"] >= 0.03, b["m"] >= 0.03 and b["lo"] > 0, p_above(b),
                f"Enhancing-tumour Dice, N minus RP: {fmt(b)} (RP {ET['RP'].dice.mean():.3f}, N {ET['N'].dice.mean():.3f}).")
    # H28, sub-regions
    if "RP" in ET:
        et_ml = ET["RP"].gt_ml
        cut = et_ml[et_ml > 0].quantile(0.25)
        small_et = (et_ml > 0) & (et_ml <= cut)
        L.append(f"Enhancing tumour: {int((et_ml > 0).sum())} test patients have any; the small-enhancing quarter is "
                 f"{int(small_et.sum())} patients with at most {cut:.1f} mL.\n")
        for h, arm in [("H28a", "RG"), ("H28b", "RS")]:
            if arm in ET:
                b = boot(ET[arm].dice - ET["RP"].dice)
                add(h, b["m"] >= 0.01, b["m"] >= 0.01 and b["lo"] > 0, p_above(b),
                    f"Enhancing-tumour Dice, {arm} minus RP: {fmt(b)} ({arm} {ET[arm].dice.mean():.3f}).")
        if "RS" in ET:
            b = boot((ET["RS"].dice - ET["RP"].dice)[small_et])
            add("H28c", b["m"] >= 0.02, b["m"] >= 0.02 and b["lo"] > 0, p_above(b),
                f"Small-enhancing quarter, RS minus RP: {fmt(b)} (RP {ET['RP'].dice[small_et].mean():.3f}, "
                f"RS {ET['RS'].dice[small_et].mean():.3f}).")
        b = boot(R["RP"].dice - P.dice)
        add("H28d", True, b["lo90"] > -0.005, p_above(b, -0.005, False),
            f"No harm: whole-tumour Dice, RP minus P: {fmt90(b)} (RP {R['RP'].dice.mean():.4f}).")
    # H29, attention or averaging
    if "A" in R:
        b = boot(R["Z"].dice - R["A"].dice)
        p = max(((b["s"] <= -0.005).sum() + 1) / (B + 1), ((b["s"] >= 0.005).sum() + 1) / (B + 1))
        add("H29a", True, b["lo90"] > -0.005 and b["hi90"] < 0.005, p,
            f"Z minus A overall Dice: {fmt90(b)} (A {R['A'].dice.mean():.4f}, Z {R['Z'].dice.mean():.4f}); "
            f"equivalence bounds +-0.005.")
        if "A" in AF:
            b = boot(AF["Z"].dice - AF["A"].dice)
            add("H29b", True, b["lo"] > 0, p_above(b),
                f"Fresh BraTS-Africa Dice, Z minus A: {fmt(b)} (A {AF['A'].dice.mean():.3f}, Z {AF['Z'].dice.mean():.3f}).")
    # H30, gates with a floor
    prof_f = R9 / "gate_profile.csv"
    if "F" in R and prof_f.exists():
        prof = pd.read_csv(prof_f)
        ok, parts = True, []
        for s in range(3):
            i, _, _, far = gate_means(prof, ARMS["F"].format(s))
            ok &= i >= 0.7 and 0.1 <= far <= 0.35
            parts.append(f"seed {s}: inside {i:.2f}, beyond 15 mm {far:.2f}")
        add("H30a", ok, ok, None, "Finest gate of F, " + "; ".join(parts) + ".")
    if "F" in PL and "S" in PL:
        key = PL["F"].index.intersection(PL["S"].index)
        key = key[key.get_level_values("target_ml").isin([5, 10]) & key.get_level_values("kind").isin(["small", "large"])]
        b = boot((PL["F"].loc[key] - PL["S"].loc[key]).values)
        add("H30b", b["m"] >= 0.03, b["m"] >= 0.03 and b["lo"] > 0, p_above(b),
            f"Planted 5 and 10 mL, F minus S mean Dice: {fmt(b)} ({len(key)} plants; S {PL['S'].loc[key].mean():.3f}, "
            f"F {PL['F'].loc[key].mean():.3f}).")
    if "F" in R:
        b = boot(R["F"].fp_distant_ml - P.fp_distant_ml)
        add("H30c", True, b["hi"] < 0, p_below(b),
            f"Distant false alarms, F minus P: {fmt(b, 2)} mL (P {P.fp_distant_ml.mean():.2f}, F {R['F'].fp_distant_ml.mean():.2f}).")
    # H31, fresh BraTS-Africa
    if "P" in AF:
        for h, a, ref, col, above in [("H31a", "Z", "P", "dice", True), ("H31b", "Z", "C", "dice", True),
                                      ("H31c", "S", "P", "fp_distant_ml", False), ("H31d", "G", "P", "fp_distant_ml", False)]:
            b = boot(AF[a][col] - AF[ref][col])
            raw = b["lo"] > 0 if above else b["hi"] < 0
            what = "Dice" if col == "dice" else "distant false alarms (mL)"
            add(h, True, raw, p_above(b) if above else p_below(b),
                f"Fresh BraTS-Africa {what}, {a} minus {ref}: {fmt(b, 3 if above else 2)} "
                f"({ref} {AF[ref][col].mean():.3f}, {a} {AF[a][col].mean():.3f}).")

    fam = [t for t in T if t[3] is not None]
    adj = dict(zip([t[0] for t in fam], holm([t[3] for t in fam])))
    v = lambda ok: "SUPPORTED" if ok else "NOT SUPPORTED"
    rows = []
    for h, thr, raw, p, text in sorted(T, key=lambda t: t[0]):
        if p is None:
            final = raw
            L.append(f"**{h} {v(final)}** (manipulation check, not in the Holm family). {text}\n")
        else:
            final = thr and adj[h] < 0.05
            L.append(f"**{h} {v(final)}** (uncorrected: {v(raw).lower()}; p {p:.4f}, Holm {adj[h]:.4f}). {text}\n")
        rows.append({"test": h, "supported": final, "uncorrected": raw, "p": p, "p_holm": adj.get(h)})
    R9.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(R9 / "verdicts.csv", index=False)

    L.append("## Descriptive\n")
    S = []
    for arm in ARMS:
        if arm not in R:
            continue
        d = R[arm]
        S.append({"arm": arm, "dice": d.dice.mean(), "dice_small": d.dice[small].mean(), "hd95_median": d.hd95.median(),
                  "fp_distant_ml": d.fp_distant_ml.mean(),
                  "tc_dice": TC[arm].dice.mean() if arm in TC else np.nan,
                  "et_dice": ET[arm].dice.mean() if arm in ET else np.nan,
                  "et_hd95_median": ET[arm].hd95.median() if arm in ET else np.nan,
                  "africa_dice": AF[arm].dice.mean() if arm in AF else np.nan,
                  "africa_hd95_median": AF[arm].hd95.median() if arm in AF else np.nan,
                  "africa_fp_distant_ml": AF[arm].fp_distant_ml.mean() if arm in AF else np.nan,
                  "ssa_dice": SS[arm].dice.mean() if arm in SS else np.nan,
                  "planted_5_10": np.nan})
    Sdf = pd.DataFrame(S)
    for arm, pl in PL.items():
        k = pl.index[pl.index.get_level_values("target_ml").isin([5, 10])]
        Sdf.loc[Sdf.arm == arm, "planted_5_10"] = pl.loc[k].mean()
    Sdf.to_csv(R9 / "summary.csv", index=False)
    L.append("Every arm (HD95 in mm, false alarms in mL per patient; tc and et are the tumour core and enhancing "
             "tumour; africa is the 35 fresh BraTS-Africa patients, ssa the round 8 60):\n")
    L.append(Sdf.round(4).to_markdown(index=False) + "\n")
    nat = ROOT / "runs" / "r9_nnunet" / "native_metrics.csv"
    if nat.exists():
        n = pd.read_csv(nat)
        L.append("nnU-Net scored in 3D at 1 mm (all slices, no resampling): " +
                 ", ".join(f"{c[5:]} {n[c].mean():.4f}" for c in n.columns if c.startswith("dice_")) + ".\n")
    for name, T_ in [("Fresh BraTS-Africa", AF), ("MSD test", R)]:
        for a in ["A", "F", "Z"]:
            if a in T_ and "P" in T_:
                b = boot(T_[a].hd95 - T_["P"].hd95)
                L.append(f"{name} HD95, {a} minus P: {fmt(b, 2)} mm.\n")
    try:
        H8 = round8_holm()
        L.append("Round 8's tests with the Holm correction applied after the fact (this does not change round 8's "
                 "pre-registered verdicts; H23c had no CI condition and H25a was a manipulation check):\n")
        L.append(H8.round(4).to_markdown(index=False) + "\n")
        H8.to_csv(R9 / "round8_holm.csv", index=False)
    except KeyError as e:
        L.append(f"Round 8 Holm table skipped: missing {e}.\n")
    (RES / "verdicts_round9.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
