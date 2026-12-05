# Round 8 verdicts

Scored by scripts/analyze_round8.py against PREREGISTRATION.md (Round 8).

MSD test: 117 patients; small quarter 30 (true volume at most 47.3 mL). BraTS-SSA: 60 patients.

**H23a NOT SUPPORTED.** Mirror: small quarter Dice, M minus P: +0.001 [-0.003, +0.005] (P 0.852, M 0.853).

**H23b SUPPORTED.** No harm: overall Dice, M minus P: -0.0010, 90% CI [-0.0021, +0.0001] (P 0.9038, M 0.9028).

**H23c NOT SUPPORTED.** Planted 5 and 10 mL tumours, M minus P mean Dice: +0.049 (464 plants; P 0.519, M 0.568).

**H23d NOT SUPPORTED.** BraTS-SSA Dice, M minus P: +0.003 [-0.002, +0.009] (P 0.865, M 0.868).

**H24a NOT SUPPORTED.** Slice attention: small quarter Dice, Z minus P: +0.005 [-0.003, +0.013] (P 0.852, Z 0.857).

**H24b SUPPORTED.** No harm: overall Dice, Z minus P: +0.0032, 90% CI [+0.0013, +0.0050] (P 0.9038, Z 0.9070).

**H24c NOT SUPPORTED.** Overall Dice, Z minus C (round 5 2.5D): +0.0009 [-0.0027, +0.0035] (C 0.9061, Z 0.9070).

**H25a SUPPORTED.** Finest gate of S, seed 0: inside 0.97, beyond 15 mm 0.00; seed 1: inside 0.96, beyond 15 mm 0.00; seed 2: inside 0.96, beyond 15 mm 0.00.

**H25b SUPPORTED.** Distant false alarms, S minus P: -0.08 [-0.15, -0.03] mL (P 0.77, S 0.68).

**H25c NOT SUPPORTED.** Supervised gates: small quarter Dice, S minus P: +0.003 [-0.001, +0.008] (P 0.852, S 0.855).

**H25d NOT SUPPORTED.** Overall Dice, S minus G: +0.0015 [-0.0002, +0.0033] (G 0.9032, S 0.9046).

**H26a SUPPORTED.** BraTS-SSA distant false alarms, G minus P: -0.44 [-0.85, -0.11] mL (P 4.18, G 3.74); per seed -0.34, -0.30, -0.67.

**H26b NOT SUPPORTED.** BraTS-SSA Dice, G minus P: +0.002 [-0.002, +0.006].

**H26c SUPPORTED.** BraTS-SSA distant false alarms, S minus P: -0.59 [-1.15, -0.12] mL (S 3.58).

## Descriptive

Every arm, seed means (HD95 in mm, false alarms in mL per patient):

| arm   |   dice |   dice_small |   hd95_median |   hd95_small_median |   fp_distant_ml |   fp_boundary_ml |   dice_s0 |   dice_s1 |   dice_s2 |   ssa_dice |   ssa_hd95_median |   ssa_fp_distant_ml |   planted_5_10 |
|:------|-------:|-------------:|--------------:|--------------------:|----------------:|-----------------:|----------:|----------:|----------:|-----------:|------------------:|--------------------:|---------------:|
| P     | 0.9038 |       0.852  |        3.0607 |              4.0841 |          0.7654 |           6.3226 |    0.9043 |    0.9037 |    0.9034 |     0.8646 |            4.9735 |              4.1756 |         0.5189 |
| G     | 0.9032 |       0.8503 |        3.0111 |              4.312  |          0.7072 |           6.2904 |    0.9034 |    0.9032 |    0.9029 |     0.8664 |            5.1611 |              3.7388 |       nan      |
| C     | 0.9061 |       0.8594 |        2.8363 |              4.1755 |          0.673  |           6.2241 |    0.9068 |    0.9065 |    0.905  |     0.8697 |            4.6624 |              3.698  |       nan      |
| M     | 0.9028 |       0.8528 |        2.7795 |              3.8174 |          0.7784 |           6.3923 |    0.9033 |    0.9023 |    0.9028 |     0.8681 |            4.8025 |              3.6265 |         0.5681 |
| Z     | 0.907  |       0.857  |        2.7106 |              3.6689 |          0.6091 |           6.4058 |    0.9056 |    0.9079 |    0.9074 |     0.8816 |            4.0403 |              3.9659 |         0.5934 |
| S     | 0.9046 |       0.8553 |        2.9333 |              3.6451 |          0.6821 |           6.1476 |    0.9055 |    0.9037 |    0.9047 |     0.8593 |            4.9032 |              3.5813 |         0.4777 |

HD95, M minus P (mean per patient): -0.38 [-1.02, +0.08] mm.

HD95, Z minus P: -0.63 [-1.42, -0.03] mm.

HD95, S minus P: -0.45 [-1.15, +0.06] mm.

BraTS-SSA HD95, G minus P: -0.45 [-1.27, +0.32] mm.

Arm M with its mirror blocks switched off at test time: Dice 0.8132 (intact 0.9028), small quarter 0.622 (intact 0.853).

Arm Z, mean attention on each slice (4 mm below, centre, 4 mm above), seeds pooled:

|               |   below |   centre |   above |
|:--------------|--------:|---------:|--------:|
| (0, 'brain')  |   0.329 |    0.34  |   0.331 |
| (0, 'tumour') |   0.332 |    0.334 |   0.335 |
| (1, 'brain')  |   0.341 |    0.318 |   0.341 |
| (1, 'tumour') |   0.332 |    0.336 |   0.332 |
| (2, 'brain')  |   0.354 |    0.287 |   0.359 |
| (2, 'tumour') |   0.339 |    0.322 |   0.339 |
| (3, 'brain')  |   0.351 |    0.289 |   0.36  |
| (3, 'tumour') |   0.338 |    0.323 |   0.338 |
| (4, 'brain')  |   0.357 |    0.293 |   0.35  |
| (4, 'tumour') |   0.356 |    0.294 |   0.35  |

Finest gate, mean value by distance from the true tumour (MSD test):

| arm   |   seed |   inside |   out_0_5mm |   out_5_15mm |   out_15mm_plus |
|:------|-------:|---------:|------------:|-------------:|----------------:|
| G     |      0 |    0.955 |       0.608 |        0.206 |           0.164 |
| G     |      1 |    0.32  |       0.703 |        0.321 |           0.152 |
| G     |      2 |    0.307 |       0.791 |        0.639 |           0.24  |
| S     |      0 |    0.969 |       0.72  |        0.099 |           0.004 |
| S     |      1 |    0.958 |       0.707 |        0.091 |           0.004 |
| S     |      2 |    0.96  |       0.715 |        0.09  |           0.004 |

Planted tumours, seed-mean Dice by donor kind and target volume (mL):

|                 |     P |     M |     Z |     S |
|:----------------|------:|------:|------:|------:|
| ('large', 5.0)  | 0.539 | 0.588 | 0.617 | 0.501 |
| ('large', 10.0) | 0.586 | 0.646 | 0.678 | 0.554 |
| ('large', 20.0) | 0.786 | 0.812 | 0.836 | 0.763 |
| ('large', 40.0) | 0.859 | 0.873 | 0.889 | 0.843 |
| ('large', 80.0) | 0.894 | 0.901 | 0.909 | 0.884 |
| ('small', 5.0)  | 0.4   | 0.446 | 0.462 | 0.36  |
| ('small', 10.0) | 0.552 | 0.595 | 0.619 | 0.497 |
| ('small', 20.0) | 0.713 | 0.727 | 0.756 | 0.693 |
| ('small', 40.0) | 0.801 | 0.812 | 0.829 | 0.783 |
| ('small', 80.0) | 0.856 | 0.866 | 0.871 | 0.842 |
