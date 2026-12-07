# Round 9 verdicts

Scored by scripts/analyze_round9.py against PREREGISTRATION.md (Round 9). A test is supported when its threshold holds and its Holm-adjusted p is below 0.05; the uncorrected verdict is shown too. Arm N (nnU-Net) is one seed; every other arm is the mean of three.

MSD test: 117 patients, small quarter 30. Fresh BraTS-Africa: 35 patients.

Enhancing tumour: 113 test patients have any; the small-enhancing quarter is 29 patients with at most 6.7 mL.

**H27a SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0030). Whole-tumour Dice, N minus P: +0.012 [+0.007, +0.019] (P 0.9038, N 0.9160).

**H27b SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0030). Small quarter, N minus P: +0.030 [+0.013, +0.051] (P 0.852, N 0.882).

**H27c NOT SUPPORTED** (uncorrected: not supported; p 0.5789, Holm 1.0000). Enhancing-tumour Dice, N minus RP: +0.002 [-0.007, +0.011] (RP 0.805, N 0.807).

**H28a NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Enhancing-tumour Dice, RG minus RP: -0.002 [-0.004, -0.000] (RG 0.802).

**H28b NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Enhancing-tumour Dice, RS minus RP: -0.001 [-0.005, +0.003] (RS 0.804).

**H28c NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Small-enhancing quarter, RS minus RP: -0.001 [-0.015, +0.013] (RP 0.688, RS 0.687).

**H28d NOT SUPPORTED** (uncorrected: not supported; p 0.0562, Holm 0.5057). No harm: whole-tumour Dice, RP minus P: -0.0029, 90% CI [-0.0051, -0.0008] (RP 0.9009).

**H29a SUPPORTED** (uncorrected: supported; p 0.0012, Holm 0.0156). Z minus A overall Dice: -0.0005, 90% CI [-0.0026, +0.0014] (A 0.9074, Z 0.9070); equivalence bounds +-0.005.

**H29b NOT SUPPORTED** (uncorrected: not supported; p 0.6823, Holm 1.0000). Fresh BraTS-Africa Dice, Z minus A: +0.004 [-0.009, +0.020] (A 0.838, Z 0.842).

**H30a SUPPORTED** (manipulation check, not in the Holm family). Finest gate of F, seed 0: inside 0.97, beyond 15 mm 0.20; seed 1: inside 0.96, beyond 15 mm 0.20; seed 2: inside 0.96, beyond 15 mm 0.20.

**H30b NOT SUPPORTED** (uncorrected: not supported; p 0.0128, Holm 0.1536). Planted 5 and 10 mL, F minus S mean Dice: +0.010 [+0.002, +0.018] (464 plants; S 0.478, F 0.488).

**H30c NOT SUPPORTED** (uncorrected: supported; p 0.0178, Holm 0.1958). Distant false alarms, F minus P: -0.06 [-0.12, -0.01] mL (P 0.77, F 0.70).

**H31a NOT SUPPORTED** (uncorrected: not supported; p 0.8675, Holm 1.0000). Fresh BraTS-Africa Dice, Z minus P: +0.001 [-0.026, +0.021] (P 0.841, Z 0.842).

**H31b NOT SUPPORTED** (uncorrected: not supported; p 0.1998, Holm 1.0000). Fresh BraTS-Africa Dice, Z minus C: +0.013 [-0.007, +0.034] (C 0.828, Z 0.842).

**H31c NOT SUPPORTED** (uncorrected: supported; p 0.0276, Holm 0.2760). Fresh BraTS-Africa distant false alarms (mL), S minus P: -0.41 [-1.06, -0.02] (P 1.284, S 0.871).

**H31d NOT SUPPORTED** (uncorrected: not supported; p 0.1464, Holm 1.0000). Fresh BraTS-Africa distant false alarms (mL), G minus P: -0.37 [-1.02, +0.07] (P 1.284, G 0.914).

## Descriptive

Every arm (HD95 in mm, false alarms in mL per patient; tc and et are the tumour core and enhancing tumour; africa is the 35 fresh BraTS-Africa patients, ssa the round 8 60):

| arm   |   dice |   dice_small |   hd95_median |   fp_distant_ml |   tc_dice |   et_dice |   et_hd95_median |   africa_dice |   africa_hd95_median |   africa_fp_distant_ml |   ssa_dice |   planted_5_10 |
|:------|-------:|-------------:|--------------:|----------------:|----------:|----------:|-----------------:|--------------:|---------------------:|-----------------------:|-----------:|---------------:|
| P     | 0.9038 |       0.852  |        3.0607 |          0.7654 |  nan      |  nan      |         nan      |        0.8406 |               4.1026 |                 1.2842 |     0.8646 |         0.5189 |
| G     | 0.9032 |       0.8503 |        3.0111 |          0.7072 |  nan      |  nan      |         nan      |        0.8364 |               4.2943 |                 0.9142 |     0.8664 |       nan      |
| C     | 0.9061 |       0.8594 |        2.8363 |          0.673  |  nan      |  nan      |         nan      |        0.8284 |               4.1566 |                 0.9059 |     0.8697 |       nan      |
| M     | 0.9028 |       0.8528 |        2.7795 |          0.7784 |  nan      |  nan      |         nan      |        0.8332 |               3.9464 |                 0.6729 |     0.8681 |       nan      |
| Z     | 0.907  |       0.857  |        2.7106 |          0.6091 |  nan      |  nan      |         nan      |        0.8416 |               3.912  |                 0.9952 |     0.8816 |         0.5934 |
| S     | 0.9046 |       0.8553 |        2.9333 |          0.6821 |  nan      |  nan      |         nan      |        0.8069 |               4.5076 |                 0.8712 |     0.8593 |         0.4777 |
| A     | 0.9074 |       0.8609 |        2.8363 |          0.573  |  nan      |  nan      |         nan      |        0.8379 |               4.0486 |                 1.0645 |     0.8807 |         0.5597 |
| F     | 0.9035 |       0.8525 |        3.0435 |          0.7034 |  nan      |  nan      |         nan      |        0.8141 |               4.2425 |                 0.8943 |     0.8573 |         0.4879 |
| RP    | 0.9009 |       0.8448 |        2.9465 |          0.7106 |    0.8138 |    0.8046 |           1.9916 |        0.8629 |               4.3276 |                 1.2109 |     0.8742 |       nan      |
| RG    | 0.9022 |       0.8479 |        2.9465 |          0.7135 |    0.8153 |    0.8023 |           1.9167 |        0.86   |               4.5599 |                 0.8024 |     0.8735 |       nan      |
| RS    | 0.9024 |       0.8478 |        2.9465 |          0.6769 |    0.8112 |    0.8036 |           1.9708 |        0.8422 |               4.1407 |                 0.6222 |     0.8715 |       nan      |
| N     | 0.916  |       0.8821 |        2.6575 |          0.4435 |    0.8282 |    0.8069 |           2      |      nan      |             nan      |               nan      |   nan      |       nan      |

nnU-Net scored in 3D at 1 mm (all slices, no resampling): wt 0.9126, tc 0.8230, et 0.7889.

Fresh BraTS-Africa HD95, A minus P: -0.50 [-3.06, +1.61] mm.

Fresh BraTS-Africa HD95, F minus P: -0.39 [-2.12, +0.79] mm.

Fresh BraTS-Africa HD95, Z minus P: -0.26 [-2.29, +1.79] mm.

MSD test HD95, A minus P: -0.54 [-1.41, +0.16] mm.

MSD test HD95, F minus P: -0.27 [-0.71, +0.08] mm.

MSD test HD95, Z minus P: -0.63 [-1.43, -0.03] mm.

Round 8's tests with the Holm correction applied after the fact (this does not change round 8's pre-registered verdicts; H23c had no CI condition and H25a was a manipulation check):

| test   | threshold   |      p |   p_holm | holds_after_holm   |
|:-------|:------------|-------:|---------:|:-------------------|
| H23a   | False       | 0.6691 |   1      | False              |
| H24a   | False       | 0.2114 |   1      | False              |
| H25c   | False       | 0.108  |   0.6479 | False              |
| H23b   | True        | 0.0001 |   0.0012 | True               |
| H24b   | True        | 0.0001 |   0.0012 | True               |
| H23d   | False       | 0.2162 |   1      | False              |
| H24c   | True        | 0.5533 |   1      | False              |
| H25b   | True        | 0.0006 |   0.006  | True               |
| H25d   | True        | 0.08   |   0.5599 | False              |
| H26a   | True        | 0.0048 |   0.0432 | True               |
| H26b   | False       | 0.3236 |   1      | False              |
| H26c   | True        | 0.0084 |   0.0672 | False              |
