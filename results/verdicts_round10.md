# Round 10 verdicts

Scored by scripts/analyze_round10.py against PREREGISTRATION.md (Round 10). A test is supported when its threshold holds and its Holm-adjusted p (13 tests) is below 0.05; the uncorrected verdict is shown too. Every arm is the per-patient mean of three seeds or runs.

MSD test: 117 patients, small quarter 30. Fresh BraTS-Africa: 35. BraTS-PED: 99. BraTS-SSA: 60.

**H32a SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0026). Fresh BraTS-Africa Dice, N minus P: +0.060 [+0.024, +0.102] (P 0.8406, N 0.9006).

**H32b SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0026). BraTS-PED Dice, N minus P: +0.055 [+0.033, +0.081] (P 0.8023, N 0.8574).

**H32c NOT SUPPORTED** (uncorrected: supported; p 0.0064, Holm 0.0512). N's lead on fresh BraTS-Africa minus its lead on the MSD test: +0.048 [+0.011, +0.092] (Africa +0.060, MSD +0.012).

**H33a NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Dice, NG minus N: -0.001 [-0.002, +0.001] (N 0.9155, NG 0.9149).

**H33b NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Small quarter, NG minus N: -0.002 [-0.007, +0.003] (N 0.880, NG 0.878).

**H33c NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Distant false alarms (mL), NG minus N: +0.04 [-0.03, +0.12] (N 0.45, NG 0.49).

**H33d NOT SUPPORTED** (uncorrected: not supported; p 0.8887, Holm 1.0000). Enhancing-tumour Dice, NG minus N: +0.000 [-0.003, +0.004] (N 0.811, NG 0.812).

**H33e NOT SUPPORTED** (uncorrected: not supported; p 1.0000, Holm 1.0000). Fresh BraTS-Africa distant false alarms (mL), NG minus N: +0.13 [-0.01, +0.34] (N 1.09, NG 1.23).

**H34a SUPPORTED** (uncorrected: supported; p 0.0026, Holm 0.0234). BraTS-PED Dice, RP minus P: +0.011 [+0.004, +0.019] (RP 0.8133).

**H34b NOT SUPPORTED** (uncorrected: not supported; p 0.6941, Holm 1.0000). BraTS-PED Dice, RP minus RW: +0.001 [-0.006, +0.009] (RW 0.8120).

**H34c NOT SUPPORTED** (uncorrected: supported; p 0.0258, Holm 0.1806). Fresh BraTS-Africa Dice, RP minus RW: +0.025 [+0.002, +0.060] (RP 0.8629, RW 0.8378).

**H35a SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0026). Dice, N minus P: +0.012 [+0.007, +0.018] (P 0.9038, N 0.9155).

**H35b SUPPORTED** (uncorrected: supported; p 0.0002, Holm 0.0026). Small quarter, N minus P: +0.028 [+0.011, +0.048] (P 0.852, N 0.880).

## Descriptive

Every arm (HD95 in mm, false alarms in mL per patient; N0 is round 9's single nnU-Net run; RW's untrained sub-region outputs are not scored; HD95 is undefined when a run finds no tumour, which happened for one BraTS-PED patient in 3 of 42 runs, and those patients are left out of HD95 only):

| arm   |   dice |   dice_small |   hd95_median |   fp_distant_ml |   tc_dice |   et_dice |   africa_dice |   africa_fp_distant_ml |   ped_dice |   ped_hd95_median |   ped_fp_distant_ml |   ssa_dice |
|:------|-------:|-------------:|--------------:|----------------:|----------:|----------:|--------------:|-----------------------:|-----------:|------------------:|--------------------:|-----------:|
| P     | 0.9038 |       0.852  |        3.0607 |          0.7654 |  nan      |  nan      |        0.8406 |                 1.2842 |     0.8023 |           11.7205 |              5.2895 |     0.8646 |
| G     | 0.9032 |       0.8503 |        3.0111 |          0.7072 |  nan      |  nan      |        0.8364 |                 0.9142 |     0.8069 |            9.6479 |              4.8581 |     0.8664 |
| C     | 0.9061 |       0.8594 |        2.8363 |          0.673  |  nan      |  nan      |        0.8284 |                 0.9059 |     0.8091 |            8.3575 |              4.8098 |     0.8697 |
| M     | 0.9028 |       0.8528 |        2.7795 |          0.7784 |  nan      |  nan      |        0.8332 |                 0.6729 |     0.805  |            6.7695 |              4.5166 |     0.8681 |
| Z     | 0.907  |       0.857  |        2.7106 |          0.6091 |  nan      |  nan      |        0.8416 |                 0.9952 |     0.8217 |            6.1114 |              5.0017 |     0.8816 |
| S     | 0.9046 |       0.8553 |        2.9333 |          0.6821 |  nan      |  nan      |        0.8069 |                 0.8712 |     0.7834 |            9.3794 |              5.0346 |     0.8593 |
| A     | 0.9074 |       0.8609 |        2.8363 |          0.573  |  nan      |  nan      |        0.8379 |                 1.0645 |     0.8283 |            6.2639 |              4.6284 |     0.8807 |
| F     | 0.9035 |       0.8525 |        3.0435 |          0.7034 |  nan      |  nan      |        0.8141 |                 0.8943 |     0.8026 |            9.6311 |              4.8557 |     0.8573 |
| RP    | 0.9009 |       0.8448 |        2.9465 |          0.7106 |    0.8138 |    0.8046 |        0.8629 |                 1.2109 |     0.8133 |            6.6653 |              4.6015 |     0.8742 |
| RG    | 0.9022 |       0.8479 |        2.9465 |          0.7135 |    0.8153 |    0.8023 |        0.86   |                 0.8024 |     0.8073 |            8.2526 |              4.5486 |     0.8735 |
| RS    | 0.9024 |       0.8478 |        2.9465 |          0.6769 |    0.8112 |    0.8036 |        0.8422 |                 0.6222 |     0.8065 |            7.0819 |              4.213  |     0.8715 |
| RW    | 0.9038 |       0.8538 |        3.1042 |          0.7699 |  nan      |  nan      |        0.8378 |                 0.9971 |     0.812  |            9.731  |              5.1925 |     0.8684 |
| N     | 0.9155 |       0.8797 |        2.5966 |          0.4504 |    0.8328 |    0.8113 |        0.9006 |                 1.0914 |     0.8574 |            4.1243 |              3.75   |     0.8854 |
| N0    | 0.916  |       0.8821 |        2.6575 |          0.4435 |    0.8282 |    0.8069 |        0.8935 |                 1.0841 |     0.8571 |            3.8891 |              3.7809 |     0.882  |
| NG    | 0.9149 |       0.8777 |        2.5966 |          0.4904 |    0.8341 |    0.8116 |        0.8959 |                 1.2259 |     0.8623 |            3.7594 |              3.6501 |     0.8893 |

Run-to-run spread of mean Dice (nnU-Net arms):

| arm   | file               |   runs | dice_per_run         |     sd |
|:------|:-------------------|-------:|:---------------------|-------:|
| N     | test_metrics.csv   |      3 | 0.9160 0.9147 0.9157 | 0.0007 |
| NG    | test_metrics.csv   |      3 | 0.9134 0.9150 0.9161 | 0.0014 |
| N     | africa_metrics.csv |      3 | 0.8935 0.9031 0.9053 | 0.0063 |
| NG    | africa_metrics.csv |      3 | 0.8899 0.9030 0.8949 | 0.0066 |
| N     | ped_metrics.csv    |      3 | 0.8571 0.8596 0.8554 | 0.0021 |
| NG    | ped_metrics.csv    |      3 | 0.8582 0.8651 0.8637 | 0.0037 |

Finest 3D gate, mean value by distance from the tumour (20 MSD test patients, 128-voxel cube around the tumour):

| model               |   in_tumour |   0_5mm |   5_15mm |   beyond_15mm |
|:--------------------|------------:|--------:|---------:|--------------:|
| r10_nnunet_gated_s0 |       0.554 |   0.506 |    0.399 |         0.298 |
| r10_nnunet_gated_s1 |       0.574 |   0.498 |    0.389 |         0.259 |
| r10_nnunet_gated_s2 |       0.517 |   0.369 |    0.28  |         0.209 |

MSD test HD95, N minus P: +0.01 [-1.90, +2.21] mm.

MSD test HD95, NG minus N: +0.84 [+0.13, +1.81] mm.

MSD test HD95, RP minus P: -0.41 [-1.28, +0.26] mm.

Fresh BraTS-Africa HD95, N minus P: -0.47 [-3.60, +2.36] mm.

Fresh BraTS-Africa HD95, NG minus N: +0.19 [-0.74, +1.08] mm.

Fresh BraTS-Africa HD95, RP minus P: -0.20 [-0.93, +0.44] mm.

BraTS-PED HD95, N minus P: -11.75 [-15.52, -8.36] mm.

BraTS-PED HD95, NG minus N: -0.64 [-1.54, +0.27] mm.

BraTS-PED HD95, RP minus P: -3.35 [-5.64, -1.38] mm.

N on test, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.9120.

NG on test, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.9115.

N on africa, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8989.

NG on africa, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8944.

N on ssa, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8850.

NG on ssa, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8887.

N on ped, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8550.

NG on ped, whole-tumour Dice in 3D at 1 mm (all slices, no resampling): 0.8600.
