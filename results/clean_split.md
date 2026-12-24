# Rescoring without duplicate scans

116 pairs. Test cases with a copy in train: 41. Clean test scans: 65.

| arm                           |   runs |   all_117 |   copy_in_train |   clean |
|:------------------------------|-------:|----------:|----------------:|--------:|
| nnU-Net, 3D                   |      3 |     0.915 |           0.934 |   0.901 |
| nnU-Net with gates            |      3 |     0.915 |           0.933 |   0.901 |
| VGG-16 plain, full budget     |      3 |     0.904 |           0.925 |   0.887 |
| VGG-16 gates, full budget     |      3 |     0.903 |           0.924 |   0.886 |
| Slice attention               |      3 |     0.907 |           0.925 |   0.892 |
| Averaged slices               |      3 |     0.907 |           0.926 |   0.892 |
| VGG-16 plain, 600 steps       |      3 |     0.885 |           0.911 |   0.864 |
| VGG-16 plain, 10% of patients |      3 |     0.863 |           0.892 |   0.836 |

| Dice difference | all 117 | clean |
|---|---|---|
| nnU-Net, 3D minus VGG-16 plain, full budget | +0.012 [+0.007, +0.018] | +0.014 [+0.005, +0.024] |
| nnU-Net with gates minus nnU-Net, 3D | -0.001 [-0.002, +0.001] | +0.000 [-0.002, +0.002] |
| VGG-16 gates, full budget minus VGG-16 plain, full budget | -0.001 [-0.002, +0.001] | -0.001 [-0.003, +0.001] |
| Slice attention minus Averaged slices | -0.000 [-0.003, +0.002] | -0.001 [-0.005, +0.003] |

| 90% volume range, coverage on MSD test | all 117 | clean |
|---|---|---|
| A, score scaled by seed spread, MSD test | 88.0% | 90.8% |
| A: VGG-16 full budget, MSD test | 85.5% | 83.1% |
| B: InceptionV3 600 steps, MSD test | 88.9% | 84.6% |

Other pre-registered checks that move:

| check | all 117 | clean |
|---|---|---|
| H5a, gates on enhancing tumour, dice_bce | +0.011 [-0.002, +0.031] | +0.022 [+0.001, +0.057] |
| H5a, gates on enhancing tumour, tversky | +0.020 [+0.007, +0.039] | +0.031 [+0.010, +0.066] |
| H22c, small minus full-size plants, small tumours | +0.005 [-0.000, +0.012] | +0.008 [+0.000, +0.019] |
| nnU-Net minus 2D, small tumours | +0.028 [+0.011, +0.047] | +0.039 [+0.014, +0.071] |
| H7b, InceptionV3 at 2x input, Dice (VGG-16 on the same scans) | 0.885 (0.885) | 0.865 (0.865) |
