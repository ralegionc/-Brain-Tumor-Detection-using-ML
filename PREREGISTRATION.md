# Pre-registration

Written 2026-10-30, before any model was trained. Not edited after results came in;
any later change goes in a dated addendum at the bottom.

## Setup

- Data: Medical Segmentation Decathlon Task01 (484 BraTS 2016/17 volumes, 4 MRI sequences).
  Inputs are FLAIR, T1gd and T2w; the target is whole tumour (oedema + non-enhancing + enhancing).
- Patient-level split by hash: 314 train, 53 val, 117 test. Test is touched once per run.
- 2D axial slices at 128 x 128 (1.75 mm pixels), U-Net decoders on ImageNet encoders
  (VGG-16-BN, VGG-19-BN, InceptionV3), with or without additive attention gates on the skips.
- Every run: 600 steps, batch 16, AdamW 3e-4, cosine decay, final weights (no checkpoint picking).
- Metrics are per 3D test volume: Dice, IoU, sensitivity, precision, HD95, HD, plus error patterns:
  false-positive volume within 5 mm of the true tumour (boundary) and beyond it (distant),
  false-positive components touching no tumour, and missed lesions.

## Hypotheses

**H1a, attention and false alarms.** Attention gates reduce distant false-positive volume
per patient compared with the same encoder without gates. Supported if the paired median
difference is negative for all three encoders, and the bootstrap 95% CI excludes 0 for at
least two of them and for the pooled InceptionV3 seed replicates.

**H1b, attention and overlap.** Attention gates raise mean Dice by at least 0.01 over the
matching plain model. Supported if this holds for at least two of three encoders and for
the InceptionV3 seed average.

**H2a, Tversky trades precision for sensitivity.** Tversky (alpha 0.3, beta 0.7) and focal
Tversky give higher mean sensitivity and lower mean precision than Dice+BCE.

**H2b, plain BCE under-segments.** Plain BCE gives the lowest mean sensitivity of the six losses.

**H3, encoders.** No directional prediction. Reported descriptively.

## Noise floor

Each configuration outside phase C has one training seed, so a test-set CI covers patient
sampling but not training randomness. The spread of the three InceptionV3 seeds (with and
without gates) is the yardstick: a difference between single-seed runs smaller than that
spread is reported as not distinguishable from seed noise, whatever its CI says.

## Addendum 2026-10-30, before any test result

The first queued run was stopped at step 225 of 600. Its validation Dice looked fine (0.77),
but background pixels sat at probability ~0.25 because the output bias started at 0 and
Adam at 3e-4 moves it only ~0.07 in 225 steps. The output bias now starts at the tumour
prior (log(0.02 / 0.98)), as in the focal-loss paper. A 90-step check reached validation
Dice 0.853 with background probability 0.015. All runs restart from scratch with this
initialisation; nothing else in the setup or hypotheses changed, and no test volume had
been evaluated.

## Round 2, written 2026-10-31 after round 1 results and before any round 2 training or evaluation

Round 1 left four questions open. Each is tested below with the same training budget
(600 steps, batch 16) and the same per-patient paired bootstrap unless stated.

### H4, is a loss function just a threshold?

Tversky at threshold 0.5 found more tumour than Dice+BCE (sensitivity 0.910 vs 0.861) at a
cost in precision. A plainer route to the same trade-off is to lower Dice+BCE's threshold.
Both gated InceptionV3 seed-0 models are re-run on the validation and test sets with full
probability maps. On the **validation** set, pick t*, the threshold at which Dice+BCE's mean
sensitivity first reaches Tversky's mean validation sensitivity at 0.5. Then on the **test** set,
compare Dice+BCE at t* with Tversky at 0.5:

- **"Threshold is enough"** if the paired mean Dice difference (Dice+BCE at t* minus Tversky)
  has a 95% CI lower bound above -0.005 and the two test sensitivities are within 0.01.
- **"Tversky adds something"** if the CI upper bound is below 0.
- Otherwise inconclusive. The full sensitivity and precision curves are descriptive.

### H5, sub-regions: enhancing tumour

Enhancing tumour (label 3) is smaller and more imbalanced than whole tumour. Same slices,
target swapped. Runs: InceptionV3 {plain, gates} x {Dice+BCE, Tversky}, seed 0, plus
{plain, gates} Dice+BCE seed 1 as a noise floor. Patients with no enhancing tumour score
Dice 1 if the prediction is empty and 0 otherwise (BraTS convention), and are counted.

- **H5a.** Gates raise enhancing-tumour Dice by at least 0.01 over plain, for both losses and
  for the seed-pooled Dice+BCE pair.
- **H5b.** Tversky raises enhancing-tumour Dice over Dice+BCE (paired CI excludes 0) for both
  the plain and the gated model. If it only trades precision for sensitivity again, H5b fails.

### H6, attention gates on scans that keep the skull

BraTS is skull-stripped, so the "fat tissue" false positives attention gates are meant to
suppress cannot occur there. The LGG segmentation set (Buda et al. 2019, 110 TCGA lower-grade
glioma patients, pre-contrast T1, FLAIR, post-contrast T1, FLAIR-abnormality masks) is not
skull-stripped: scalp fat and skull are in every slice. Split by patient hash: 30% test,
10% validation, 60% train. Slices are 256 px resampled to 128 px; the source pixel spacing is
not stored in the files, so volumes use a nominal 1.9 x 1.9 x 3 mm voxel and are only compared
within this dataset. Runs: InceptionV3 {plain, gates} x seeds {0, 1, 2}, Dice+BCE.

Because round 1 showed the median distant false-positive change is pinned at 0 when many
patients have none, H6 uses the mean.

- **H6a.** Gates cut distant (>5 mm from tumour) false-positive volume: the seed-pooled mean
  per-patient change is negative with a CI excluding 0, and the mean is negative for each seed.
- **H6b.** Gates raise seed-pooled mean Dice by at least 0.01.

### H7, encoders, replicated

- **H7a.** VGG-16 beats InceptionV3 on whole-tumour Dice with three seeds each (VGG-16 seeds 1
  and 2, plain and gated, are added): the seed-averaged per-patient difference has a CI that
  excludes 0 for both plain and gated models.
- **H7b.** InceptionV3's deficit is about input resolution. InceptionV3 plain, Dice+BCE, seed 0
  is retrained with each 128 px slice upsampled 2x inside the network (prediction downsampled
  back, so labels and metrics are unchanged). Supported if its test Dice closes at least half
  the round 1 gap to VGG-16 plain seed 0, that is reaches 0.877 (InceptionV3 0.868, VGG-16 0.885).
- The VGG-16 seed runs also give a three-seed check of H1 on VGG-16 (descriptive).

## Round 3, written 2026-11-02 after round 2 results and before any round 3 code was run

Round 2 left one gate effect standing in all four settings: fewer false alarms within 5 mm of
the tumour. Round 3 asks what produces it (H8) and whether gates help when a model meets a
different dataset (H9). Metrics, bootstrap and seed pooling are as in rounds 1 and 2.

### H8, what the gates do at the tumour edge (no new training)

Models: the six gated whole-tumour MSD models with Dice+BCE (InceptionV3 seeds 0-2, VGG-16
seeds 0-2), each paired with its plain partner where a comparison needs one. Test set: the 117
MSD test patients.

Gate profile. Each gate map is upsampled to 128 px. On every slice that contains tumour,
in-plane distance to the true tumour boundary is computed (1.75 mm pixels) and each brain pixel
is binned: inside tumour (>5 mm, 0-5 mm from the edge), outside (0-5 mm, 5-15 mm, >15 mm), plus
pixels outside the brain. Mean gate value per bin per patient.

- **H8a.** The finest gate suppresses the band just outside the tumour: per patient, mean gate
  value 0-5 mm outside the tumour minus mean gate value >15 mm from it is negative, with a CI
  excluding 0, in all six models. Other gate levels are reported, not scored.

Gate ablation. At test time every gate map is replaced by its own per-slice spatial mean, which
keeps the overall scale of the skip features and removes where the gate looks.

- **H8b.** Spatial gating causes the tighter edge: false-positive volume within 5 mm of the
  tumour rises under ablation (per-patient change, ablated minus intact, pooled over the three
  seeds, CI excludes 0) for both encoders. If ablation lowers an encoder's mean Dice by more
  than 0.05, H8b is scored uninterpretable for that encoder (the network is broken, not
  un-gated).
- Descriptive only: ablating one gate level at a time and setting all gates to 1, on seed 0 of
  each encoder; distant false alarms and Dice under every ablation.

### H9, gates across datasets

Models: InceptionV3 {plain, gates} x seeds {0, 1, 2}, Dice+BCE, 600 steps, trained on MSD exactly
as in round 1 except for the input channels, which are pre-contrast T1, FLAIR and post-contrast
T1 (T1gd) to match the LGG set. Test: all 110 LGG patients (none were seen in training), each
slice rotated 90 degrees to MSD orientation, with the LGG preprocessing of round 2 (z-score over
the whole head, skull and scalp kept). Predictions are rotated back and scored against the LGG
masks at the nominal LGG voxel size.

- **H9a.** Gates cut distant false alarms on the unseen dataset: seed-pooled mean per-patient
  change (gates minus plain) is negative with a CI excluding 0, and negative for every seed.
- **H9b.** Gates raise seed-pooled mean Dice on the unseen dataset by at least 0.01.
- Sensitivity analysis: both repeated without the 12 LGG patients whose pre- or post-contrast
  T1 was replaced by a copy of FLAIR in the source data.
- Descriptive only: the cost of the dataset shift (MSD-trained vs the round 2 LGG-trained models
  on the same 33 LGG test patients), the reverse direction (LGG-trained models on the 117 MSD
  test patients, rotated the other way), and the new MSD models' in-domain Dice against round 1.

## Round 4, written 2026-11-02 before any round 4 training

Every model so far trained for 600 steps of batch 16, about a quarter of an epoch, on a CPU.
Round 4 asks whether the main conclusions survive about 40 times that budget, on a Kaggle GPU.

Recipe: identical to round 1 (MSD whole tumour, FLAIR/T1gd/T2w, same slices and split, same
augmentation, AdamW 3e-4, cosine decay, batch 16, final weights, no checkpoint picking) except
24,500 steps (10 epochs), 300 warmup steps, and fp16 autocast with the loss in fp32. The slice
arrays are rebuilt on Kaggle from the same MSD tar and checked against SHA-256 hashes of the
local arrays before training. Run order, which is also the drop order if GPU time runs out
(runs are dropped from the end; hypotheses that lose a run are reported as not run):

1. VGG-16 {plain, gates} x seeds {0, 1, 2}, Dice+BCE
2. VGG-16 plain, Tversky, seeds {0, 1, 2}
3. InceptionV3 plain, Dice+BCE, seeds {0, 1, 2}
4. InceptionV3 with 2x input, plain, Dice+BCE, seeds {0, 1, 2}
5. InceptionV3 with 2x input, gates, Dice+BCE, seeds {0, 1, 2}

Each hypothesis is scored as in rounds 1 and 2 (per-patient paired differences, seed-pooled,
5,000-sample bootstrap), on the 117 MSD test patients.

- **H10a.** Gates raise seed-pooled mean Dice by at least 0.01. Scored separately for VGG-16 and
  for InceptionV3 at 2x input.
- **H10b.** Gates cut mean distant (>5 mm) false-positive volume: seed-pooled CI excludes 0 and
  every seed's mean change is negative. Scored per encoder as H10a.
- **H10c.** Gates cut mean false-positive volume within 5 mm of the tumour: seed-pooled CI
  excludes 0. (Exploratory in rounds 1 and 2, where it held in all four settings; now fixed in
  advance.) Scored per encoder.
- **H11.** A lower threshold buys what Tversky buys. Per seed, t* is the highest threshold on a
  1/255 grid at which VGG-16 plain Dice+BCE reaches, on the validation set, the mean sensitivity
  of VGG-16 plain Tversky at 0.5. On the test set the seed-pooled paired Dice difference
  (Dice+BCE at t* minus Tversky at 0.5) and mean sensitivity gap decide: "threshold is enough" if
  the CI lower bound is above -0.005 and the sensitivity gap is within 0.01; "Tversky adds
  something" if the CI upper bound is below 0; otherwise inconclusive. Metrics come from
  per-patient probability histograms (256 bins), as in H4.
- **H12a.** VGG-16 beats InceptionV3 at 1x: seed-averaged per-patient Dice difference (plain
  models) has a CI excluding 0.
- **H12b.** Input size explains the gap: InceptionV3 at 2x input closes at least half of the
  VGG-16 minus InceptionV3 1x gap in seed-mean Dice (plain models).
- Descriptive only: how much every configuration gains from the longer schedule, against its
  round 1 or 2 counterpart.

## Round 5, written 2026-11-25 after round 4 results and before any round 5 code was run

Round 4 found that gates add nothing at full budget and that the edge effect of rounds 1 to 3
is gone. Round 5 asks why, whether gates matter with less data, and how reliable the full-budget
models are. Unless stated otherwise the recipe is round 4's (MSD whole tumour, FLAIR/T1gd/T2w,
24,500 steps, 300 warmup, fp16, batch 16, final weights) and scoring is as before: per-patient
paired differences on the 117 MSD test patients, seed-pooled, 5,000-sample bootstrap.

What was already seen before writing this: every round 1 to 4 test metric, the round 4
validation Dice curves (logged every 1,000 steps), and the round 4 per-patient probability
histograms only through the threshold test of H11. No calibration, per-patient uncertainty,
failure breakdown, data-fraction, 2.5D, flip or ensemble result has been computed.

New runs, all on Kaggle (two T4s), in this order, which is also the drop order if GPU time runs
out (dropped from the end; a hypothesis that loses a run is reported as not run):

1. Inference pass over the round 4 VGG-16 plain models (seeds 0 to 2), validation and test,
   with and without a left-right flip: the inputs for H16 to H19.
2. Budget series: VGG-16 {plain, gates} x seeds {0, 1, 2} at 2,000 and at 6,000 steps (warmup
   scaled to 30 and 100 steps), otherwise round 4's recipe.
3. 2.5D: VGG-16 plain, seeds {0, 1, 2}, given the slice above and below as six extra channels.
   The first convolution takes 9 channels; the centre slice gets the ImageNet weights and the
   neighbour weights start at zero, so training starts from the 2D model. At the top and bottom
   of a volume the missing neighbour is replaced by the centre slice.
4. Less data, 25%: VGG-16 {plain, gates} x seeds {0, 1, 2}, trained on 79 of the 314 training
   patients (a fixed random subset, the same for every run; validation and test unchanged).
5. Less data, 10%: the same with 32 patients (a subset of the 25% patients).

**H13, gates are equivalent to plain (margin set after seeing round 4).** In every setting, the
90% CI of gates minus plain Dice lies inside ±0.005. The margin is the round 1 seed-to-seed
spread of InceptionV3 (0.003 to 0.008) rounded, but it is chosen after the round 4 CIs were
seen, so for the round 1 to 4 settings this is a restatement, not a test. It is a real test
only for the new settings (H14 budgets and H15 fractions).

**H14, the edge effect fades with training budget.** VGG-16, gates minus plain, false-positive
volume within 5 mm of the tumour, seed-pooled. Supported if (a) the CI at 2,000 steps lies below
0, and (b) the magnitudes are non-increasing across 600 (round 2), 2,000, 6,000 and 24,500 steps
(round 4) by point estimate. Descriptive: the same series for Dice and distant false alarms.

**H15, gates help with less data.** Gates raise seed-pooled Dice by at least 0.01 over plain,
scored separately at 10% and 25% of training patients. Descriptive: edge and distant false
alarms, and the Dice cost of less data itself.

**H16, calibration.** Voxel-level calibration of the three round 4 VGG-16 plain models, from
256-bin probability histograms. ECE uses 10 equal-width probability bins over the voxels with
p >= 0.01 (the rest is almost all background far from tumour and would swamp it), weighted by
voxel count. Temperature T is fitted per seed on validation by minimising voxel log loss over
all voxels, using bin-centre logits clipped at the two end bins.
- H16a: the models are overconfident: T > 1 for every seed.
- H16b: temperature scaling cuts test ECE by at least half, for every seed.
- H16c (descriptive): ECE and Dice of the three-seed ensemble (mean probability).

**H17, flagging failed cases.** Per test patient, seed disagreement is the volume where the
three VGG-16 plain models disagree at 0.5, divided by the volume any of them predicts.
- H17a: Spearman correlation between disagreement and ensemble Dice is at most -0.4, with a
  bootstrap CI below 0.
- H17b: the 12 patients (10%) with the highest disagreement include at least 6 of the 12 with
  the lowest ensemble Dice (chance is about 1.2).
- Descriptive: the same with the ensemble's uncertain volume (0.1 < p < 0.9) in place of
  disagreement.

**H18, 2.5D.** VGG-16 plain with neighbouring slices raises seed-pooled Dice over round 4 VGG-16
plain by at least 0.005, with a CI above 0.

**H19, test-time and post-processing gains**, on the round 4 VGG-16 plain models, pooled over
seeds, each against the plain single-model prediction at 0.5:
- H19a: averaging the prediction with that of the left-right flipped input raises Dice, CI above 0.
- H19b: removing predicted 3D components smaller than a cut-off raises Dice, CI above 0. The
  cut-off is picked on validation from {0.05, 0.1, 0.25, 0.5, 1, 2} mL, separately per seed.
- H19c: the three-seed ensemble raises Dice over the seed-mean single model, CI above 0.

**Descriptive: where the models fail.** Per-patient Dice of the round 4 VGG-16 plain models
against tumour volume and number of separate lesions (Spearman), and the same for the round 3
MSD-trained models on the 110 LGG patients.

Also in this round: a pinned environment file (`requirements-lock.txt`) from the Kaggle and local
setups.

## Round 6, written 2026-11-25 after round 5 results and before any round 6 code was run

Two questions, both run on a laptop CPU with models that already exist; no new training.
What was seen before writing this: all round 1 to 5 results, including round 5's finding that
the smallest quarter of test tumours scores 0.852 Dice against about 0.92 for the rest, and
that seed disagreement tracks Dice. Nothing about conformal intervals or planted tumours has
been computed.

### H20, guaranteed tumour volume ranges (split conformal prediction)

Point estimate: V_hat, the mean of three seeds' predicted whole-tumour volumes (threshold 0.5).
Score on a calibration patient: s = |log((V + 1) / (V_hat + 1))|, volumes in mL. The interval for
a new patient is (V_hat + 1) * exp(+-q) - 1, where q is the ceil((n + 1) * 0.9)-th smallest
calibration score. Target coverage 90%. Calibration set: the 53 MSD validation patients unless
stated. Two model sets: A, round 4 VGG-16 plain (24,500 steps); B, round 3 InceptionV3 plain on
the T1w, FLAIR, T1gd channels (600 steps), the only models that can read the LGG scans.
- H20a: set A covers at least 85% of the 117 MSD test patients (90% minus about two binomial
  standard errors).
- H20b: set B covers at least 85% of MSD test patients, and under 80% of the 110 LGG patients
  (the shift breaks the guarantee).
- H20c: recalibrating set B on 20 LGG patients restores coverage: over 1,000 random splits, the
  mean coverage of the other 90 LGG patients is at least 85%. Median interval width reported.
- H20d: weighted conformal prediction (weights from a logistic-regression classifier telling MSD
  validation from LGG patients using log V_hat and the seed spread, no labels) gives at least
  85% coverage on LGG with MSD calibration only.
- H20e: dividing the score by (sigma + 0.05), where sigma is the standard deviation of the three
  seeds' log(V + 1), keeps set A's MSD test coverage at or above 85% and makes the median
  interval at least 10% narrower than the plain score.

### H21, planted tumours: is "small tumours fail" about size itself?

Recipients: the 117 MSD test patients. Donors: the largest 3D tumour component of each of the 53
validation patients (never seen in training), with its image values. A donor is scaled to a
target volume by the same zoom on all axes (linear for images, the mask re-thresholded at 0.5),
its intensities shifted per channel so its 3 mm surrounding ring matches the recipient's at the
landing spot, and blended in with a mask smoothed by a 1-voxel Gaussian. Landing spots are drawn
at random inside the recipient's brain (eroded by 3 voxels, the whole donor inside the brain),
at least 20 mm from the recipient's own tumour. Score: Dice between the planted mask and the
prediction inside the planted mask dilated by 10 mm. Model: round 4 VGG-16 plain, seed 0
(all three seeds if time allows; the verdicts use seed 0). Grid per recipient: target volumes
5, 10, 20, 40 and 80 mL, each with one natively small donor (at most 30 mL) and one natively
large donor (at least 80 mL), plus one random donor at its own size; donors and spots drawn
with a fixed seed.
- H21a, validity check: unscaled planted tumours score close to real ones. Binning by volume at
  the quartiles of real test tumour volumes, the mean absolute difference between planted and
  real mean Dice is at most 0.05. If this fails, H21b and H21c are reported but marked as
  resting on unrealistic tumours.
- H21b: size itself lowers Dice: planted Dice at 5 mL is at least 0.05 below that at 80 mL,
  pooled over donors, with a paired (per recipient) bootstrap CI excluding 0.
- H21c: it is size, not the kind of tumour that is small: at each target volume, natively small
  and natively large donors differ by less than 0.02 mean Dice, at all five volumes.
- Descriptive: planted Dice at 10 mL against depth (distance from the brain surface) and
  position, as a map.

A static demo page of test patients (predictions, seed disagreement, volume ranges, planted
examples) is built alongside; it tests nothing.

### Round 6 addendum, 2026-11-25, before the planting grid was run

A smoke test on the first one and then two test patients (22 planted tumours, Dice seen) showed
two problems with the recipe above, changed before the full run:
- Only 2 of the 53 donor tumours are at most 30 mL (the largest component of a validation
  tumour is rarely small), so "natively small" would rest on two shapes. The two donor groups
  are now the smallest quarter (at most 66 mL, 14 donors) and the largest quarter (at least
  143 mL, 14 donors). H21c compares these.
- Random spot-picking (200 tries) failed to place large tumours that would fit. Spots are now
  drawn from every position where the whole tumour fits, found exactly with a correlation of
  the forbidden voxels with the tumour mask. A tumour that fits nowhere is recorded as not
  placed; H21b uses the recipients where both 5 and 80 mL were placed.

## Round 7, written 2026-11-27, before any round 7 code was run

Round 6 found that planted tumours lose Dice fast as they shrink (0.88 at 80 mL, 0.47 at 5 mL),
that naturally small tumours are harder still than shrunken large ones (H21c failed), and that
the test set holds almost no small tumours (7 of 117 under 20 mL). Round 7 asks whether
training on planted small tumours fixes this, and whether a fix learned from shrunken tumours
carries over to naturally small ones.

**Planted-slice bank.** Recipients and donors are the 314 training patients only (no
validation or test patient is touched). Donor: the largest 3D tumour component of each training
patient. For each recipient, 8 plants, each with a donor drawn at random (never the recipient
itself), placed with the round 6 recipe (rescale, 3 mm ring intensity match, 1-voxel Gaussian
blend, whole tumour inside the eroded brain, at least 20 mm from the recipient's own tumour).
From each plant, up to 5 slices touched by the planted tumour are kept, drawn at random; their
label is the recipient's own tumour plus the planted one. Two banks, built with fixed seeds:
- **Small bank (arm S):** target volume drawn log-uniformly between 3 and 30 mL.
- **Native bank (arm N, control):** donors at their own size. This controls for copy-paste as
  such (more tumour pixels, blend edges) without the shrinking.

**Training.** VGG-16, no gates, Dice + BCE, 24,500 steps, warm-up 300, seeds 0, 1 and 2: the
round 4 recipe, whose three runs are the baseline (arm B). In arms S and N, each sample of a
batch is replaced by a random bank slice with probability 0.25; flips and intensity jitter apply
as usual. Run on Kaggle T4 GPUs like rounds 4 and 5.

**Evaluation.** The 117 test patients, per patient Dice averaged over the three seeds, paired
bootstrap CIs over patients (95% unless stated). "Small" means the smallest quarter of test
tumours by true volume (at most 47.3 mL, 30 patients). The round 6 planting grid (validation
donors, test recipients, same seeds, so the same plants) is rerun for all three arms and all
three seeds, using the seed-mean Dice per plant.

- H22a, no harm: S minus B overall Dice has a 90% CI lower bound above -0.005.
- H22b, real small tumours: S minus B Dice on the small quarter is at least +0.01, CI above 0.
- H22c, size-specific: S minus N Dice on the small quarter has a CI above 0.
- H22d, planted, the kind it trained on: averaged over 5 and 10 mL plants from naturally large
  donors, S minus B planted Dice is at least +0.10.
- H22e, transfer to naturally small tumours: averaged over 5 and 10 mL plants from naturally
  small donors, S minus B is above 0 (CI above 0, per recipient) and at least half the H22d gain.
- H22f, false alarms: S minus B mean distant false-positive volume is below +0.5 mL.
- Descriptive: missed lesions of at least 0.1 mL; S and N against B at every planted size;
  each seed separately.

My expectation, written down so it can be wrong: H22a, H22d and H22f hold; H22b is the
uncertain one, because the bank teaches small blended shapes and the test set has few small
tumours; H22e holds only partly. The planted-grid hypotheses use the same planting recipe for
training and testing, so a model could learn the blend itself; H22b and H22c, on real tumours,
are the ones that cannot be gamed that way.

### Round 7 addendum, 2026-11-27, before any round 7 training

A smoke test of the bank builder on the first 3 training patients (no model involved) placed
only 4 of 24 native-size plants: a full-size tumour rarely fits in a brain that already holds
one, 20 mm away. The builder now redraws the donor until a plant fits, up to 60 draws per
recipient, for both banks. With this, all 48 plants on the first 6 patients were placed in both
banks. The native bank therefore leans towards the donors that fit (median 41 mL on those 6
patients, against 94 mL for all donors); its volume spread is reported with the results. The
banks are built inside the Kaggle notebook, not uploaded.

## Round 8, written 2026-12-04, before any round 8 code was run

Rounds 1 to 5 found that attention gates never change Dice beyond seed noise once training is
long enough. Three reasons stood out: the gates repeat a job the U-Net already does (finding
the tumour), the trained gates are open on much of the brain (H8a failed: they act as a
spotlight, not an edge filter), and a 2D slice gives them no context from above or below. The
one place they helped was a dataset shift (H9a: 10.4 mL fewer far false alarms on skull-on LGG
scans). Round 8 tests four ways to give attention a job the network cannot already do, each
judged where there is room to improve: small tumours, planted tumours and a new dataset, not
only the overall score, which sits near 0.90.

**Arms.** All VGG-16, Dice + BCE, 24,500 steps, warm-up 300, seeds 0, 1 and 2, on Kaggle T4s,
the round 4 recipe. Existing arms are reused, not retrained:
- **P**, plain U-Net (round 4). **G**, attention gates (round 4). **C**, plain 2.5D with the
  slices 1 mm above and below as extra input channels (round 5, H18).
- **M, mirror attention (new).** A healthy brain is close to left-right symmetric and a tumour
  breaks that. In the stored slices the left-right axis is the image's first axis, and the
  brain midline sits within half a pixel of the image centre (checked on 400 test slices before
  writing this; the flipped brain mask overlaps the original with IoU 0.90). After the encoder,
  the features at strides 4, 8 and 16 each pass through a mirror block: queries from the
  feature map, keys and values from the same map flipped left-right, attention over a 5 x 5
  window around the mirrored position (to absorb small head tilts), inner width
  min(channels, 64). The block adds a 1 x 1 convolution of [own feature minus matched mirror
  feature, matched mirror feature] to the feature, with that convolution initialised to zero,
  so training starts from the plain U-Net.
- **Z, slice attention (new).** Round 5's 2.5D used neighbours 1 mm away, which are close to
  copies of the centre slice. Z takes the slices 4 mm above and below (the centre slice stands
  in for one that is missing), runs the shared encoder on all three, and at every encoder level
  lets each pixel of the centre slice attend over the three slices at that pixel (query from
  the centre, keys and values from all three, inner width min(channels, 64)). The result is
  added through a zero-initialised 1 x 1 convolution, as in M.
- **S, supervised gates (new).** Gated U-Net as in G, plus an extra loss that teaches each gate
  where the tumour is: binary cross-entropy between each of the four gate maps and the tumour
  mask dilated by 2 pixels (3.5 mm) and max-pooled to that gate's resolution, averaged over the
  four gates, weight 0.25. Tumour-free slices get an all-zero target.

**Test sets.** (1) The 117 MSD test patients. (2) The round 6 planting grid (validation donors,
test recipients, same seeds, so the same plants), rerun for M, Z and S. (3) **BraTS-SSA**, new:
the 60 labelled training cases of the BraTS 2023 Sub-Saharan Africa challenge (Adewole et al.
2023; Kaggle copy aiocta/brats2023-ssa-training-dataset), scanned on different, often
lower-field, machines in a different population. It is skull-stripped and on the same 1 mm
atlas grid as MSD, so unlike LGG it tests a scanner and population shift without the scalp.
It goes through the MSD pipeline unchanged (FLAIR, T1gd, T2w; z-score inside the brain; crop
to 224; area resampling to 128; slices with under 5% brain dropped; whole tumour = any label).
The in-plane orientation is picked, before any model sees these scans, as the one of the 8
flips and rotations whose mean brain mask best overlaps the MSD test set's mean brain mask.
No model is trained or tuned on BraTS-SSA.

**Statistics.** Per patient, metrics are averaged over the three seeds; paired bootstrap CIs
over patients, 95% unless stated. "Small" is the smallest quarter of MSD test tumours by true
volume (at most 47.3 mL, 30 patients), as in round 7. Distant false alarms are predicted
tumour more than 5 mm from any true tumour, as in round 1. Planted results use the seed-mean
Dice per plant over 5 and 10 mL plants from both donor groups.

H23, mirror attention:
- H23a: M minus P Dice on the small quarter is at least +0.01, CI above 0.
- H23b, no harm: M minus P overall Dice has a 90% CI lower bound above -0.005.
- H23c: on 5 and 10 mL planted tumours, M minus P mean Dice is at least +0.05.
- H23d: on BraTS-SSA, M minus P Dice is at least +0.01, CI above 0 (symmetry does not depend on
  the scanner, so it should travel).

H24, slice attention:
- H24a: Z minus P Dice on the small quarter is at least +0.01, CI above 0.
- H24b, no harm: Z minus P overall Dice has a 90% CI lower bound above -0.005.
- H24c: Z minus C overall Dice has a CI above 0 (wider neighbours with attention beat 1 mm
  neighbours stacked as channels).

H25, supervised gates:
- H25a, manipulation check: in every S seed, the finest gate averages at least 0.7 inside the
  tumour and at most 0.1 more than 15 mm from it (the round 3 gate probe, MSD test). If this
  fails, the supervision did not take and H25b to H25d say nothing about supervised gates.
- H25b: S minus P distant false alarms on MSD test have a CI below 0.
- H25c: S minus P Dice on the small quarter is at least +0.01, CI above 0.
- H25d: S minus G overall Dice has a CI above 0 (supervision makes gates matter).

H26, attention under a dataset shift (BraTS-SSA):
- H26a, replication of H9a: G minus P distant false alarms have a CI below 0, and each seed pair
  is lower.
- H26b: G minus P Dice is at least +0.01, CI above 0.
- H26c: S minus P distant false alarms have a CI below 0.

Descriptive, no verdicts: HD95 for every arm on every test set (the earlier rounds computed it
but rounds 6 and 7 did not report it); every arm on every test set; each seed separately;
planted Dice by size; for M, Dice with the mirror blocks switched off at test time; for Z, the
mean attention weight on each neighbour; the gate profile of G at full budget for comparison
with S.

This round makes 14 tests with no correction for multiplicity, so about one could pass by
chance even if nothing works; a single passing test should be read with that in mind.

My expectation, written down so it can be wrong: H23b and H24b hold (both blocks start at zero
and can be ignored), H25a holds by construction, and H24c fails (round 5 found almost nothing in
context). H23a and H23d are the ones I am least sure of and most interested in. H26a may fail:
the LGG effect may have been about the scalp, which BraTS-SSA does not have.

### Round 8 addendum, 2026-12-04, before the full round 8 run

A 60-step smoke run on Kaggle checked the plumbing: every new arm trains, and every extra
evaluation runs. It is the only time the BraTS-SSA scans were seen by a model before the full
run, and only by 60-step models whose scores are not used. The orientation check picked the
scans' own orientation (mean-mask overlap 0.925; the left-right mirror image scored 0.912 and
every other choice 0.54 to 0.59; the models are trained with left-right flips, so that near tie
does not matter). BraTS-SSA gives 60 patients and 7,590 slices. Timing from the smoke run puts
arm Z at about 0.33 s a step, so the full run is close to the 11.5 hour limit; the jobs are
queued so that, if time runs short, the planting grid for arm Z is the part that is dropped.

## Round 9, written 2026-12-05 after round 8 results and before any round 9 code was run

Round 8 left six loose ends. All the 2D versions sit between 0.903 and 0.907 Dice, with no
outside reference to say whether that is good or a ceiling. Only the whole tumour has been
tested at full budget, although attention may matter more on the small, scattered enhancing
tumour. Slice attention spread its weight almost evenly over the three slices, so it may be
plain averaging. Supervised gates shut almost completely away from the tumour (0.004) and did
worst on small planted tumours. Round 8 made 14 tests without a multiplicity correction. And
the best single result of round 8, slice attention on BraTS-SSA (+0.017 Dice), was not a
pre-registered test and was found on data that has now been looked at.

**New arms.** VGG-16, Dice + BCE, 24,500 steps, warm-up 300, seeds 0, 1 and 2, on Kaggle T4s,
the round 4 recipe, unless stated. Round 4, 5 and 8 arms are reused, not retrained
(P plain, G gates, C 2.5D with 1 mm neighbours, M mirror, Z slice attention, S supervised gates).
- **A, averaged slices.** Exactly Z, except that the attention weights are fixed at one third
  for each of the three slices (no queries or keys). The value projection and the zero-initialised
  output convolution are kept, so A and Z differ only in whether the weights are learned.
- **F, supervised gates with a floor.** Exactly S, except that the gate target is never below
  0.2: target = max(dilated tumour mask, 0.2). The idea: a gate at 0.004 erases the fine skip
  features that a faint new lesion needs; a gate held near 0.2 keeps them while still ranking
  tumour above brain. (Round 8's write-up suggested scaling the 2 px padding with tumour size
  instead; the gate profile points at the near-zero far-field value, not the padding, so that is
  what is changed.)
- **Three-region models RP, RG, RS.** Plain, gated and supervised-gate versions with three
  outputs instead of one: whole tumour (any label), tumour core (labels 2 and 3: non-enhancing
  and enhancing tumour) and enhancing tumour (label 3), the standard BraTS regions. Each output
  has its own sigmoid; the loss is Dice + BCE per region, averaged over the three. In RS the
  gates are supervised with the whole-tumour mask as in S. The region masks go through the same
  crop, area resampling (each region separately, kept where at least half covered) and slice
  selection as the whole-tumour mask, and are checked to rebuild the stored whole-tumour mask
  exactly.
- **N, nnU-Net reference.** nnU-Net v2 (Isensee et al. 2021), 3d_fullres configuration,
  region-based training on the same three regions, the same three input channels (FLAIR, T1gd,
  T2w), trained on the same training patients with the same validation patients as its
  validation fold, one seed. The default 1,000 epochs do not fit in a Kaggle session; the
  number of epochs is fixed in an addendum from smoke-run timing, before the full run, as the
  most that fits in 10.5 hours, and the final checkpoint is used. Its predictions are made at
  the original 1 mm resolution and then passed through the same crop, resampling and slice
  selection as the 2D data, so it is scored on exactly the pixels the 2D models are scored on.
  Its 1 mm 3D scores are reported too, descriptively. N's result says where 2D at 128 px stands,
  not that nnU-Net would not do better with its full schedule.

**Test sets.** (1) The 117 MSD test patients. (2) The round 6 planting grid (same plants), for F.
(3) **Fresh BraTS-Africa**, new: the BraTS-Africa release (Kaggle copy
yakunokamizen/brats-africa) has 95 glioma cases; 60 of them are the BraTS-SSA cases used in
round 8. The other 35 have never been seen by any model or by me. They go through the round 8
BraTS-SSA pipeline unchanged, with the orientation chosen the same way before any model sees
them. The 51 non-glioma cases in that release are not used. (4) The round 8 BraTS-SSA 60, now
descriptive only.

**Statistics.** As round 8: per patient, metrics averaged over seeds; paired bootstrap CIs over
patients (10,000 resamples), 95% unless stated. "Small" is the smallest quarter of MSD test
tumours by whole-tumour volume (30 patients). For enhancing tumour, Dice is 1 when the truth and
the prediction are both empty and 0 when only one is; "small enhancing" is the smallest quarter
by enhancing volume among patients that have any. New this round: each test also gets a one-sided
bootstrap p-value for its CI condition, and **the verdicts are Holm-corrected** over all tests
below except the manipulation check H30a (family-wise error 0.05). A test is supported only if
its threshold holds and its Holm-adjusted p is below 0.05. The uncorrected verdict is shown
alongside. For the equivalence test H29a the p-value is the larger of the two one-sided p-values
for the bounds at -0.005 and +0.005 (TOST), tested at 0.05 one-sided (the 90% CI).

H27, a reference point:
- H27a: N minus P whole-tumour Dice on the MSD test is at least +0.01, CI above 0.
- H27b: N minus P whole-tumour Dice on the small quarter is at least +0.02, CI above 0.
- H27c: N minus RP enhancing-tumour Dice is at least +0.03, CI above 0.

H28, attention on the sub-regions (MSD test):
- H28a: RG minus RP enhancing-tumour Dice is at least +0.01, CI above 0.
- H28b: RS minus RP enhancing-tumour Dice is at least +0.01, CI above 0.
- H28c: RS minus RP enhancing-tumour Dice on the small-enhancing quarter is at least +0.02, CI
  above 0.
- H28d, no harm: RP minus P whole-tumour Dice has a 90% CI lower bound above -0.005.

H29, is slice attention just averaging?
- H29a: Z minus A overall MSD Dice has a 90% CI inside [-0.005, +0.005] (supported means the
  learned weights add nothing measurable).
- H29b: on fresh BraTS-Africa, Z minus A Dice has a CI above 0 (learned weights help under a shift).

H30, gates with a floor:
- H30a, manipulation check: in every F seed, the finest gate averages at least 0.7 inside the
  tumour and between 0.1 and 0.35 more than 15 mm from it. If this fails, H30b and H30c say
  nothing about the floor.
- H30b: on 5 and 10 mL planted tumours, F minus S mean Dice is at least +0.03, with a paired
  bootstrap CI over plants above 0.
- H30c: F minus P distant false alarms on the MSD test have a CI below 0.

H31, round 8's shift results on fresh patients (fresh BraTS-Africa, 35 patients):
- H31a: Z minus P Dice has a CI above 0.
- H31b: Z minus C Dice has a CI above 0.
- H31c: S minus P distant false alarms have a CI below 0 (repeats H26c).
- H31d: G minus P distant false alarms have a CI below 0 (repeats H26a).

That is 16 tests, 15 of them under the Holm correction.

Descriptive, no verdicts: HD95 everywhere; tumour-core results; N at 1 mm in 3D; every arm on
fresh BraTS-Africa and on the round 8 BraTS-SSA 60; A's planted grid if time allows; the round 8
verdicts again with the Holm correction applied after the fact (labelled as such, and not
changing round 8's pre-registered verdicts).

My expectation, written down so it can be wrong: H27a and H27c hold (3D at full resolution
should beat 2D at 128 px), H27b is uncertain. H28a to H28c fail (the gates have not helped
anywhere else), H28d holds. H29a holds and H29b fails: I think the round 8 shift gain came from
seeing neighbours at all. H30a holds by construction, H30b is the one I am least sure of, and H30c
may fail because the floor gives back some of the false-alarm gain. H31: with 35 patients the
CIs will be wide, so I expect H31a to fail even if the effect is real, and H31c and H31d to be
uncertain. After Holm, I expect at most the H27 tests to survive.

### Round 9 addendum, 2026-12-05, before the full round 9 runs

**How the p-values are computed.** For a test whose condition is a 95% CI, the p-value is twice
the one-sided bootstrap p-value (the share of resamples on the wrong side of the bound), capped
at 1. That way, p below 0.05 means the same as the 95% CI excluding the bound. For the two 90% CI
tests (H28d, and H29a by TOST) the p-value is the one-sided value, tested at 0.05. This is what
scripts/analyze_round9.py does. The script was written and dry-run on round 8 data before any
round 9 model was trained.

**The 2D smoke run.** A 60-step smoke run on Kaggle checked the plumbing for all 15 new 2D runs,
the tumour-core and enhancing masks, both extra test sets, F's gate profile, and both planting
grids. All of them ran. The tumour-core and enhancing scores are written for the three-region
runs.

The fresh BraTS-Africa set has the expected 35 gliomas, 4,488 slices, and no patient shared with
the round 8 BraTS-SSA 60. In that release the cases are also named BraTS-SSA-*, so the check is
by case name and not by folder. The orientation check again picked the scans' own orientation:
mean-mask overlap 0.907, against 0.900 for the left-right mirror and 0.51 to 0.56 for every other
choice.

The smoke models (60 steps) saw these scans, but their scores are not used and nothing was tuned
on them.

**The nnU-Net smoke run.** The first smoke run failed before training. nnU-Net records its
trainer's constructor arguments by name, so a custom trainer cannot take *args. The epoch count
is now set in initialize(), before the learning-rate schedule is built from it. Nothing about the
model or data changed. A second smoke run will time one epoch.

The epoch count for N is fixed before N's full run. It is the largest multiple of 50 that fits in
the time left after conversion, preprocessing, and 1.6 hours for prediction and scoring, using the
smoke run's epoch time plus 10%. It is recorded in a note below before that run starts. If that
count is under 150, N is still run and reported, but the README says it is a short nnU-Net, not
the 1,000-epoch default.

**Note, 2026-12-06, before N's full run.** The second nnU-Net smoke run trained 2 epochs at 225 s
each (247.5 s with the 10% margin). The download took 9 minutes. Conversion and preprocessing of
the 30 smoke cases took about 2 minutes, which scales to about 35 minutes for all cases, so I
allow 1 hour before training. That leaves 11.5 - 1.0 - 1.6 = 8.9 hours, or 129 epochs. The
largest multiple of 50 that fits is **100 epochs**. That is under 150, so N is reported as a
short nnU-Net (100 epochs, not the 1,000-epoch default). Its result is a lower bound on what
nnU-Net does on this data, not its best. The smoke run's scores (3 patients, 2 epochs) are not
used.

## Round 10, written 2026-12-09 after round 9 results and before any round 10 code was run

Round 9 found that nnU-Net, a standard 3D model trained for 100 epochs, beats every 2D model, on
one run and on the main test set only. Round 10 asks four things:

1. Does nnU-Net's lead hold on scans from other hospitals and other patient groups?
2. Do attention gates help in 3D, where they were designed to work?
3. Was the three-region model's unplanned gain on fresh African scans real, and if so, is it the
   sub-region labels that cause it?
4. Does nnU-Net's lead hold over three training runs instead of one?

**Arms.**
- P, RP and the other 2D arms of rounds 4 to 9 are reused as they are.
- N: plain nnU-Net v2 3d_fullres, region-based, FLAIR, T1gd and T2w, 100 epochs, the round 9
  setup unchanged. Round 9's run (N0) plus two new runs (N1, N2). nnU-Net has no seed option, so
  the runs differ by their random initialisation and augmentation.
- NG: the same nnU-Net with an additive attention gate (Oktay et al. 2018, the 3D form of the
  round 1 gates) on each of the five skip connections. Each gate takes the decoder's coarser
  input as its gating signal, and the gated skip goes into the concatenation. Three runs (NG0
  to NG2), 100 epochs, with everything else as N.
- RW: the 2D three-region model RP with the loss on the whole-tumour output only. The tumour-core
  and enhancing outputs get no training signal. It has the same network and data as RP, so
  RP minus RW is the effect of the sub-region labels themselves. (RP's loss averages the three
  regions, but the optimiser is AdamW, which is close to scale-invariant, so no rescaling is
  needed.) VGG-16, 24,500 steps, three seeds.

**Test sets.**
- (1) MSD test, 117 patients, unchanged.
- (2) The 35 fresh BraTS-Africa gliomas of round 9.
- (3) The round 8 BraTS-SSA 60, descriptive only, because it has been looked at.
- (4) New: the BraTS 2023 pediatric training set (BraTS-PED, 99 children with gliomas, mostly
  diffuse midline gliomas), taken from Kaggle dataset pramada/2023-brats-pediatric-full. No
  model and no person on this project has looked at it. It goes through the round 8 pipeline
  unchanged, with the orientation chosen by brain-mask overlap before any model sees it.

Every set is scored for whole tumour (any label). Its sub-region labels follow other
conventions and are not used.

nnU-Net predicts each scan in 3D at 1 mm. Its prediction then goes through the same crop, area
resampling, slice selection and orientation as that set's 2D data, and is scored on the same
pixels. As a guard, the whole-tumour truth built the same way must equal the stored 2D truth
row for row.

**Statistics.** As in round 9. Per patient, metrics are averaged over the three seeds or runs.
Paired bootstrap CIs over patients use 10,000 resamples and are 95%. "Small" is the smallest
quarter of MSD test tumours (30 patients). Each test gets a bootstrap p-value: twice the
one-sided value for 95% CI conditions. The verdicts are Holm-corrected over the 13 tests below
(family-wise error 0.05). The uncorrected verdict is shown too.

H32, nnU-Net under a shift (N = mean of N0 to N2):
- H32a: on fresh BraTS-Africa, N minus P Dice has a CI above 0.
- H32b: on BraTS-PED, N minus P Dice has a CI above 0.
- H32c: N's lead grows under the shift. N minus P on fresh BraTS-Africa, minus N minus P on the
  MSD test, has a CI above 0 (independent bootstrap of the two sets).

H33, attention gates in 3D (NG minus N, MSD test unless stated):
- H33a: Dice is at least +0.005 higher, CI above 0.
- H33b: on the smallest quarter, Dice is at least +0.01 higher, CI above 0.
- H33c: distant false alarms have a CI below 0.
- H33d: enhancing-tumour Dice is at least +0.01 higher, CI above 0.
- H33e: on fresh BraTS-Africa, distant false alarms have a CI below 0 (as the 2D gates did on
  BraTS-SSA, H26a).

H34, the three-region retest:
- H34a: on BraTS-PED, RP minus P Dice has a CI above 0.
- H34b: on BraTS-PED, RP minus RW Dice has a CI above 0 (the labels, not the network).
- H34c: on fresh BraTS-Africa, RP minus RW Dice has a CI above 0.

H35, round 9's nnU-Net tests again with three runs:
- H35a: N minus P Dice on the MSD test is at least +0.01, CI above 0 (H27a).
- H35b: N minus P Dice on the smallest quarter is at least +0.02, CI above 0 (H27b).

Descriptive, no verdicts:
- HD95 everywhere.
- Every arm on all four test sets.
- N0 alone on the shifted sets.
- The run-to-run spread of N and NG.
- The finest 3D gate's mean value inside the tumour, 0 to 5 mm outside it, and beyond 15 mm, as
  in round 8.
- RW's untrained sub-region outputs are not scored.

**Compute.**
- nnU-Net training runs two at a time, one per T4, in one Kaggle session.
- Smoke run: a 2-epoch smoke run with two concurrent trainings measures the epoch time. If it is
  above 300 s, or the session would run past 11.5 hours, each training gets its own session
  instead. This changes only the scheduling, not the models.
- Session order: (NG0, N1), (NG1, N2), then (NG2, plus N0's predictions on the shifted sets).
- The 2D notebook (RW and every 2D arm on BraTS-PED) runs in its own session.
- If Kaggle's GPU quota runs out, the remaining sessions wait for the next week. Nothing is
  scored until every session has finished.

My expectation, written down so it can be wrong:
- H32a holds and H32b holds: 3D context should help most on unfamiliar scans. H32c fails: the
  difference of two noisy differences needs a big effect.
- H33a to H33e all fail. Nine rounds of 2D nulls make me think the gates add nothing in 3D
  either, though H33c and H33e are the ones I am least sure of.
- H34a is a coin flip. H34b and H34c fail: I think round 9's Africa gain was seed luck.
- H35a and H35b hold.
- After Holm, I expect H32a, H32b, H35a and H35b to survive.

### Round 10 addendum, 2026-12-15, before the full round 10 runs

Smoke runs: 2 epochs on 30 training cases and 3 patients per test set; no test-set score from them
is used.
- **The first nnU-Net smoke run failed.** The gated trainer crashed at start: nnunetv2 2.8.1 picks
  the builder's argument list by looking for a parameter named `plans_manager`, and the gated
  builder took `*args`. The builder now names its parameters. The network and gates are unchanged.
- **The second smoke run passed.**
  - Both trainings ran at once, one per T4, at 259 to 280 s per epoch (gated 265 s, plain 271 s on
    average). Alone, one training ran at about 230 s.
  - Estimated session time: 100 epochs at about 270 s is 7.5 h. Preprocessing adds 0.25 h and
    scoring the four test sets about 1.4 h, so about 9.2 h. Both checks pass (under 300 s per epoch,
    under 11.5 h per session), so the paired schedule stands: (NG0, N1), (NG1, N2), (NG2, N0 shift
    predictions).
  - Gated training, prediction, and the finest-gate probe all ran. The shift-set truth matched the
    2D data on all three sets (orientation 0 for Africa and SSA, 4 for BraTS-PED).
- **The 2D smoke run passed.** RW trained with loss on whole tumour only, and every 2D arm was
  scored on BraTS-PED, with no errors.
- **Order:** the 2D notebook and nnU-Net session 1 start together, using both of Kaggle's GPU
  session slots, then sessions 2 and 3 follow. Session 3 will probably wait for the next weekly
  quota.

## Note added after an audit (2026-12-23): duplicate scans

The split in `scripts/prepare_data.py` hashes the MSD case ID. MSD Task01 holds 116 scans under two
IDs each, which was not known when any round was registered. 41 of the 117 test cases have a copy in
training, 3 share a scan with validation, and 8 pairs sit inside the test set. That leaves 65 clean,
distinct test scans (`results/duplicates.csv`, `results/clean_test_ids.txt`).

The registered verdicts are kept as they were scored on all 117. `scripts/clean_split.py` rescores
saved predictions on the 65 clean scans. This is a post hoc check, with no retraining and no new
correction for multiple tests. On those scans H20a would fail (83.1% coverage against 85%), H7b would
miss its fixed 0.877 mark, H5a and H22c would pass, and H29a would pass only before the Holm
correction. nnU-Net's lead over the 2D model and the null results for the attention gates stand. Any
future round should build its data with `prepare_data.py --group-duplicates`.
