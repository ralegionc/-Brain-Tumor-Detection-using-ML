# Teaching a computer to outline brain tumours

Before surgery or radiotherapy, a doctor goes through a patient's MRI scan slice by slice and draws around the tumour. It's slow work, and two doctors rarely draw exactly the same line.

This project trains a model to do the drawing. Then it asks a second question. Lots of papers say that certain add-ons make these models better. Do they really?

**[Try the demo](https://ralegionc.github.io/-Brain-Tumor-Detection-using-ML/)**: pick a patient, scroll through the scan, and compare the model's outline with the doctor's.

This is a research project. It must not be used to diagnose anyone.

## What the model sees

An MRI scan is a stack of pictures, each one a thin slice through the head. The same slice can be taken with different settings, and each setting makes different tissue light up. I use three of them, in the place where a normal photo would have red, green and blue.

The model's job is to look at each pixel and answer one question: tumour or not? This is called **segmentation**.

The data is a public set of 484 scans in which experts have already marked the tumours.

## How the model works

It's a **U-Net**, a popular design for medical images. The name comes from its shape:

- **Going down,** it shrinks the picture step by step. It loses detail but starts to see the bigger picture, such as "there's something odd in this area".
- **Going up,** it enlarges the picture again to draw the outline.
- **Bridges across** carry the fine detail from the way down straight to the way up, so the edges come out sharp.

I didn't start the first half from zero. I took a network that had already learned from millions of everyday photos (VGG-16). It already knows about edges and textures, so it needs far less training. This is called **transfer learning**.

**Training** means showing it a slice, comparing its outline with the expert's, and nudging its settings to make the error smaller, thousands of times.

## How I score it

I use the **Dice score**, which measures how much two outlines overlap:

```
Dice = 2 x (area both marked) / (area the model marked + area the expert marked)
```

0% means they don't touch and 100% means they're identical. I use it because simply counting correct pixels is misleading. A tumour is a small part of the brain, so a model that always says "no tumour" would get most pixels right.

I also do the scoring per patient instead of per slice. And I wrote down what I expected before each round of tests, so I couldn't change my mind about what counts as success.

## A mistake I found in the data

After all the experiments were done, I found that **116 scans appear twice in this public dataset**, under different patient numbers. That meant 41 of my 117 test patients also had their scan in the training set. It's like putting a question from the homework on the exam.

So I scored everything again on the 65 test scans that have no copy anywhere else:

| Model | All 117 test scans | 65 clean scans |
|---|---|---|
| My U-Net | 90.4% | **88.7%** |
| nnU-Net, a standard 3D model | 91.6% | **90.1%** |

The clean column is the one to trust. My main conclusions survived, a few smaller ones changed, and the write-up lists which. I haven't retrained the models yet.

## Do the popular add-ons help?

**Attention gates: no.** These are small extra parts on the bridges that learn to say "look here, ignore that". They're supposed to help the model focus on the tumour. I looked inside, and they do act like a spotlight on the tumour area. But the Dice score didn't improve, with little training or a lot, in 2D or in 3D.

**Special training rules: no.** Some rules punish the model more for missing tumour than for marking too much. They do find more of the tumour, but they also mark more healthy tissue. You can get the same trade by simply lowering the bar for saying "tumour", which costs nothing.

**More training: yes.** It mattered more than any add-on.

**Seeing in 3D: yes.** My model looks at one slice at a time. The standard 3D model sees the slices above and below too, and it wins, mostly on small tumours.

![Attention gates made no real difference to either model](figures/addons_simple.png)

## Where it goes wrong

**Small tumours.** I cut out real tumours, shrank them and placed them into other patients' scans. The score fell from 88% for a tumour the size of two golf balls to 47% for one the size of a teaspoon.

Then I had what I thought was a good idea: train the model on those planted small tumours. It became very good at planted tumours and no better at real ones. It had learned to spot my *pasting*, not the tumour.

**New hospitals.** On scans from African hospitals and on children's tumours, the scores drop. The 3D model holds up better there.

**One useful trick:** I trained the same model three times from different random starts. Where the three disagree, they're often wrong. Checking just the 10% of patients they disagree on most catches more than half of the worst results. A doctor could look at those first.

## Try it yourself

The easiest way is [the demo](https://ralegionc.github.io/-Brain-Tumor-Detection-using-ML/), with nothing to install.

To train a model yourself:

```bash
git clone https://github.com/ralegionc/-Brain-Tumor-Detection-using-ML.git brain-tumour
cd brain-tumour
pip install -r requirements.txt
```

Next, download `Task01_BrainTumour.tar` (7.6 GB) from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/) and put it in `data/raw/`. Then run:

```bash
python scripts/prepare_data.py --group-duplicates
python scripts/run_grid.py
```

The `--group-duplicates` option keeps copies of a scan together, so you don't repeat my mistake. `run_grid.py` trains all 15 models of the first round, so expect it to run for many hours on a normal computer. My longer training runs used free graphics cards on Kaggle.

## What it can't do

- **It's not a medical tool.** No doctor checked its outlines.
- **I used one way of splitting the patients** into training and test. Trying several would give more certainty.
- **It works at a lower resolution than the original scans.** My U-Net sees each slice at 128 x 128 pixels.
- **The planted tumours are not real ones.** They helped me ask a question about size, but a shrunken tumour isn't the same as one that grew that way.

## Finding your way around the code

| File | What it does |
|---|---|
| `seg/models.py` | The U-Net and the attention gates |
| `seg/losses.py` | The training rules I compared |
| `seg/metrics.py` | The Dice score and the other measures |
| `seg/train.py` | The training loop |
| `scripts/prepare_data.py` | Turns scans into slices |
| `scripts/clean_split.py` | Finds the duplicate scans and scores again |
| `scripts/plant.py` | Plants tumours into other scans |
| `2023-classification/` | An older version of this project, kept as it was |

Start with `seg/models.py`, and look for the way down, the way up and the bridges.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) covers all ten rounds of experiments, with every table, test and correction.
