# Is a pretrained model worth it here?

## Recommendation

**Yes, use pretrained model `resnet-cnn-ft` (pretrained ResNet, fine-tuned).** On the held-out test set it reaches
 **macro-F1 = 0.945 ± 0.015** (accuracy 0.957 ± 0.008), mean ± std over 3 seeds.

| Model | Macro-F1 | Accuracy | Training cost |
|:------|--------------------:|---------:|:--------------|
| trivial | 0.001 | 0.0922 | None |
| custom-cnn (from scratch) | 0.476 ± 0.027 | 0.614 ± 0.029 | `~210s/epoch` |
| resnet-cnn-fe (frozen) | 0.937 ± 0.012 | 0.948 ± 0.010 | `220-250s/epoch` |
| **resnet-cnn-ft (fine-tuned)** | **0.945 ± 0.015** | **0.957 ± 0.008** | `240-280s/epoch` |


**Why this model:**
1. **Pretraining is the big win.** Both ResNet models beat the custom CNN by about 47 macro-F1 points. The pretrained features
carry most of the result.
2. **Fine-tuning beats frozen weights in every seed**, on both accuracy and macro-F1, but only by about 1 point. That gap is 
similar in size to the seed-to-seed std, so the evidence is modest.
3. **Cost trade-off:** fine-tuning costs `~1.1x` more training time than `resnet-cnn-fe`. If compute matters more than that last 
point, `resnet-cnn-fe` is a reasonable cheaper choice.
4. **The pretrained contract was kept:** inputs are resized to `224` and normalised with ImageNet 
mean/std (`0.485, 0.456, 0.406`, `0.229, 0.224, 0.225`).

## Table of Contents

- [Problem](#problem)
- [Dataset](#dataset)
  - [Class distribution](#class-distribution)
- [Reproducibility](#reproducibility)
  - [Quick Setup](#quick-setup)
  - [Re-running](#re-running)
- [Data after training across three seeds (1, 2, 3)](#data-after-training-across-three-seeds-1-2-3)
  - [MyCNN (CNN from scratch)](#mycnn-cnn-from-scratch)
  - [ResNetCustomCNNFE (Frozen weights, trained on a new head)](#resnetcustomcnnfe-frozen-weights-trained-on-a-new-head)
  - [ResNetCustomCNNFT (Frozen weights, except the last layer)](#resnetcustomcnnft-frozen-weights-except-the-last-layer)
  - [Summary](#summary)
  - [Confusion Matrix](#confusion-matrix)
- [Model Cost](#model-cost)
- [Error Analysis](#error-analysis)
- [Diagnosis](#diagnosis)
  - [1. First run takes too long to finish (Epoch 30)](#1-first-run-takes-too-long-to-finish-epoch-30)
  - [2. My Custom CNN is tiny](#2-my-custom-cnn-is-tiny)
  - [3. Adding more convulutional layer performs worse than single layer](#3-adding-more-convulutional-layer-performs-worse-than-single-layer)
- [Limitations](#limitations)
  - [1. Training Time](#1-training-time)
- [AI Usage](#ai-usage)

## Problem
A team has a pile of images to sort into categories. Doing it by hand is slow, and someone has said "just use a pretrained model". The team wants to know three things before they commit to that: does it actually beat something simple, which way of using it is worth the compute, and which images will it get wrong.

You are to answer them. Build a small convolutional network of your own and train it from scratch, then take a network someone else trained on millions of images and adapt it to your data in two ways: with its weights frozen and only a new head trained, and fine-tuned. Compare all three on the same split, with what each one costs, and recommend one.

Using someone else's model correctly is most of this week. A pretrained network comes with a contract: the size, scaling and normalisation of the images it was trained on. Break that contract and it still runs, still trains and still gives you a number. The number is just worse, and nothing tells you why. So your answer has to show that you kept the contract, not just that you got a score.

## Dataset

The **Caltech-101** dataset from the CaltechDATA repository, loaded using `torchvision.datasets.Caltech101`. The torchvision implementation excludes the `BACKGROUND_Google` category, leaving 101 object categories. Images are downloaded automatically through torchvision.

[Caltech-101 — CaltechDATA](https://data.caltech.edu/records/mzrjq-6wc02)

| Property | Description |
|---|---|
| Images | Approximately 8,677 (excluding the background category) |
| Classes | 101 object categories |
| Image type | RGB photographs |
| Image resolution | Variable, roughly 300 × 200 pixels |
| Images per class | Approximately 40–800 |
| Labels | One object category per image |
| Missing values | Not applicable to image data |
| Dataset loader | `torchvision.datasets.Caltech101` |

### Class distribution

Caltech-101 has an imbalanced class distribution, with some categories containing considerably more images than others.

| Property | Description |
|---|---|
| Number of classes | 101 |
| Minimum images per class | ~40 |
| Maximum images per class | ~800 |
| Official train/validation/test split | None |

The project creates its own stratified 70% training, 15% validation, and 15% test split using a fixed random seed.

## Reproducibility

### Quick Setup
Needs Python 3.12. Everything runs on CPU, no GPU needed.

```
git clone https://github.com/brown-cookies/qin-pytorch-week-03.git
cd qin-pytorch-week-03
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
```

### Re-running
1. Split. Stratified by class label, so each class keeps the same proportion in train, val, and test. The split uses `seed` (in `src/config.py`) and the ratios `val_size_split` and `test_size_split`, so two runs give the same indices. It saves the train/val/test indices to a JSON file.

```
python -m src.main split --out runs/split.json
```

2. Smoke training run. 2 epochs, batch size 46. It only checks that the training code runs, about `3` minutes on CPU.

```
python -m src.main train --smoke --out runs/smoke
```

3. Full training. Writes `runs/custom-cnn/best_run.pt` (best validation loss) and `last_run.pt`.

```
python -m src.main train --out runs/train
```

4. Evaluate on the test set. Loads the checkpoint only.

```
python -m src.main evaluate --checkpoint runs/custom-cnn/best_run.pt --metrics-out runs/metrics.json
```

5. Full training on specific model, use `--custom` for MyCNN, `--feature` for ResNetCustomCNNFE, and `--fine-tune` 
for ResNetCustomCNNFE. To run in multiple seed, use `--seed N`.

```
python -m src.main run --custom --feature --fine-tune --seed 3
```

## Data after training across three seeds (1, 2, 3)
This scores are computed on the held-out test set.


### MyCNN (CNN from scratch)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.6390 | 0.5706 | 0.4992 | 0.4919 |
| 2 | 0.6206 | 0.5741 | 0.4903 | 0.4917 |
| 3 | 0.5829 | 0.5569 | 0.4350 | 0.4447 |

### ResNetCustomCNNFE (Frozen weights, trained on a new head)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.9524 | 0.9509 | 0.9359 | 0.9358 |
| 2 | 0.9555 | 0.9577 | 0.9472 | 0.9488 |
| 3 | 0.9370 | 0.9485 | 0.9223 | 0.9258 |

### ResNetCustomCNNFT (Frozen weights, except the last layer)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.9639 | 0.9612 | 0.9525 | 0.9537 |
| 2 | 0.9593 | 0.9607 | 0.9537 | 0.9544 |
| 3 | 0.9485 | 0.9423 | 0.9278 | 0.9277 |

### Summary

| Model | Accuracy | Precision | Recall | F1-Score |
|:------|---------:|----------:|-------:|---------:|
| custom-cnn | 0.6142 ± 0.0286 | 0.5672 ± 0.0091 | 0.4748 ± 0.0348 | 0.4761 ± 0.0272 |
| resnet-cnn-fe | 0.9483 ± 0.0099 | 0.9524 ± 0.0048 | 0.9351 ± 0.0125 | 0.9368 ± 0.0115 |
| resnet-cnn-ft | 0.9572 ± 0.0079 | 0.9547 ± 0.0108 | 0.9447 ± 0.0146 | 0.9453 ± 0.0152 |

### Confusion Matrix

1. MyCNN
    ![MyCNN confusion matrix](./figures/confusion/confusion_custom-cnn.png)
2. ResNetCustomCNNFE
    ![ResNetCustomCNNFE confusion matrix](./figures/confusion/confusion_resnet-cnn-fe.png)
3. ResNetCustomCNNFT
    ![ResNetCustomCNNFE confusion matrix](./figures/confusion/confusion_resnet-cnn-ft.png)


All three models have diagonals on it, the plot shows it. Both ResNets are almost diagonal. MyCNN has a weaker 
diagonal, with errors spread across the matrix.

## Model Cost

Hardware: Ryzen 7 5700X, CPU only

| Model | Trainable params | Total params | Training time / epoch | Checkpoint size | CPU time / image (100 runs) |
|:------|-----------------:|-------------:|----------------------:|----------------:|-----------------:|
| custom-cnn | `415,333` | `415,333` | `~210s` | `~5mb` | `1.17 ± 0.07 ms/image` |
| resnet-cnn-fe | `206,949` | `23,714,981` | `220-250s` | `~96.8mb` | `18.70 ± 0.39 ms/image` |
| resnet-cnn-ft | `15,171,685` | `23,714,981` | `240-280s` | `~216.6mb` | `18.71 ± 0.34 ms/image` |

## Error Analysis

## Diagnosis

### 1. First run takes too long to finish (Epoch 30)

**Main finding:** The training so slow approx ~90s per epoch

**Setup:** Ryzen 7 5700x RX6600 

**Observed training log:**

```
Training at epoch: 0
  [   0/48]    4.7s   0.21 it/s  loss=4.6541
  [  16/48]   35.1s   0.48 it/s  loss=4.2721
  [  32/48]   65.6s   0.50 it/s  loss=4.3437
  epoch done in 92.7s (48 batches, 0.52 it/s) — train_loss=4.2619
```

**What I discovered:**
    1. My setup is a RX6600, so cuda is not available, every compute happens on the CPU
    2. In my data loader, I used the default `num_workers=0` and it was bottlenecked
    3. Image size, I used the default `224x224`, meaning higher resolution adds more compute
    4. Stride step, I used the default `stride=1`, adding more compute

**What I did:**
    1. Add `num_workers=4` since my CPU has 8 cores
    2. I reduce the resolution to `112x112`
    3. I set `stride=2`

**Result:**
```
Training at epoch: 0
  [   0/48]    3.0s   0.34 it/s  loss=4.5943
  [  16/48]    5.0s   3.41 it/s  loss=4.2512
  [  32/48]    7.0s   4.71 it/s  loss=4.3763
  epoch done in 8.8s (48 batches, 5.47 it/s) — train_loss=4.2317
```

**Conclusion:** The training time is reduce by approx ~10x, but I still don't know how will it affect
the accuracy, so I'm planning to set it resolution to `224x224` and `stride=1` one at the time 
after to check whether the trade-off is good.


### 2. My Custom CNN is tiny 

**Main finding:** My Custom CNN is a single convolution layer and my dataset have 101 categories and forces to collapse
into a 64 numbers. An information bottlenecked.

**Setup:** Ryzen 7 5700x RX6600 

**Observed Validation Metrics on single layer at 64 _in_features_:**
```
Accuracy:  0.2834
Precision: 0.1249
Recall:    0.1185
F1-Score:  0.1084
```

**What I did:**
    1. Add more convulutional layer that exceeds 101
**Result:**
```
Accuracy:  0.0922
Precision: 0.0009
Recall:    0.0099
F1-Score:  0.0017
```

**Note:** You notice that the model performs worse, this is part of another diagnosis, See Diagnosis 3 for more.

### 3. Adding more convulutional layer performs worse than single layer

**Main finding:** The custom CNN performs far more worse when having multiple layers, compare to single convolutional
layers

**Setup:** Ryzen 7 5700x RX6600 

**Observed Validation Metrics:**
```
Accuracy:  0.0922
Precision: 0.0009
Recall:    0.0099
F1-Score:  0.0017
```

**What I discovered:**
    1. Every convolutional have `stride=2`, reducing the feature map per layer twice

**What I did:**
    1. Remove `stride` after the first layer to preserve features maps

**Result:**
```
Accuracy:  0.3095
Precision: 0.1198
Recall:    0.1209
F1-Score:  0.1056
```

**Conclusion:** The results improved, the accuracy is far more better than the previous runs.


## Limitations

### 1. Training Time

Training time was one of the main limitations of this run. All three models were trained using an AMD Ryzen 7 5700X CPU without GPU acceleration.

The custom CNN required ~210 seconds per epoch, while ResNet feature extraction required around 220–250 seconds per epoch. Fine-tuning took approximately 240–280 seconds per epoch.

Despite having fewer trainable parameters, feature extraction was not significantly faster than training the custom CNN. This is because the frozen ResNet backbone still performs forward computations for every training image, even though its weights are not updated.

Fine-tuning required more training time because a larger portion of the pretrained network was trainable.

Running three model approaches across three seeds also increased the total computational time required for the run.

These results are hardware-dependent. Training on a GPU could reduce the execution time, so the measured durations should not be treated as fixed performance ~of the architectures.

## AI Usage
| File/Function | How it was used |
|---|---|
| `src/dataset` | Asked AI for guidance on how to load the `Caltech-101` Datasets |
| `src/train` | Asked AI for refactor the training per epoch for readability |
| `src/model` | Asked AI for help, on how do I build basic CNN, build a visualizer on how kernel, stride, padding works when scanning the matrix |
| `src/model`, `MyCNN` | Asked AI for help to optimize the training, the first run (didn't finish) almost took 30mins to finish |
| `src/helper`, `plot_history` | Asked AI to create me a plotting of train_loss, val_loss, and val_acc |
| `src/helper`, `plot_confusion` | Asked AI to create me a plotting of the confusion matrix for me to check |
| `src/helper`, `print_numbers` | Asked AI to create me a clean print of metrics number for easy readability |
| `src/baseline` | Asked AI to help me create a basic trivial baseline |
| `src/cli` | Asked AI to create me a setup for accepting what model it will train on and the count of seed/s |