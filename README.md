#

## Table of Contents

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
| Minimum images per class | Approximately 40 |
| Maximum images per class | Approximately 800 |
| Official train/validation/test split | None |

The project creates its own stratified 70% training, 15% validation, and 15% test split using a fixed random seed.

## Reproducibility

### Quick Setup

### Re-running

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


## 2. My Custom CNN is tiny 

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

## 3. Adding more convulutional layer performs worse than single layer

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


## Leakage Audit

## Limit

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