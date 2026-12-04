#

## Table of Contents

## Problem

## Datasets

## Reproducibility

### Quick Setup

### Re-running

## Data after training across three seeds

## Error Analysis

## Diagnosis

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