# Is a pretrained model worth it here?

## Recommendation

**Yes. Use the pretrained ResNet50 with a frozen backbone and a new head (`resnet-cnn-fe`).**

Model family and seed were chosen on the **validation** set only. The test set was used once, on the selected checkpoint, to produce the final test result. All comparisons between models and seeds in this README use validation results and are labelled accordingly.

Training was performed using an RX 6600 GPU with ROCm.

| Model (validation, mean ± std over 3 seeds) | Macro-F1 | Accuracy | Training cost |
|:------|--------------------:|---------:|:--------------|
| trivial (most frequent class) | 0.001 | 0.0922 | None |
| custom-cnn (from scratch) | 0.430 ± 0.014 | 0.586 ± 0.011 | `~13s/epoch` |
| **resnet-cnn-fe (frozen backbone)** | **0.891 ± 0.009** | 0.913 ± 0.007 | `~17s/epoch` |
| resnet-cnn-ft (fine-tuned `layer4`) | 0.890 ± 0.011 | **0.925 ± 0.006** | `~25s/epoch` |

### Final Test Result — Released Checkpoint

After comparing the three architectures across three random seeds using validation macro-F1, ResNet50 Feature Extraction achieved the highest mean validation macro-F1 of **0.8910 ± 0.0091**.

Seed 2 was selected as the released checkpoint because it achieved the highest validation macro-F1 among the three feature-extraction runs (**0.8973**).

The selected checkpoint was evaluated once on the held-out test set.

| Metric | Test Score |
|:------|--------:|
| **Macro-F1** | **0.8635** |
| Accuracy | 0.8986 |
| Precision | 0.8924 |
| Recall | 0.8618 |

**Final Test Macro-F1: 0.8635**

![resnet-cnn-fe confusion matrix on the test set](./figures/confusion/confusion_resnet-cnn-fe.png)

**Why this model:**

1. **Pretraining is the big win.** Both ResNet models outperform the custom CNN by approximately 46 Macro-F1 percentage points on validation, a substantial improvement across all three seeds.

2. **Fine-tuning does not meaningfully improve macro-F1.** The mean scores differ by only 0.0014, which is small relative to the observed variation across seeds. The difference also changes direction between seeds (FT minus FE: +0.004, -0.006, -0.003). Fine-tuning improves mean accuracy by approximately 1.2 percentage points, but accuracy gives more influence to classes with more samples and was not the primary selection metric.

3. **Cost trade-off.** The two pretrained approaches achieve nearly identical mean validation macro-F1. Feature extraction requires approximately 32% less training time per epoch (17 seconds versus 25 seconds) and produces a smaller checkpoint (about 97 MB instead of 217 MB). Since fine-tuning provides almost no macro-F1 improvement, the less expensive feature-extraction approach is the more practical choice.

4. **The pretrained preprocessing contract was preserved.** Images are resized to `232`, center-cropped to `224`, and normalized using ImageNet mean and standard deviation (`0.485, 0.456, 0.406`, `0.229, 0.224, 0.225`). A test compares the evaluation pipeline against `ResNet50_Weights.IMAGENET1K_V2.transforms()` to verify that the preprocessing matches the published weights.

## Table of Contents

- [Problem](#problem)
- [Dataset](#dataset)
  - [Class distribution](#class-distribution)
- [Reproducibility](#reproducibility)
  - [Quick Setup](#quick-setup)
  - [Re-running](#re-running)
- [Validation results across three seeds (1, 2, 3)](#validation-results-across-three-seeds-1-2-3)
- [Released checkpoint: test result](#released-checkpoint-test-result)
- [Model Cost](#model-cost)
- [Error Analysis](#error-analysis)
- [Diagnosis](#diagnosis)
- [Limitations](#limitations)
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

## Custom CNN Shape, layer-by-layer

Input size: `(B, 3, 224, 224)`, where `B` is the batch size.

| Layer | Output shape | Formula | Params |
|---|---|---|---:|
| Input | `(B, 3, 224, 224)` | n/a | 0 |
| `Conv2d(3, 32, k=3, s=2, p=1)` | `(B, 32, 112, 112)` | (3×3×3)×32 + 32 | 896 |
| `BatchNorm2d(32)` | `(B, 32, 112, 112)` | 2×32 | 64 |
| `ReLU()` | `(B, 32, 112, 112)` | n/a | 0 |
| `MaxPool2d(k=2)` | `(B, 32, 56, 56)` | n/a | 0 |
| `Conv2d(32, 64, k=3)` | `(B, 64, 54, 54)` | (3×3×32)×64 + 64 | 18,496 |
| `BatchNorm2d(64)` | `(B, 64, 54, 54)` | 2×64 | 128 |
| `ReLU()` | `(B, 64, 54, 54)` | n/a | 0 |
| `MaxPool2d(k=2)` | `(B, 64, 27, 27)` | n/a | 0 |
| `Conv2d(64, 128, k=3)` | `(B, 128, 25, 25)` | (3×3×64)×128 + 128 | 73,856 |
| `BatchNorm2d(128)` | `(B, 128, 25, 25)` | 2×128 | 256 |
| `ReLU()` | `(B, 128, 25, 25)` | n/a | 0 |
| `MaxPool2d(k=2)` | `(B, 128, 12, 12)` | n/a | 0 |
| `Conv2d(128, 256, k=3)` | `(B, 256, 10, 10)` | (3×3×128)×256 + 256 | 295,168 |
| `BatchNorm2d(256)` | `(B, 256, 10, 10)` | 2×256 | 512 |
| `ReLU()` | `(B, 256, 10, 10)` | n/a | 0 |
| `AdaptiveAvgPool2d((1,1))` | `(B, 256, 1, 1)` | n/a | 0 |
| `Flatten()` | `(B, 256)` | 256×1×1 | 0 |
| `Linear(256, 101)` | `(B, 101)` | 256×101 + 101 | 25,957 |

## Why ResNet50

ResNet-50 is widely regarded as the industry-standard default backbone in computer vision. Its
2048-dimensional feature embeddings and bottleneck blocks (introduced by
[He et al., 2016](https://doi.org/10.1109/CVPR.2016.90)) give it a reputation as a sweet spot
between accuracy and compute. In the ML community, ResNet-50 is known as the reliable production
workhorse, while ResNet-18 is known as the fast prototyping and edge-deployment model.

That is the model's reputation, not something this project tested. I did not train ResNet-18 or
any other backbone, so I cannot say it is the best trade-off here. What my own runs show:

- **The embedding is what the head reads.** `Linear(2048, 101)` has 206,949 trainable parameters,
  which is everything `resnet-cnn-fe` trains.
- **The compute cost was high on my CPU.** Inference takes about 18.7 ms per image, roughly 16x the
  custom CNN (1.17 ms), and training took 220-280 s per epoch on a Ryzen 7 5700X.
- **The pretrained contract is documented**, so I could test it against the library instead of
  trusting my memory (see the pre-processing audit below).

| | `resnet-cnn-fe` | `resnet-cnn-ft` |
|:--|--:|--:|
| What is trained | New `fc` head only | `layer4` + new `fc` head |
| Trainable params | 206,949 (2048×101 + 101) | 15,171,685 |
| Total params | 23,714,981 | 23,714,981 |
| Checkpoint size | ~96.8 MB | ~216.6 MB |

## Preprocessing and pretraining

ResNet50 comes with a contract for its inputs. If it is broken the model still runs, just worse.
The values below come from the torchvision docs for
[`ResNet50_Weights.IMAGENET1K_V2`](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html). I pin `IMAGENET1K_V2` explicitly instead of `DEFAULT`, which is
currently an alias for it.

| Contract item | Value | In the code |
|:--|:--|:--|
| Resize | 232, bilinear | `Resize(232, antialias=True)` in `eval_tf` |
| Crop | Center crop, 224 | `CenterCrop(224)` |
| Value range | float in [0, 1] | `ToDtype(torch.float32, scale=True)` |
| Normalisation | mean `0.485, 0.456, 0.406`, std `0.229, 0.224, 0.225` | `IMAGENET_MEAN`, `IMAGENET_STD` |
| Channels | 3-channel RGB | `_to_rgb` converts grayscale images |

`test_eval_transform_should_match_published_resnet50_weights` runs one image through my
pipeline and through `ResNet50_Weights.IMAGENET1K_V2.transforms()` and requires the outputs to
match within `1e-5`. Validation, test and the released checkpoint all use this pipeline, and
the checkpoint stores the image size, mean and std so `evaluate` preprocesses the same way.

The tolerance is `atol=1e-5` with `rtol=0`. On the test image, the largest difference between my
pipeline and the torchvision preset is `7.2e-7` (mean `8.5e-8`). That is a few float32 rounding
steps (float32 spacing is about 1.2e-7 near 1.0 and 2.4e-7 near 2 to 4), so the two pipelines
agree up to rounding. `1e-5` is about 14x above the measured maximum, which leaves room for
small differences across platforms.


## Reproducibility

### Quick Setup
Needs Python 3.12. Everything runs on CPU (training time is costly).

```
git clone https://github.com/brown-cookies/qin-pytorch-week-03.git
```

**Windows (PowerShell or Command Prompt)**

```bash
py -3.12 -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

**Installing dependencies**

```
pip install -r requirements.txt
```

The tests download Caltech-101 and the ResNet50 weights on first run.

### Re-running
1. Split. Stratified by class label, so each class keeps the same proportion in train, val, and test. The split
uses `split_seed` (in `src/config.py`) and the ratios `val_size_split` and `test_size_split`, so two runs give
the same indices. It writes the train/val/test indices to `split.json`, which every other command reads.

```
python -m src.main split --out split.json
```

2. Smoke training run. 1 epoch, batch size 46. It only checks that the training code runs, a few minutes on CPU.

```
python -m src.main train --smoke --out runs/smoke
```

3. Full training and validation scores. Use `--custom` for MyCNN, `--feature` for ResNetCustomCNNFE (frozen
backbone), and `--fine-tune` for ResNetCustomCNNFT (`layer4` unfrozen). `--seed N` runs seeds 1 through N. Each
run writes `runs/<model>/seed-<seed>/best_run.pt` (best validation loss) and `last_run.pt`, and prints
validation metrics.

```
python -m src.main run --custom --feature --fine-tune --seed 3
```

4. Evaluate a checkpoint. The path must keep the `runs/<model>/seed-<seed>/` layout, because the model name is 
read from the folder.

```
python -m src.main evaluate --checkpoint runs/resnet-cnn-fe/seed-2/best_run.pt --metrics-out metrics.json
```

## Validation results across three seeds (1, 2, 3)

All scores in this section are computed on the **validation** set (1,302 images). Precision, recall and F1 are
macro-averaged over the 101 classes.

### MyCNN (CNN from scratch)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.5952 | 0.5154 | 0.4444 | 0.4435 |
| 2 | 0.5737 | 0.4949 | 0.4239 | 0.4160 |
| 3 | 0.5899 | 0.5187 | 0.4348 | 0.4313 |

### ResNetCustomCNNFE (frozen backbone, new head)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.9140 | 0.9141 | 0.8928 | 0.8952 |
| 2 | 0.9194 | 0.9151 | 0.8982 | 0.8973 |
| 3 | 0.9063 | 0.9015 | 0.8809 | 0.8806 |

### ResNetCustomCNNFT (frozen backbone except `layer4`, new head)

| Seed | Accuracy | Precision | Recall | F1-Score |
|-----:|---------:|----------:|-------:|---------:|
| 1 | 0.9324 | 0.9203 | 0.8978 | 0.8993 |
| 2 | 0.9232 | 0.9127 | 0.8907 | 0.8915 |
| 3 | 0.9201 | 0.9048 | 0.8763 | 0.8781 |

### Summary (mean ± sample std over 3 seeds)

| Model | Accuracy | Precision | Recall | F1-Score |
|:------|---------:|----------:|-------:|---------:|
| custom-cnn | 0.5863 ± 0.0112 | 0.5097 ± 0.0129 | 0.4344 ± 0.0103 | 0.4303 ± 0.0138 |
| resnet-cnn-fe | 0.9132 ± 0.0066 | 0.9102 ± 0.0076 | 0.8906 ± 0.0089 | 0.8910 ± 0.0091 |
| resnet-cnn-ft | 0.9252 ± 0.0064 | 0.9126 ± 0.0078 | 0.8883 ± 0.0110 | 0.8896 ± 0.0107 |

The three seeds share one train/val/test split, so the standard deviation reflects initialisation and data
order, not split variance.

## Released checkpoint: test result

Evaluated once on the test set (1,302 images), after the model and seed were chosen on validation.

| Checkpoint | Accuracy | Precision | Recall | Macro-F1 |
|:-----------|---------:|----------:|-------:|---------:|
| `resnet-cnn-fe`, seed 2 | 0.8986 | 0.8924 | 0.8618 | **0.8635** |

The test macro-F1 is lower than the validation macro-F1 of the same checkpoint (0.8973). Some drop is expected:
the seed was picked for its validation score, and per-class F1 is noisy because the smallest classes have only a
handful of images in each split. The test number is the one to rely on, since nothing was tuned on it.

## Model Cost

Hardware: Ryzen 7 5700X, CPU only

| Model | Trainable params | Total params | Train s/epoch, CPU (Ryzen 7 5700X) | Train s/epoch, GPU (RX 6600, ROCm) | Checkpoint size | CPU inference / image |
|:--|--:|--:|--:|--:|--:|--:|
| custom-cnn | 415,333 | 415,333 | ~210 | ~13 | ~5 MB | 1.17 ± 0.07 ms |
| resnet-cnn-fe | 206,949 | 23,714,981 | 220-250 | ~17 | ~96.8 MB | 18.70 ± 0.39 ms |
| resnet-cnn-ft | 15,171,685 | 23,714,981 | 240-280 | ~25 | ~216.6 MB | 18.71 ± 0.34 ms |

## Error Analysis

The error analysis was performed on the held-out test predictions of the released `resnet-cnn-fe` checkpoint (Seed 2).

### Worst-Performing Classes

| Class | Test Support | Recall | Precision | F1 |
|:--|--:|--:|--:|--:|
| brontosaurus | 6 | 0.17 | 1.00 | 0.29 |
| crocodile | 7 | 0.43 | 0.50 | 0.46 |
| lobster | 6 | 0.50 | 0.50 | 0.50 |
| scissors | 6 | 0.33 | 1.00 | 0.50 |
| stegosaurus | 9 | 1.00 | 0.33 | 0.50 |

### Key Findings

**1. Stegosaurus prediction bias**

Stegosaurus achieved 1.00 recall but only 0.33 precision. The model correctly identified all nine actual stegosaurus images but incorrectly classified 18 images from other classes as stegosaurus, including elephants, butterflies, octopuses, and flowers.

**2. Confusion between similar categories**

The model also struggled with visually related classes, particularly crocodile and crocodile_head, lobster and crayfish, and brontosaurus and stegosaurus. Brontosaurus had the lowest recall, with four of its five missed images classified as stegosaurus.

### Failure Gallery

The following examples show incorrect predictions from the released checkpoint.

![Images from unrelated classes incorrectly predicted as stegosaurus](./figures/error-analysis/failures_sink_class.png)

![Other examples of misclassified images](./figures/error-analysis/failures_worst_classes.png)

These results suggest that the model struggles with certain visually similar categories and exhibits a strong prediction bias toward stegosaurus. However, the small number of test images per class should be considered when interpreting these results.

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