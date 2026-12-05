# 2nd Run

- What changed: Added augmentation/transformation seperately in training set and eval set
- Why changed: To check whether different augmentation/transformation on both increases accuracy
- What happened: The accuracy increased, but precision, recall, and f1-score decreased

```
On my CustomCNN
Accuracy:  0.2834
Precision: 0.1249
Recall:    0.1185
F1-Score:  0.1084
```

Training History
![2nd Run Training History](../figures/2nd-run/history.png)

Confusion Matrix
![2nd Run Confusion Matrix](../figures/2nd-run/confusion_matrix.png)
