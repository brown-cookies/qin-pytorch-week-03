# 4th Run

- What changed: Remove the stride on the following convulutional layers
- Why changed: After first layer, every following layers skips another pixel on shrinking size
- What happened: All the metrics improved

```
On my CustomCNN
Accuracy:  0.3095
Precision: 0.1198
Recall:    0.1209
F1-Score:  0.1056
```

Training History
![4th Run Training History](../figures/4th-run/history.png)

Confusion Matrix
![4th Run Confusion Matrix](../figures/4th-run/confusion_matrix.png)
