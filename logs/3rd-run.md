# 3rd Run

- What changed: Added more convulution layer
- Why changed: To prevent 101 labels squeezing in the 64 _in_feautures_
- What happened: All metrics went downhill

```
On my CustomCNN
Accuracy:  0.0922
Precision: 0.0009
Recall:    0.0099
F1-Score:  0.0017
```

Training History
![3rd Run Training History](../figures/3rd-run/history.png)

Confusion Matrix
![3rd Run Confusion Matrix](../figures/3rd-run/confusion_matrix.png)
