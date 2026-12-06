# 5th Run

- What changed: Add batch normalization convolutional layer
- Why changed: To stablized the activation per each convolutional layer so that deeper stack learns
- What happened: The accuracy almost doubles, the precision, recall and f1-scores increases ~4x. With increase precision, recall and f1-scores, the model no longer collapses to a few classes, and actually predicting across the 101 labels

```
On my CustomCNN
Accuracy:  0.5968
Precision: 0.4796
Recall:    0.4307
F1-Score:  0.4245
```

Training History
![5th Run Training History](../figures/5th-run/history.png)

Confusion Matrix
![5th Run Confusion Matrix](../figures/5th-run/confusion_matrix.png)
