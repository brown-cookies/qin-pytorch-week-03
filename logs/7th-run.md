
# 7th Run

- What changed: Changed from CustomCNN to Resnet50 Feature Extraction Tranfer learning with fine tuning
- Why changed: To see whether transfer learning beats features frozen backbone 
- What happened: its close, the increase is minimal

```
On my ResNet50 Transfer learning Fine-Tuning
Accuracy:  0.9078
Precision: 0.8911
Recall:    0.8633
F1-Score:  0.8690
```

Training History
![7th Run Training History](../figures/7th-run/history.png)

Confusion Matrix
![7th Run Confusion Matrix](../figures/7th-run/confusion_matrix.png)
