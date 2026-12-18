# Multi-Label Classification

Assign any number of labels per image (attributes, tags, findings).

```python
import torch
from fujicv.engine.trainer import Trainer
from fujicv.losses.multilabel import FocalBCELoss
from fujicv.metrics.multilabel import mAP, PerLabelAUROC
from fujicv.models.builder import ModelBuilder

model = ModelBuilder(
    "resnet50", task="multilabel", num_outputs=20, image_size=224,
).build()

trainer = Trainer(
    model=model, train_loader=train_loader, val_loader=val_loader,
    loss_fn=FocalBCELoss(gamma=2.0),
    metrics={"mAP": mAP()},
    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
    epochs=15, task="multilabel", output_dir="runs/multilabel",
    monitor_metric="val_mAP",
)
history = trainer.train()
```

## Label format

Targets are multi-hot float vectors of length `num_outputs`. With
`CSVImageDataset`, each row of the label column is a space/comma-separated
string (or a list), read according to `multilabel_format`:

| `multilabel_format` | Row | Target (`num_classes=3`) |
|---|---|---|
| `"indices"` | `"0 2"` | `[1, 0, 1]` |
| `"dense"` | `"1 0 1"` | `[1, 0, 1]` |
| `"names"` | `"cat dog"` | multi-hot over `class_to_idx` |

An empty or missing label means "no labels". The default, `"auto"`, picks
`"names"` if any token is not a number and `"dense"` if every row has the same
number of 0/1 values; otherwise `"indices"`. Rows such as `"0 1"` are
ambiguous, so set the format and `num_classes` explicitly:

```python
from fujicv.data import CSVImageDataset

ds = CSVImageDataset(df, "images/", "path", "labels", "multilabel",
                     transform=val_tf, num_classes=20, multilabel_format="indices")
```

Labels are checked when the dataset is created: out-of-range indices, unknown
names and vectors of the wrong length raise `ValueError`.

## Loss functions

| Loss | Notes |
|---|---|
| `BCEWithLogitsLoss` | Standard baseline |
| `FocalBCELoss` | Down-weights easy negatives (common with many labels) |
| `AsymmetricLoss` | State-of-the-art for long-tailed multi-label (Ben-Baruch 2021) |

```python
from fujicv.losses.multilabel import AsymmetricLoss

loss_fn = AsymmetricLoss(gamma_pos=0, gamma_neg=4, clip=0.05)
```

## Metrics

`mAP` (mean average precision) is the standard multi-label metric.
`PerLabelAUROC`, `SubsetAccuracy` and `HammingLoss` are also available.

The `Trainer` passes these metrics sigmoid probabilities, so thresholded
metrics behave exactly like the `Predictor`. When calling `SubsetAccuracy` or
`HammingLoss` yourself on raw logits, pass `from_logits=True`.

## Thresholding at inference

The `Predictor` applies a 0.5 threshold to sigmoid probabilities by default and
returns the list of predicted labels plus a mean confidence. Use the same
threshold for validation and inference:

```python
metrics = {"subset_acc": SubsetAccuracy(threshold=0.6)}
predictor = Predictor.from_checkpoint("runs/multilabel/best.pt", model=model, threshold=0.6)
```
