"""Regression tests for the FujiCV 1.16.0 review findings (fixed in 1.16.1).

Each section is named after the finding number in the review. The examples
are the ones the review reproduced on CPU.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from fujicv.engine.callbacks import CheckpointCallback, EarlyStopping, infer_metric_mode
from fujicv.engine.trainer import Trainer, UnpaddedDistributedSampler
from fujicv.losses.classification import CrossEntropyLoss
from fujicv.losses.regression import MSELoss

# ── Helpers ───────────────────────────────────────────────────────────────────


def _linear(in_features: int = 3, out_features: int = 3) -> nn.Module:
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(in_features, out_features))


def _cls_loader(n=8, batch_size=4, num_classes=3, seed=0, **kw):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 3, 8, 8, generator=g)
    y = torch.arange(n) % num_classes
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False, **kw)


def _reg_loader(n=8, batch_size=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 3, 8, 8, generator=g)
    y = torch.randn(n, 1, generator=g)
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)


class _Scripted:
    """Metric returning scripted values on validation calls (train calls get 0)."""

    def __init__(self, val_values):
        self.val_values = list(val_values)
        self.calls = 0

    def __call__(self, y_true, y_pred):
        self.calls += 1
        if self.calls % 2 == 1:  # Trainer calls train metrics, then val metrics
            return 0.0
        return self.val_values.pop(0)


def _trainer(tmp, model=None, loader=None, **kw):
    model = model if model is not None else _linear()
    loader = loader if loader is not None else _cls_loader()
    defaults = dict(
        model=model,
        train_loader=loader,
        val_loader=loader,
        loss_fn=CrossEntropyLoss(),
        metrics={},
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        epochs=1,
        task="classification",
        output_dir=tmp,
        mixed_precision=False,
        grad_clip=None,
        device="cpu",
    )
    defaults.update(kw)
    return Trainer(**defaults)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


# ── 01. Metric direction ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name,mode",
    [
        ("val_loss", "min"), ("val_mae", "min"), ("val_rmse", "min"), ("val_mse", "min"),
        ("val_mape", "min"), ("val_hammingloss", "min"), ("val_HammingLoss", "min"),
        ("val_accuracy", "max"), ("val_r2", "max"), ("val_R2Score", "max"),
        ("val_auroc", "max"), ("val_mAP", "max"), ("val_f1", "max"),
    ],
)
def test_infer_metric_mode(name, mode):
    assert infer_metric_mode(name) == mode


def test_lower_rmse_wins_checkpoint_selection(tmp_path):
    model = _linear(3, 1)
    t = _trainer(
        tmp_path, model=model, loader=_reg_loader(), loss_fn=MSELoss(), task="regression",
        metrics={"rmse": _Scripted([0.80, 0.64])}, monitor_metric="val_rmse", epochs=2,
        early_stopping_patience=1,
    )
    assert t.monitor_mode == "min" and t._early_stop.mode == "min"
    t.train()
    best = _load(tmp_path / "best.pt")
    assert best["val_rmse"] == pytest.approx(0.64)
    assert best["epoch"] == 1


def test_explicit_monitor_mode_overrides_inference(tmp_path):
    t = _trainer(tmp_path, monitor_metric="val_custom", monitor_mode="min")
    assert t._ckpt.mode == "min"
    with pytest.raises(ValueError):
        _trainer(tmp_path, monitor_mode="lowest")


def test_kfold_summary_uses_metric_direction():
    from fujicv.training.kfold import KFoldTrainer

    best = KFoldTrainer._best_per_metric(
        {"val_rmse": [0.80, 0.64], "val_r2": [0.1, 0.5], "val_loss": [float("nan"), 0.3]}
    )
    assert best == {"val_rmse": 0.64, "val_r2": 0.5, "val_loss": 0.3}


# ── 02. Resume ────────────────────────────────────────────────────────────────


def test_resume_does_not_overwrite_better_checkpoint(tmp_path):
    kw = dict(monitor_metric="val_score", monitor_mode="min")
    _trainer(tmp_path, metrics={"score": _Scripted([0.0400])}, epochs=1, **kw).train()
    assert _load(tmp_path / "best.pt")["val_score"] == pytest.approx(0.04)

    resumed = _trainer(
        tmp_path, metrics={"score": _Scripted([0.1296])}, epochs=2,
        resume_from=tmp_path / "last.pt", **kw,
    )
    assert resumed._ckpt.best == pytest.approx(0.04)
    resumed.train()
    best = _load(tmp_path / "best.pt")
    assert best["val_score"] == pytest.approx(0.04)
    assert best["epoch"] == 0


def test_resume_from_legacy_checkpoint_rebuilds_best(tmp_path):
    kw = dict(monitor_metric="val_score", monitor_mode="min", early_stopping_patience=3)
    _trainer(tmp_path, metrics={"score": _Scripted([0.04, 0.05])}, epochs=2, **kw).train()
    legacy = _load(tmp_path / "last.pt")
    del legacy["callback_states"]  # as written by FujiCV <= 1.16.0
    torch.save(legacy, tmp_path / "legacy.pt")

    resumed = _trainer(
        tmp_path, metrics={"score": _Scripted([0.1296])}, epochs=3,
        resume_from=tmp_path / "legacy.pt", **kw,
    )
    assert resumed._ckpt.best == pytest.approx(0.04)
    assert resumed._early_stop._counter == 1


def _run_with_scheduler(tmp, epochs, resume=None, ema=False):
    torch.manual_seed(0)
    model = _linear()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    t = _trainer(
        tmp, model=model, optimizer=opt, scheduler=sched, epochs=epochs, resume_from=resume,
        use_ema=ema, ema_decay=0.9, ema_warmup_steps=0, early_stopping_patience=5,
    )
    t.train()
    return t


@pytest.mark.parametrize("ema", [False, True])
def test_resumed_run_matches_uninterrupted_run(tmp_path, ema):
    full = _run_with_scheduler(tmp_path / "full", epochs=3, ema=ema)
    _run_with_scheduler(tmp_path / "split", epochs=2, ema=ema)
    resumed = _run_with_scheduler(
        tmp_path / "split", epochs=3, resume=tmp_path / "split" / "last.pt", ema=ema
    )

    assert resumed.optimizer.param_groups[0]["lr"] == pytest.approx(full.optimizer.param_groups[0]["lr"])
    for a, b in zip(full._model_core.parameters(), resumed._model_core.parameters()):
        torch.testing.assert_close(a, b)
    assert resumed._early_stop.state_dict() == full._early_stop.state_dict()
    if ema:
        for a, b in zip(full._ema.shadow.parameters(), resumed._ema.shadow.parameters()):
            torch.testing.assert_close(a, b)
    assert resumed.history.metrics["val_loss"] == pytest.approx(full.history.metrics["val_loss"])


# ── 03. AUROC ─────────────────────────────────────────────────────────────────


def test_auroc_binary_logits_use_positive_class_probability():
    from fujicv.metrics.classification import AUROC

    assert AUROC()(np.array([0, 1]), np.array([[10.0, 9.0], [0.0, 1.0]])) == pytest.approx(1.0)


def test_auroc_multiclass_logits_are_softmaxed():
    from fujicv.metrics.classification import AUROC

    assert AUROC()(np.array([0, 1, 2]), 4.0 * np.eye(3)) == pytest.approx(1.0)
    assert AUROC(multi_class="ovo")(np.array([0, 1, 2]), 4.0 * np.eye(3)) == pytest.approx(1.0)


def test_auroc_accepts_probabilities_unchanged():
    from fujicv.metrics.classification import AUROC

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(40, 4))
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.arange(40) % 4
    assert AUROC()(y, probs) == pytest.approx(AUROC()(y, logits))
    assert AUROC(from_logits=False)(y, probs) == pytest.approx(AUROC()(y, probs))


def test_auroc_skips_class_missing_from_validation():
    from fujicv.metrics.classification import AUROC

    y = np.array([0, 0, 1, 1])  # class 2 absent
    logits = np.array([[3.0, 0, 0], [2.0, 0, 0], [0, 3.0, 0], [0, 2.0, 0]])
    assert AUROC()(y, logits) == pytest.approx(1.0)
    assert np.isnan(AUROC()(np.array([1, 1]), np.array([[0.0, 1.0], [1.0, 0.0]])))


# ── 04. Gradient accumulation ─────────────────────────────────────────────────


def _one_epoch_weights(batch_size, accum, n=2, trainer_cls=Trainer, **extra):
    torch.manual_seed(0)
    X = torch.randn(n, 3, 4, 4, generator=torch.Generator().manual_seed(1))
    y = torch.tensor([0, 1, 2, 0, 1, 2][:n])
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    model = _linear()
    kwargs = dict(
        model=model, train_loader=loader, val_loader=loader, metrics={},
        optimizer=torch.optim.SGD(model.parameters(), lr=0.5), epochs=1,
        task="classification", output_dir=extra.pop("output_dir"), mixed_precision=False,
        grad_clip=extra.pop("grad_clip", None), device="cpu", grad_accum_steps=accum,
    )
    kwargs.update(extra)
    if "loss_fn" not in kwargs:
        kwargs["loss_fn"] = CrossEntropyLoss()
    t = trainer_cls(**kwargs)
    t.train()
    return model[-1].weight.detach().clone()


@pytest.mark.parametrize(
    "small,large",
    [
        ((1, 4, 2), (2, 1, 2)),  # partial group: two 1-sample batches, accum=4
        ((2, 2, 3), (3, 1, 3)),  # uneven group: batches of 2 and 1
        ((2, 2, 4), (4, 1, 4)),  # full group
        ((2, 2, 6), (4, 1, 6)),  # full group, then a partial group of 2
    ],
)
def test_accumulated_update_matches_large_batch(tmp_path, small, large):
    bs_a, acc_a, n = small
    bs_b, acc_b, _ = large
    w_small = _one_epoch_weights(bs_a, acc_a, n=n, output_dir=tmp_path / "a")
    w_large = _one_epoch_weights(bs_b, acc_b, n=n, output_dir=tmp_path / "b")
    torch.testing.assert_close(w_small, w_large)


def test_accumulation_with_clipping_matches_large_batch(tmp_path):
    w_small = _one_epoch_weights(1, 4, n=2, output_dir=tmp_path / "a", grad_clip=0.01)
    w_large = _one_epoch_weights(2, 1, n=2, output_dir=tmp_path / "b", grad_clip=0.01)
    torch.testing.assert_close(w_small, w_large)


def test_distillation_accumulation_matches_large_batch(tmp_path):
    from fujicv.engine.distillation_trainer import DistillationTrainer
    from fujicv.losses.distillation import DistillationLoss

    def run(bs, accum, out):
        torch.manual_seed(42)
        teacher = _linear()
        return _one_epoch_weights(
            bs, accum, n=2, trainer_cls=DistillationTrainer, output_dir=out,
            teacher=teacher, loss_fn=DistillationLoss(alpha=0.5, temperature=2.0),
        )

    torch.testing.assert_close(run(1, 4, tmp_path / "a"), run(2, 1, tmp_path / "b"))


# ── 05. Step-based schedulers ─────────────────────────────────────────────────


class _RecordingSGD(torch.optim.SGD):
    """SGD that records the learning rate used by every update."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.lrs = []

    def step(self, closure=None):
        self.lrs.append(self.param_groups[0]["lr"])
        return super().step(closure)


@pytest.mark.parametrize("accum,updates", [(1, 8), (2, 4)])
def test_onecycle_steps_once_per_optimizer_update(tmp_path, accum, updates):
    model = _linear()
    opt = _RecordingSGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.0, total_steps=updates)
    t = _trainer(tmp_path, model=model, optimizer=opt, scheduler=sched,
                 loader=_cls_loader(n=8, batch_size=1), grad_accum_steps=accum)
    assert t._lr_callback.interval == "step"
    t.train()
    assert sched.last_epoch == updates

    ref_opt = torch.optim.SGD(_linear().parameters(), lr=0.1)
    ref = torch.optim.lr_scheduler.OneCycleLR(ref_opt, max_lr=1.0, total_steps=updates)
    expected = []
    for _ in range(updates):
        expected.append(ref_opt.param_groups[0]["lr"])
        ref_opt.step()
        ref.step()
    assert opt.lrs == pytest.approx(expected)


def test_get_scheduler_records_interval():
    from fujicv.training.schedulers import get_scheduler

    opt = torch.optim.SGD(_linear().parameters(), lr=0.1)
    assert get_scheduler("cosine_warmup", opt, total_steps=100)._fujicv_interval == "step"
    assert get_scheduler("onecycle", opt, total_steps=100)._fujicv_interval == "step"
    assert get_scheduler("cosine", opt, epochs=10)._fujicv_interval == "epoch"
    assert get_scheduler("cosine", opt, epochs=10, steps_per_epoch=5)._fujicv_interval == "step"
    assert get_scheduler("plateau", opt)._fujicv_interval == "epoch"


def test_plateau_scheduler_rejects_step_interval(tmp_path):
    model = _linear()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="ReduceLROnPlateau"):
        _trainer(tmp_path, model=model, optimizer=opt, scheduler_interval="step",
                 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt))


def test_epoch_scheduler_still_steps_per_epoch(tmp_path):
    model = _linear()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    _trainer(tmp_path, model=model, optimizer=opt, scheduler=sched, epochs=2,
             loader=_cls_loader(n=8, batch_size=1)).train()
    assert sched.last_epoch == 2


# ── 06. EMA weights at inference ──────────────────────────────────────────────


@pytest.mark.parametrize("use_ema", [False, True])
def test_predictor_loads_the_weights_validation_used(tmp_path, use_ema):
    from fujicv.inference.predictor import Predictor

    torch.manual_seed(0)
    loader = _reg_loader(n=8, batch_size=8)
    model = _linear(3, 1)
    t = _trainer(
        tmp_path, model=model, loader=loader, loss_fn=MSELoss(), task="regression", epochs=3,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.5),
        use_ema=use_ema, ema_decay=0.5, ema_warmup_steps=0,
    )
    t.train()
    ckpt = _load(tmp_path / "best.pt")
    pred = Predictor.from_checkpoint(tmp_path / "best.pt", model=_linear(3, 1), device="cpu")
    X, y = next(iter(loader))
    with torch.no_grad():
        loss = nn.functional.mse_loss(pred.model(X), y).item()
    assert loss == pytest.approx(ckpt["val_loss"], rel=1e-5)
    assert ckpt["inference_weights"] == ("ema" if use_ema else "model")

    if use_ema:
        raw = Predictor.from_checkpoint(tmp_path / "best.pt", model=_linear(3, 1),
                                        device="cpu", weights="model")
        for a, b in zip(raw.model.parameters(), [ckpt["train_model_state_dict"]["2.weight"]]):
            torch.testing.assert_close(a.cpu(), b)


def test_predictor_prefers_ema_in_legacy_checkpoints(tmp_path):
    from fujicv.inference.predictor import Predictor

    raw, ema = _linear(), _linear()
    torch.save(
        {"model_state_dict": raw.state_dict(), "ema_state_dict": {"shadow": ema.state_dict()}},
        tmp_path / "legacy.pt",
    )
    p = Predictor.from_checkpoint(tmp_path / "legacy.pt", model=_linear(), device="cpu")
    torch.testing.assert_close(p.model[-1].weight.cpu(), ema[-1].weight)
    p = Predictor.from_checkpoint(tmp_path / "legacy.pt", model=_linear(), device="cpu", weights="model")
    torch.testing.assert_close(p.model[-1].weight.cpu(), raw[-1].weight)


# ── 07. Custom pooling ────────────────────────────────────────────────────────


@pytest.mark.parametrize("source", ["timm", "torchvision"])
@pytest.mark.parametrize("pooling", ["gem", "attention", "max"])
def test_custom_pooling_is_applied(source, pooling):
    from fujicv.models.builder import ModelBuilder

    model = ModelBuilder(
        "resnet18", backbone_source=source, pretrained=False, pooling=pooling,
        num_outputs=3, image_size=64,
    ).build()
    calls = []
    model._pool.register_forward_hook(lambda *a: calls.append(1))
    model(torch.randn(2, 3, 64, 64)).sum().backward()
    assert calls, "pooling module was bypassed"
    for p in model._pool.parameters():
        assert p.grad is not None and torch.any(p.grad != 0)


def test_custom_pooling_rejects_pre_pooled_features():
    from fujicv.models.builder import _AssembledModel
    from fujicv.models.custom_layers import GeM

    pooled_backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
    model = _AssembledModel(pooled_backbone, "cnn", nn.Sequential(), nn.Linear(3, 2),
                            pool=GeM(), pool_type="gem")
    with pytest.raises(ValueError, match="already pooled"):
        model(torch.randn(1, 3, 8, 8))


# ── 08. Multilabel metrics vs inference ───────────────────────────────────────


def test_multilabel_validation_metrics_use_sigmoid(tmp_path):
    from fujicv.metrics.multilabel import HammingLoss, SubsetAccuracy

    t = _trainer(tmp_path, task="multilabel",
                 metrics={"subset": SubsetAccuracy(), "hamming": HammingLoss()})
    targets = np.array([[1, 0], [0, 1]])
    logits = np.array([[0.2, -1.0], [-0.1, 0.2]])
    m = t._compute_metrics("val", targets, logits)
    assert m["val_subset"] == 1.0
    assert m["val_hamming"] == 0.0
    assert SubsetAccuracy(from_logits=True)(targets, logits) == 1.0


@pytest.mark.parametrize("threshold", [0.5, 0.6])
def test_multilabel_validation_agrees_with_predictor(tmp_path, threshold):
    from fujicv.inference.predictor import Predictor
    from fujicv.metrics.multilabel import SubsetAccuracy

    logits = np.array([[0.3, -1.0], [0.5, 0.2], [-2.0, 2.0]])
    probs = torch.sigmoid(torch.tensor(logits))
    pred = Predictor(_linear(), task="multilabel", device="cpu", threshold=threshold,
                     class_to_idx={"a": 0, "b": 1})
    labels, _ = pred._decode_scores(probs)
    predicted = np.array([[int("a" in row), int("b" in row)] for row in labels])

    t = _trainer(tmp_path, task="multilabel", metrics={"subset": SubsetAccuracy(threshold=threshold)})
    assert t._compute_metrics("val", predicted, logits)["val_subset"] == 1.0


# ── 09. Non-finite scores ─────────────────────────────────────────────────────


def test_checkpoint_ignores_nan_then_accepts_finite(tmp_path):
    cb = CheckpointCallback(tmp_path, monitor="val_loss", mode="min")
    assert not cb.step({"val_loss": float("nan")}, _linear())
    assert not (tmp_path / "best.pt").exists()
    assert cb.step({"val_loss": 0.04}, _linear())
    assert cb.best == pytest.approx(0.04)
    assert not cb.step({"val_loss": float("inf")}, _linear())


def test_early_stopping_ignores_nan_reference():
    es = EarlyStopping(patience=2, monitor="val_loss", mode="min")
    assert not es.step({"val_loss": float("nan")})
    assert not es.step({"val_loss": 0.04})
    assert es._best == pytest.approx(0.04) and es._counter == 0
    assert not es.step({"val_loss": float("nan")})
    assert es.step({"val_loss": 0.05})


# ── 10. Mixup / CutMix training metrics ───────────────────────────────────────


class _ImageLabelDataset(Dataset):
    def __init__(self, n=8, num_classes=3):
        g = torch.Generator().manual_seed(0)
        self.X = torch.randn(n, 3, 8, 8, generator=g)
        self.y = [i % num_classes for i in range(n)]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


@pytest.mark.parametrize("collator_name", ["MixupCollator", "CutMixCollator"])
@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_soft_target_collators_keep_training_metrics_defined(tmp_path, collator_name, prob):
    import fujicv.data.mixup as mixup
    from fujicv.metrics.classification import AUROC, Accuracy

    collator = getattr(mixup, collator_name)(num_classes=3, prob=prob)
    train_loader = DataLoader(_ImageLabelDataset(), batch_size=4, collate_fn=collator)
    t = _trainer(tmp_path, train_loader=train_loader, val_loader=_cls_loader(),
                 metrics={"accuracy": Accuracy(), "auroc": AUROC()})
    t.train()
    assert np.isfinite(t.history.metrics["train_accuracy"][0])
    assert np.isfinite(t.history.metrics["train_auroc"][0])


# ── 11. K-Fold with drop_last ─────────────────────────────────────────────────


def test_kfold_keeps_incomplete_validation_batches(tmp_path):
    from fujicv.training.kfold import KFoldTrainer

    df = pd.DataFrame({"img": [f"{i}.jpg" for i in range(12)], "label": [i % 3 for i in range(12)]})

    def dataset_factory(fold_df, _transform):
        X = torch.randn(len(fold_df), 3, 8, 8)
        y = torch.tensor(fold_df["label"].values)
        return TensorDataset(X, y)

    def trainer_factory(model, train_loader, val_loader):
        return _trainer(tmp_path, model=model, train_loader=train_loader, val_loader=val_loader,
                        optimizer=torch.optim.SGD(model.parameters(), lr=0.1))

    results = KFoldTrainer(
        model_factory=_linear, train_df=df, dataset_factory=dataset_factory,
        train_transform=None, val_transform=None, trainer_factory=trainer_factory,
        n_splits=2, output_dir=tmp_path, dataloader_kwargs={"batch_size": 4, "drop_last": True},
    ).run()
    assert results["oof_preds"].shape == (12, 3)
    assert not np.isnan(results["oof_preds"]).any()
    np.testing.assert_array_equal(results["oof_targets"], df["label"].values)


def test_kfold_oof_predictions_come_from_best_checkpoint(tmp_path):
    from fujicv.training.kfold import KFoldTrainer

    df = pd.DataFrame({"img": [f"{i}.jpg" for i in range(8)], "label": [i % 3 for i in range(8)]})
    X_all = torch.randn(8, 3, 8, 8)

    def dataset_factory(fold_df, _transform):
        idx = [int(s.split(".")[0]) for s in fold_df["img"]]
        return TensorDataset(X_all[idx], torch.tensor(fold_df["label"].values))

    def trainer_factory(model, train_loader, val_loader):
        # Best score in epoch 0, then worse: OOF must use the epoch-0 weights.
        return _trainer(tmp_path, model=model, train_loader=train_loader, val_loader=val_loader,
                        optimizer=torch.optim.SGD(model.parameters(), lr=1.0), epochs=3,
                        metrics={"score": _Scripted([0.1, 0.5, 0.9])},
                        monitor_metric="val_score", monitor_mode="min")

    results = KFoldTrainer(
        model_factory=_linear, train_df=df, dataset_factory=dataset_factory,
        train_transform=None, val_transform=None, trainer_factory=trainer_factory,
        n_splits=2, output_dir=tmp_path,
    ).run()
    for fold in range(2):
        assert _load(tmp_path / f"fold_{fold}" / "best.pt")["epoch"] == 0
    # Fold 0's out-of-fold rows must equal predictions from fold 0's best.pt.
    best0 = _load(tmp_path / "fold_0" / "best.pt")
    model = _linear()
    model.load_state_dict(best0["model_state_dict"])
    with torch.no_grad():
        expected = model(X_all).numpy()
    matches = [np.allclose(results["oof_preds"][i], expected[i], atol=1e-5) for i in range(8)]
    assert sum(matches) == 4  # exactly the 4 rows validated in fold 0


# ── 12. Distributed validation padding ────────────────────────────────────────


def test_unpadded_sampler_counts_every_sample_once():
    ds = list(range(5))
    shards = [list(UnpaddedDistributedSampler(ds, num_replicas=2, rank=r)) for r in range(2)]
    assert shards == [[0, 2, 4], [1, 3]]
    assert [len(UnpaddedDistributedSampler(ds, 2, r)) for r in range(2)] == [3, 2]
    assert sorted(shards[0] + shards[1]) == ds
    assert list(UnpaddedDistributedSampler([0], num_replicas=2, rank=1)) == []


# ── 13. Multilabel CSV parsing ────────────────────────────────────────────────


@pytest.fixture
def image_dir(tmp_path):
    from PIL import Image

    for i in range(3):
        Image.new("RGB", (4, 4)).save(tmp_path / f"{i}.png")
    return tmp_path


def _ml_dataset(image_dir, labels, **kw):
    from fujicv.data.datasets import CSVImageDataset

    df = pd.DataFrame({"img": [f"{i}.png" for i in range(len(labels))], "labels": labels})
    return CSVImageDataset(df, image_dir, "img", "labels", "multilabel", **kw)


def test_multilabel_indices_become_multi_hot(image_dir):
    ds = _ml_dataset(image_dir, ["0 2", "1", ""], num_classes=3)
    assert ds.multilabel_format == "indices"
    assert ds[0][1].tolist() == [1.0, 0.0, 1.0]
    assert ds[1][1].tolist() == [0.0, 1.0, 0.0]
    assert ds[2][1].tolist() == [0.0, 0.0, 0.0]


def test_multilabel_missing_label_is_empty(image_dir):
    ds = _ml_dataset(image_dir, ["0,2", float("nan")], num_classes=3, multilabel_format="indices")
    assert ds[1][1].tolist() == [0.0, 0.0, 0.0]


def test_multilabel_dense_and_names(image_dir):
    dense = _ml_dataset(image_dir, ["1 0 1", "0 1 0"])
    assert dense.multilabel_format == "dense"
    assert dense[0][1].tolist() == [1.0, 0.0, 1.0]

    names = _ml_dataset(image_dir, ["cat dog", "dog"])
    assert names.multilabel_format == "names"
    assert names.class_to_idx == {"cat": 0, "dog": 1}
    assert names[1][1].tolist() == [0.0, 1.0]


def test_multilabel_rejects_invalid_labels(image_dir):
    with pytest.raises(ValueError, match="out of range"):
        _ml_dataset(image_dir, ["0 3"], num_classes=3, multilabel_format="indices")
    with pytest.raises(ValueError, match="expected 3"):
        _ml_dataset(image_dir, ["1 0"], num_classes=3, multilabel_format="dense")
    with pytest.raises(ValueError, match="Unknown multilabel class"):
        _ml_dataset(image_dir, ["cow"], class_to_idx={"cat": 0}, multilabel_format="names")
    with pytest.raises(ValueError, match="multilabel_format"):
        _ml_dataset(image_dir, ["0"], multilabel_format="bits")


# ── 14. Loss buffers on the training device ───────────────────────────────────


def test_trainer_moves_loss_buffers_to_device(tmp_path):
    from fujicv.losses.classification import WeightedCrossEntropyLoss

    loss = WeightedCrossEntropyLoss(class_counts=torch.tensor([5, 3, 1]))
    t = _trainer(tmp_path, loss_fn=loss)
    assert loss.loss.weight.device == t.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_weighted_ce_cuda_step_with_cpu_class_counts(tmp_path):
    from fujicv.losses.classification import WeightedCrossEntropyLoss

    loss = WeightedCrossEntropyLoss(class_counts=torch.tensor([5, 3, 1]))  # created on CPU
    t = _trainer(tmp_path, loss_fn=loss, device="cuda")
    t.train()
    assert loss.loss.weight.device.type == "cuda"
    assert np.isfinite(t.history.metrics["train_loss"][0])


# ── 15. Inference preprocessing ───────────────────────────────────────────────


class _TransformDataset(Dataset):
    def __init__(self, transform, n=4):
        self.transform = transform
        rng = np.random.default_rng(0)
        self.images = [rng.integers(0, 255, (40, 40, 3), dtype=np.uint8) for _ in range(n)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(image=self.images[i])["image"], i % 3


def test_predictor_reproduces_validation_preprocessing(tmp_path):
    from fujicv.data.transforms import get_val_transforms
    from fujicv.inference.predictor import Predictor

    tf = get_val_transforms(32, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
    ds = _TransformDataset(tf)
    loader = DataLoader(ds, batch_size=2)
    t = _trainer(tmp_path, loader=loader)
    assert t.preprocessing == {"image_size": 32, "mean": (0.5,) * 3, "std": (0.25,) * 3}
    t.train()

    pred = Predictor.from_checkpoint(tmp_path / "best.pt", model=_linear(), device="cpu")
    assert pred.image_size == 32
    torch.testing.assert_close(pred.preprocess(ds.images[0])[0], ds[0][0])

    custom = lambda image: {"image": torch.zeros(3, 8, 8)}  # noqa: E731
    pred = Predictor.from_checkpoint(tmp_path / "best.pt", model=_linear(), device="cpu",
                                     transform=custom)
    assert pred.preprocess(ds.images[0]).shape == (1, 3, 8, 8)


# ── 16. Empty loaders ─────────────────────────────────────────────────────────


def test_empty_training_loader_is_reported(tmp_path):
    small = _cls_loader(n=3, batch_size=4, drop_last=True)
    with pytest.raises(ValueError, match=r"training DataLoader is empty: drop_last=True"):
        _trainer(tmp_path, train_loader=small, val_loader=_cls_loader())


def test_empty_validation_dataset_is_reported(tmp_path):
    empty = DataLoader(TensorDataset(torch.empty(0, 3, 8, 8), torch.empty(0, dtype=torch.long)),
                       batch_size=4)
    with pytest.raises(ValueError, match=r"validation DataLoader is empty: the dataset is empty"):
        _trainer(tmp_path, train_loader=_cls_loader(), val_loader=empty)


# ── Documented recipe: train, reload, predict (offline, synthetic data) ──────


def test_kaggle_recipe_end_to_end(tmp_path):
    """The Kaggle-guide baseline: CSV → splits → loaders → train → reload → predict."""
    from PIL import Image

    from fujicv.data import build_dataloaders, build_splits
    from fujicv.inference.predictor import Predictor
    from fujicv.losses import get_loss
    from fujicv.metrics import get_metric
    from fujicv.models.builder import ModelBuilder

    img_dir = tmp_path / "train_images"
    img_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):
        label = ["cat", "dog", "fox"][i % 3]
        colour = {"cat": (200, 30, 30), "dog": (30, 200, 30), "fox": (30, 30, 200)}[label]
        arr = np.clip(np.array(colour) + rng.integers(-20, 20, (40, 40, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(img_dir / f"{i}.png")
        rows.append({"path": f"{i}.png", "label": label})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)

    dataset_cfg = {
        "csv_path": str(tmp_path / "train.csv"), "image_dir": str(img_dir),
        "image_col": "path", "label_col": "label", "task": "classification",
        "batch_size": 8, "num_workers": 0, "pin_memory": False,
    }
    train_df, val_df, _ = build_splits(dataset_cfg)
    train_loader, val_loader, _ = build_dataloaders(
        train_df, val_df, None, dataset_cfg, {"level": "light", "image_size": 32}
    )
    class_to_idx = train_loader.dataset.class_to_idx

    def build():
        return ModelBuilder("resnet18", pretrained=False, task="classification",
                            num_outputs=3, image_size=32).build()

    model = build()
    trainer = Trainer(
        model=model, train_loader=train_loader, val_loader=val_loader,
        loss_fn=get_loss("LabelSmoothingCE", {"smoothing": 0.1}),
        metrics={"accuracy": get_metric("Accuracy"), "auroc": get_metric("AUROC")},
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
        epochs=2, task="classification", output_dir=tmp_path / "out",
        class_to_idx=class_to_idx, device="cpu", mixed_precision=False,
    )
    history = trainer.train()
    assert len(history.metrics["val_accuracy"]) == 2
    assert np.isfinite(history.metrics["val_auroc"]).all()

    predictor = Predictor.from_checkpoint(tmp_path / "out" / "best.pt", model=build(), device="cpu")
    assert predictor.image_size == 32
    label, confidence = predictor.predict(img_dir / "0.png")
    assert label in class_to_idx and 0.0 <= confidence <= 1.0
