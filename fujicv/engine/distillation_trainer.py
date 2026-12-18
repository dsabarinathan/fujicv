"""Distillation-aware Trainer that feeds teacher logits to DistillationLoss."""

from __future__ import annotations

import logging
from typing import Any, Tuple

import torch
import torch.nn as nn

from fujicv.engine.trainer import Trainer
from fujicv.losses.distillation import DistillationLoss

logger = logging.getLogger(__name__)


class DistillationTrainer(Trainer):
    """Extends :class:`Trainer` with knowledge distillation support.

    The teacher model is kept frozen throughout training.  Each batch passes
    through both teacher (no grad) and student (with grad), and the
    :class:`~fujicv.losses.distillation.DistillationLoss` combines the soft
    KL-divergence loss with the hard cross-entropy loss.

    Args:
        teacher: Frozen teacher ``nn.Module``.  Will be set to ``eval()``
            and moved to the same device as the student.
        All other args are forwarded to :class:`Trainer`.

    Example::

        from fujicv.engine.distillation_trainer import DistillationTrainer
        from fujicv.losses.distillation import DistillationLoss

        trainer = DistillationTrainer(
            teacher=resnet50_pretrained,
            model=resnet18_student,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=DistillationLoss(alpha=0.7, temperature=4.0),
            metrics={"accuracy": Accuracy()},
            optimizer=optimizer,
            epochs=20,
            task="classification",
            output_dir="runs/distill",
        )
        history = trainer.train()
    """

    def __init__(self, teacher: nn.Module, **kwargs: Any) -> None:
        # Validate loss type before calling super().__init__
        loss_fn = kwargs.get("loss_fn")
        if loss_fn is not None and not isinstance(loss_fn, DistillationLoss):
            raise TypeError(
                f"DistillationTrainer requires a DistillationLoss, got {type(loss_fn).__name__}. "
                "Use: loss_fn=DistillationLoss(alpha=0.7, temperature=4.0)"
            )

        super().__init__(**kwargs)

        self.teacher = teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.teacher.to(self.device)
        logger.info(
            "DistillationTrainer: teacher=%s → student=%s  device=%s",
            type(teacher).__name__,
            type(self.model).__name__,
            self.device,
        )

    # ------------------------------------------------------------------
    # Inject teacher logits into the shared Trainer loop
    # ------------------------------------------------------------------

    def _forward_loss(
        self, images: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Teacher forward is always frozen / no-grad. Everything else (gradient
        # accumulation, step schedulers, EMA, metrics, DDP gathering) is shared
        # with Trainer._run_epoch.
        with torch.no_grad():
            teacher_logits = self.teacher(images)
        student_logits = self.model(images)
        return student_logits, self.loss_fn(student_logits, teacher_logits, targets)
