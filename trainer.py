"""训练模块：手写微调循环（预热 + 余弦退火、梯度裁剪、混合精度、早停）。"""
import math
import os

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, \
    precision_recall_fscore_support
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:  # torch >= 2.3 的新接口
    from torch.amp import GradScaler, autocast
    _AMP_NEW = True
except ImportError:  # 旧版本回退
    from torch.cuda.amp import GradScaler, autocast
    _AMP_NEW = False


class Trainer:
    """轻量训练器：不依赖 HuggingFace Trainer，训练细节完全自控。"""

    def __init__(self, model, train_loader, val_loader, cfg, device):
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader

        # 分组权重衰减：bias 与 LayerNorm 参数不做衰减
        no_decay = ["bias", "LayerNorm.weight"]
        groups = [
            {"params": [p for n, p in model.named_parameters()
                        if p.requires_grad and not any(nd in n for nd in no_decay)],
             "weight_decay": cfg.weight_decay},
            {"params": [p for n, p in model.named_parameters()
                        if p.requires_grad and any(nd in n for nd in no_decay)],
             "weight_decay": 0.0},
        ]
        self.optimizer = AdamW(groups, lr=cfg.learning_rate)

        # 学习率调度：线性预热 → 余弦退火
        total_steps = len(train_loader) * cfg.epochs
        warmup_steps = int(total_steps * cfg.warmup_ratio)

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        self.scheduler = LambdaLR(self.optimizer, lr_lambda)

        self.use_amp = cfg.use_amp and device.type == "cuda"
        self.scaler = (GradScaler("cuda", enabled=self.use_amp) if _AMP_NEW
                       else GradScaler(enabled=self.use_amp))

        self.best_val_loss = float("inf")
        self.patience_left = cfg.early_stop_patience
        self.history = []

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss, steps = 0.0, 0
        for step, batch in enumerate(self.train_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            amp_ctx = (autocast("cuda", enabled=self.use_amp) if _AMP_NEW
                       else autocast(enabled=self.use_amp))
            with amp_ctx:
                logits = self.model(input_ids, mask)
                loss = torch.nn.functional.cross_entropy(logits, labels)

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += loss.item()
            steps += 1
            if step % self.cfg.log_steps == 0:
                print(f"  epoch {epoch} | step {step}/{len(self.train_loader)} | "
                      f"loss {total_loss / steps:.4f} | "
                      f"lr {self.scheduler.get_last_lr()[0]:.2e}")
        return total_loss / steps

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        self.model.eval()
        total_loss, preds, labels = 0.0, [], []
        for batch in loader:
            input_ids = batch["input_ids"].to(self.device)
            mask = batch["attention_mask"].to(self.device)
            lab = batch["labels"].to(self.device)
            logits = self.model(input_ids, mask)
            total_loss += torch.nn.functional.cross_entropy(
                logits, lab).item() * len(lab)
            preds.extend(logits.argmax(-1).cpu().tolist())
            labels.extend(lab.cpu().tolist())

        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
        return {
            "loss": total_loss / len(labels),
            "accuracy": accuracy_score(labels, preds),
            "precision": p,
            "recall": r,
            "f1": f1,
            "confusion_matrix": confusion_matrix(labels, preds).tolist(),
        }

    def fit(self) -> list:
        """训练主循环：逐轮训练 + 验证，支持早停并保存最优模型。"""
        for epoch in range(1, self.cfg.epochs + 1):
            train_loss = self.train_epoch(epoch)
            val = self.evaluate(self.val_loader)
            print(f"== epoch {epoch} 完成: train_loss {train_loss:.4f} | "
                  f"val_loss {val['loss']:.4f} | val_acc {val['accuracy']:.4f} | "
                  f"val_f1 {val['f1']:.4f}")
            self.history.append({"epoch": epoch, "train_loss": train_loss, **val})

            if val["loss"] < self.best_val_loss:
                self.best_val_loss = val["loss"]
                self.patience_left = self.cfg.early_stop_patience
                self.save(os.path.join(self.cfg.output_dir, "best_model.pt"))
                print("  >> 验证损失创新低，已保存最优模型")
            else:
                self.patience_left -= 1
                if self.patience_left <= 0:
                    print(f"  >> 早停：验证损失连续 "
                          f"{self.cfg.early_stop_patience} 轮未改善")
                    break
        return self.history

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"model": self.model.state_dict(), "config": self.cfg}, path)

    def load_best(self):
        ckpt = torch.load(os.path.join(self.cfg.output_dir, "best_model.pt"),
                          map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        return self.model
