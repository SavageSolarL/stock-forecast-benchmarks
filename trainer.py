import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import compute_metrics, compute_regression_metrics, format_metrics


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: str,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        save_path: str | None = None,
        task: str = "regress",          # "regress" | "classify"
    ):
        self.model = model.to(device)
        self.device = device
        self.epochs = epochs
        self.save_path = save_path or f"best_{type(model).__name__}.pt"
        self.task = task

        if task == "regress":
            # HuberLoss 对异常值鲁棒，delta=0.05 表示 5% 收益率以内用 MSE，以外用 L1
            self.criterion = nn.HuberLoss(delta=0.05)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=lr * 0.01
        )

    # ── 单 epoch 训练 ────────────────────────────────────────────
    def _train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss, n = 0.0, 0
        pbar = tqdm(
            loader,
            desc=f"Ep{epoch:02d}/{self.epochs} [train]",
            unit="batch",
            dynamic_ncols=True,
        )
        for xb, yb in pbar:
            xb = xb.to(self.device, non_blocking=True)
            yb = yb.to(self.device, non_blocking=True)

            out = self.model(xb)
            loss = self.criterion(out, yb)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n += 1
            pbar.set_postfix(
                loss=f"{total_loss / n:.4f}",
                lr=f"{self.optimizer.param_groups[0]['lr']:.1e}",
            )
        return total_loss / n

    # ── 单 epoch 验证 ────────────────────────────────────────────
    @torch.no_grad()
    def _eval_epoch(self, loader: DataLoader, epoch: int) -> dict:
        self.model.eval()
        all_outs, all_labels, val_loss, n = [], [], 0.0, 0

        for xb, yb in tqdm(
            loader,
            desc=f"Ep{epoch:02d}/{self.epochs} [val  ]",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        ):
            xb = xb.to(self.device, non_blocking=True)
            yb = yb.to(self.device, non_blocking=True)
            out = self.model(xb)
            val_loss += self.criterion(out, yb).item()
            n += 1
            all_outs.append(out.cpu().float().numpy())
            all_labels.append(yb.cpu().float().numpy())

        preds  = np.concatenate(all_outs)
        labels = np.concatenate(all_labels)

        if self.task == "regress":
            metrics = compute_regression_metrics(labels, preds)
        else:
            metrics = compute_metrics(labels, preds)

        metrics["loss"] = val_loss / n
        return metrics

    # ── 完整训练流程 ─────────────────────────────────────────────
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        """
        训练全部 epoch。

        返回值：
            "best_metrics"  : 回归→R²最高 / 分类→AUC_ROC最高 的 epoch 完整指标
            "best_epoch"    : 最优 epoch 编号
            "history"       : 每 epoch 记录列表
        """
        best_score = -float("inf")
        best_metrics: dict = {}
        best_epoch = 1
        history: list[dict] = []

        # 回归看 r2（越高越好），分类看 auc_roc
        best_key = "r2" if self.task == "regress" else "auc_roc"

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(train_loader, epoch)
            val_metrics = self._eval_epoch(val_loader, epoch)
            self.scheduler.step()

            epoch_record: dict = {
                "epoch": epoch,
                "train_loss": train_loss,
                **val_metrics,
            }
            history.append(epoch_record)

            flag = ""
            score = val_metrics.get(best_key, -float("inf"))
            if score > best_score:
                best_score = score
                best_metrics = val_metrics.copy()
                best_epoch = epoch
                torch.save(self.model.state_dict(), self.save_path)
                flag = "  ← best"

            if self.task == "regress":
                print(
                    f"Ep{epoch:02d}  "
                    f"train={train_loss:.5f}  "
                    f"val={val_metrics['loss']:.5f}  "
                    f"mse={val_metrics['mse']:.5f}  "
                    f"mae={val_metrics['mae']:.5f}  "
                    f"rmse={val_metrics['rmse']:.5f}  "
                    f"r2={val_metrics['r2']:.5f}"
                    f"{flag}"
                )
            else:
                print(
                    f"Ep{epoch:02d}  "
                    f"train={train_loss:.4f}  "
                    f"val={val_metrics['loss']:.4f}  "
                    f"auc={val_metrics['auc_roc']:.4f}  "
                    f"f1={val_metrics['f1']:.4f}  "
                    f"acc={val_metrics['accuracy']:.4f}  "
                    f"mse={val_metrics['mse']:.4f}  "
                    f"mae={val_metrics['mae']:.4f}  "
                    f"rmse={val_metrics['rmse']:.4f}  "
                    f"r2={val_metrics['r2']:.4f}"
                    f"{flag}"
                )

        print(f"\n{'=' * 55}")
        print(f"Best Val Metrics  (epoch={best_epoch}, {best_key}={best_score:.5f})")
        print(format_metrics(best_metrics))
        print("=" * 55)

        return {
            "best_metrics": best_metrics,
            "best_epoch": best_epoch,
            "history": history,
        }
