"""
全量评价指标：分类 + 回归（用预测概率作为回归值）
输入：
    y_true  : np.ndarray (N,)  ground truth，0/1 整数
    y_logit : np.ndarray (N,)  模型原始输出（未经 sigmoid）
"""
import numpy as np
from sklearn.metrics import (
    # 分类
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    cohen_kappa_score,
    log_loss,
    brier_score_loss,
    confusion_matrix,
    # 回归（对预测概率做回归评估）
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    explained_variance_score,
    median_absolute_error,
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def compute_metrics(y_true: np.ndarray, y_logit: np.ndarray,
                    threshold: float = 0.5) -> dict:
    y_prob = sigmoid(y_logit)
    y_pred = (y_prob >= threshold).astype(int)
    y_true = y_true.astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics: dict = {
        # ── 分类：准确率族 ─────────────────────────────────────
        "accuracy":          accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),

        # ── 分类：精确率 / 召回率 / F1 ─────────────────────────
        "precision":         precision_score(y_true, y_pred, zero_division=0),
        "recall":            recall_score(y_true, y_pred, zero_division=0),
        "specificity":       tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1":                f1_score(y_true, y_pred, zero_division=0),
        "f1_macro":          f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted":       f1_score(y_true, y_pred, average="weighted", zero_division=0),

        # ── 分类：概率评分 ─────────────────────────────────────
        "auc_roc":           roc_auc_score(y_true, y_prob),
        "auc_pr":            average_precision_score(y_true, y_prob),   # = AP
        "log_loss":          log_loss(y_true, y_prob),
        "brier_score":       brier_score_loss(y_true, y_prob),

        # ── 分类：一致性 ───────────────────────────────────────
        "mcc":               matthews_corrcoef(y_true, y_pred),
        "cohen_kappa":       cohen_kappa_score(y_true, y_pred),

        # ── 混淆矩阵基础量 ─────────────────────────────────────
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),

        # ── 回归族（以预测概率为预测值）──────────────────────────
        # 反映概率估计的校准质量
        "mse":               mean_squared_error(y_true, y_prob),
        "rmse":              float(np.sqrt(mean_squared_error(y_true, y_prob))),
        "mae":               mean_absolute_error(y_true, y_prob),
        "median_ae":         median_absolute_error(y_true, y_prob),
        "r2":                r2_score(y_true, y_prob),
        "explained_var":     explained_variance_score(y_true, y_prob),

        # ── 其他 ───────────────────────────────────────────────
        "positive_rate_true": float(y_true.mean()),
        "positive_rate_pred": float(y_pred.mean()),
    }
    return metrics


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """纯回归指标：y_true 和 y_pred 均为连续值（如收益率）。"""
    # 过滤 NaN/inf（model 输出偶发 NaN 时不崩溃）
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return {"mse": float("nan"), "rmse": float("nan"), "mae": float("nan"),
                "median_ae": float("nan"), "r2": float("nan"), "explained_var": float("nan")}
    y_true, y_pred = y_true[mask], y_pred[mask]

    mse = mean_squared_error(y_true, y_pred)
    return {
        "mse":          float(mse),
        "rmse":         float(np.sqrt(mse)),
        "mae":          float(mean_absolute_error(y_true, y_pred)),
        "median_ae":    float(median_absolute_error(y_true, y_pred)),
        "r2":           float(r2_score(y_true, y_pred)),
        "explained_var": float(explained_variance_score(y_true, y_pred)),
    }


def format_metrics(metrics: dict, skip: tuple = ("tp", "fp", "tn", "fn")) -> str:
    """格式化打印指标，分组展示"""
    groups = {
        "准确率族":   ["accuracy", "balanced_accuracy"],
        "精确率/召回": ["precision", "recall", "specificity", "f1", "f1_macro", "f1_weighted"],
        "概率评分":   ["auc_roc", "auc_pr", "log_loss", "brier_score"],
        "一致性":     ["mcc", "cohen_kappa"],
        "回归族":     ["mse", "rmse", "mae", "median_ae", "r2", "explained_var"],
        "分布":       ["positive_rate_true", "positive_rate_pred"],
        "混淆矩阵":   ["tp", "fp", "tn", "fn"],
    }
    lines = []
    for group, keys in groups.items():
        lines.append(f"\n  [{group}]")
        for k in keys:
            if k in metrics:
                v = metrics[k]
                if isinstance(v, float):
                    lines.append(f"    {k:<22} {v:.6f}")
                else:
                    lines.append(f"    {k:<22} {v}")
    return "\n".join(lines)
