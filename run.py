"""
使用方法：
    python run.py --model mlp
    python run.py --model gru   --epochs 30 --lr 5e-4
    python run.py --model lstm  --batch 4096
    python run.py --model transformer
    python run.py --model informer
    python run.py --model cnn
    python run.py --model all              # 训练全部模型（逐个跑完）

    # 使用原始 CSV 数据（对照组，无自定义指标）
    python run.py --model mlp --raw
    python run.py --model all --raw        # 全部模型 × 原始数据

    # 任务类型：回归（默认）或分类
    python run.py --model mlp --task regress   # 预测连续收益率，看 mse/mae/rmse/r2
    python run.py --model mlp --task classify  # 预测涨跌方向，看 auc/f1/accuracy

可选参数：
    --model      : mlp / cnn / gru / lstm / transformer / informer / all
    --epochs     : 训练轮数（默认 20）
    --lr         : 学习率（默认 1e-3）
    --batch      : batch size（默认 8192）
    --data       : parquet 路径（默认 final_dataset_with_target.parquet）
    --raw        : 使用原始 CSV 数据（data/day/），不含自定义指标
    --data-dir   : 原始 CSV 目录（--raw 时有效，默认 data/day）
    --output-dir : 指标保存目录（默认 results）
    --task       : regress（默认）或 classify
"""

import argparse
import csv
import json
import os
from datetime import datetime

import torch
from torch.utils.data import DataLoader

from models import _REGISTRY, get_model
from trainer import Trainer

# ── 指标持久化工具 ────────────────────────────────────────────────


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_metrics_json(
    metrics: dict, model_name: str, data_tag: str, output_dir: str
) -> str:
    """将单模型指标写成 JSON，返回文件路径。"""
    _ensure_dir(output_dir)
    filename = f"{model_name}_{data_tag}_metrics.json"
    filepath = os.path.join(output_dir, filename)
    payload = {
        "model": model_name,
        "data_tag": data_tag,
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[✓] 指标已保存 → {filepath}")
    return filepath


def save_summary_csv(all_results: list[dict], data_tag: str, output_dir: str) -> str:
    """
    将多模型汇总结果写成 CSV。
    all_results: [{"model": str, "metrics": dict}, ...]
    """
    _ensure_dir(output_dir)
    filename = f"summary_{data_tag}.csv"
    filepath = os.path.join(output_dir, filename)

    # 收集所有可能的指标键（保持顺序）
    key_order = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f1_macro",
        "f1_weighted",
        "auc_roc",
        "auc_pr",
        "log_loss",
        "brier_score",
        "mcc",
        "cohen_kappa",
        "mse",
        "rmse",
        "mae",
        "median_ae",
        "r2",
        "explained_var",
        "loss",
        "positive_rate_true",
        "positive_rate_pred",
        "tp",
        "fp",
        "tn",
        "fn",
    ]

    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        header = ["model"] + key_order
        writer.writerow(header)
        for item in all_results:
            m = item["metrics"]
            row = [item["model"]] + [m.get(k, "") for k in key_order]
            writer.writerow(row)

    print(f"[✓] 汇总 CSV 已保存 → {filepath}")
    return filepath


# ── 单模型训练入口 ────────────────────────────────────────────────


def save_history_csv(
    history: list, model_name: str, data_tag: str, output_dir: str
) -> str:
    """将每 epoch 的训练指标历史写成 CSV，返回文件路径。"""
    _ensure_dir(output_dir)
    filename = f"{model_name}_{data_tag}_history.csv"
    filepath = os.path.join(output_dir, filename)

    if not history:
        return filepath

    # 以第一条记录的键作为列头
    fieldnames = list(history[0].keys())
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    print(f"[✓] 训练历史已保存 → {filepath}")
    return filepath


def train_one(
    model_name: str, args, train_loader, val_loader, in_dim: int, data_tag: str
) -> dict:
    model = get_model(model_name, in_dim)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'=' * 60}")
    print(f"Model : {model_name.upper()}  |  Params: {n_params:,}")
    print(f"Epochs: {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch}  |  Task: {args.task}")
    print(f"{'=' * 60}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    _ensure_dir(args.output_dir)
    save_pt = os.path.join(args.output_dir, f"best_{model_name}_{data_tag}.pt")
    trainer = Trainer(
        model,
        device,
        lr=args.lr,
        weight_decay=1e-4,
        epochs=args.epochs,
        save_path=save_pt,
        task=args.task,
    )
    result = trainer.fit(train_loader, val_loader)

    best_metrics = result["best_metrics"]
    history = result["history"]

    # 持久化：最优指标 JSON + 每 epoch 历史 CSV
    save_metrics_json(best_metrics, model_name, data_tag, args.output_dir)
    save_history_csv(history, model_name, data_tag, args.output_dir)
    return best_metrics


# ── 主流程 ───────────────────────────────────────────────────────


def main():
    all_model_names = list(_REGISTRY.keys())

    parser = argparse.ArgumentParser(description="Stock Index DL Baseline")
    parser.add_argument(
        "--model",
        default="mlp",
        choices=all_model_names + ["all"],
        help="模型名称，或 all 训练全部模型",
    )
    parser.add_argument("--epochs", type=int, default=20, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--batch", type=int, default=8192, help="batch size")
    parser.add_argument(
        "--data", default="final_dataset_with_target.parquet", help="parquet 文件路径"
    )
    parser.add_argument(
        "--raw", action="store_true", help="使用原始 CSV 数据（无自定义指标）作为对照组"
    )
    parser.add_argument(
        "--data-dir", default="data/day", help="原始 CSV 目录（--raw 时有效）"
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="指标 / 模型权重保存目录（默认 results）",
    )
    parser.add_argument(
        "--task",
        default="regress",
        choices=["regress", "classify"],
        help="任务类型：regress=预测连续收益率（默认），classify=预测涨跌",
    )
    args = parser.parse_args()

    # ── 1. 数据 ──────────────────────────────────────────────────
    data_tag = "raw" if args.raw else "parquet"
    data_tag = f"{data_tag}_{args.task}"

    if args.raw:
        from data_raw import StockDataset, load_raw_data

        print(f"=== 原始 CSV 数据（对照组，无自定义指标）| task={args.task} ===")
        X_train, y_train, X_val, y_val, _, _ = load_raw_data(args.data_dir, task=args.task)
    else:
        from data import StockDataset, load_data

        print(f"=== Parquet 数据（含自定义指标）| task={args.task} ===")
        X_train, y_train, X_val, y_val, _, _ = load_data(args.data, task=args.task)

    in_dim = X_train.shape[1]

    def make_loaders():
        tl = DataLoader(
            StockDataset(X_train, y_train),
            batch_size=args.batch,
            shuffle=True,
            num_workers=0,
        )
        vl = DataLoader(
            StockDataset(X_val, y_val),
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
        )
        return tl, vl

    # ── 2. 确定要训练的模型列表 ───────────────────────────────────
    models_to_run = all_model_names if args.model == "all" else [args.model]

    if args.model == "all":
        print(
            f"\n>>> 将依次训练全部 {len(models_to_run)} 个模型: "
            f"{', '.join(models_to_run)}\n"
        )

    # ── 3. 逐个训练 ──────────────────────────────────────────────
    all_results: list[dict] = []

    for model_name in models_to_run:
        # 每个模型重新创建 DataLoader（shuffle 状态独立）
        train_loader, val_loader = make_loaders()
        best_metrics = train_one(
            model_name,
            args,
            train_loader,
            val_loader,
            in_dim,
            data_tag,
        )
        all_results.append({"model": model_name, "metrics": best_metrics})

    # ── 4. 多模型汇总 CSV ─────────────────────────────────────────
    if len(all_results) > 1:
        print(f"\n{'=' * 60}")
        print("所有模型训练完毕，生成汇总报告…")
        save_summary_csv(all_results, data_tag, args.output_dir)

        # 控制台打印汇总表
        print(
            f"\n{'模型':<14} {'AUC-ROC':>8} {'F1':>8} {'ACC':>8} "
            f"{'Precision':>10} {'Recall':>8} {'MCC':>8}"
        )
        print("-" * 68)
        for item in all_results:
            m = item["metrics"]
            print(
                f"{item['model']:<14} "
                f"{m.get('auc_roc', 0):>8.4f} "
                f"{m.get('f1', 0):>8.4f} "
                f"{m.get('accuracy', 0):>8.4f} "
                f"{m.get('precision', 0):>10.4f} "
                f"{m.get('recall', 0):>8.4f} "
                f"{m.get('mcc', 0):>8.4f}"
            )
        print("=" * 68)


if __name__ == "__main__":
    main()
