import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# 从 parquet 直接读取的列
_LOAD_COLS = [
    "date",
    # 数值特征
    "F1", "F2", "F3", "F4", "F5",
    "micro_sentiment_ema5", "trend60", "breadth_mom", "vol20",
    "dispersion", "high20_ratio",
    "ema30_slope_vr", "bias_60_vr", "bias_60",
    "ma90_slope", "ma30_slope", "ema30_slope", "roc_20",
    "ma15_slope", "ema15_slope", "ema15_slope_vr",
    "industry_rank_20d_pct", "industry_rs_20d",
    "board_rank_20d_pct", "board_rs_20d",
    # 分类特征（字符串）— 去掉「所属行业」(91类ordinal噪声) 和原始 close
    "macro_regime_3", "board",
    # 目标
    "label_up_15",
    "y_ret_ma3_15",
]

# 最终送入模型的特征列（顺序固定）
FEATURE_COLS = [
    "F1", "F2", "F3", "F4", "F5",
    "macro_regime_3", "board",
    "month", "weekday",
    "micro_sentiment_ema5", "trend60", "breadth_mom", "vol20",
    "dispersion", "high20_ratio",
    "ema30_slope_vr", "bias_60_vr", "bias_60",
    "ma90_slope", "ma30_slope", "ema30_slope", "roc_20",
    "ma15_slope", "ema15_slope", "ema15_slope_vr",
    "industry_rank_20d_pct", "industry_rs_20d",
    "board_rank_20d_pct", "board_rs_20d",
]
TARGET_COL_CLS  = "label_up_15"
TARGET_COL_REG  = "y_ret_ma3_15"


def load_data(path="final_dataset_with_target.parquet", task: str = "regress"):
    print("Loading parquet...")
    df = pd.read_parquet(path, columns=_LOAD_COLS)
    print(f"Loaded: {df.shape}")

    # ── 日期特征 ────────────────────────────────────────────────
    df["month"]   = df["date"].dt.month.astype("float32")
    df["weekday"] = df["date"].dt.dayofweek.astype("float32")

    # ── 分类编码：NaN → 最大编码+1（独立类别，不混入 0）───────
    for col in ["macro_regime_3", "board"]:
        cat = pd.Categorical(df[col])
        codes = cat.codes.copy()
        codes[codes == -1] = len(cat.categories)   # NaN → 新类别
        df[col] = codes.astype("float32")

    # ── 数值特征：NaN → 列中位数，再 clip inf ───────────────────
    num_cols = [c for c in FEATURE_COLS
                if c not in ("macro_regime_3", "board", "month", "weekday")]
    for col in num_cols:
        if df[col].isna().any():
            median = df[col].median()
            df[col] = df[col].fillna(median)

    X = df[FEATURE_COLS].astype("float32").values
    target_col = TARGET_COL_REG if task == "regress" else TARGET_COL_CLS
    y = df[target_col].astype("float32").values
    del df

    # 过滤目标为 NaN 的行（y_ret_ma3_15 的时序尾部会有 NaN）
    valid = ~np.isnan(y)
    X, y = X[valid], y[valid]

    # 回归任务：裁剪极端收益率（±50%），分类任务无需处理
    if task == "regress":
        y = np.clip(y, -0.5, 0.5)

    # clip 异常值（防止极端值污染标准化）
    X = np.clip(X, -1e6, 1e6)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)  # 兜底

    # ── 时间顺序切分（不能随机打乱）────────────────────────────
    split   = int(len(X) * 0.8)
    X_train = X[:split];  y_train = y[:split]
    X_val   = X[split:];  y_val   = y[split:]
    del X, y

    # ── 标准化（仅用训练集统计量）──────────────────────────────
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std

    # 标准化后再 clip，防止极端时序导致 NaN
    X_train = np.clip(X_train, -10, 10)
    X_val   = np.clip(X_val,   -10, 10)

    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Features: {X_train.shape[1]}")
    return X_train, y_train, X_val, y_val, mean, std


class StockDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
