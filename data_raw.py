"""
原始 CSV 数据加载器（用于与 parquet + 自定义指标 的对比实验）

特征（13 列）：
  open, high, low, close, amount, volume    — 原始行情
  return_1d, return_5d                      — 价格动量
  hl_ratio, co_ratio                        — 日内价格结构
  vol_ratio5                                — 成交量相对强度
  month, weekday                            — 日历特征

目标：label_up_15 = (15 日后收盘价 > 今日收盘价)  逐股单独计算
"""
import glob
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

RAW_FEATURE_COLS = [
    "open", "high", "low", "close", "amount", "volume",
    "return_1d", "return_5d",
    "hl_ratio", "co_ratio",
    "vol_ratio5",
    "month", "weekday",
]
TARGET_COL_CLS = "label_up_15"
TARGET_COL_REG = "y_ret_ma3_15"


def _process_one(fpath: str) -> pd.DataFrame | None:
    """读取单只股票 CSV，计算特征和标签，返回 DataFrame 或 None。"""
    try:
        df = pd.read_csv(fpath, parse_dates=["date"], dtype={
            "open": "float32", "high": "float32", "low": "float32",
            "close": "float32", "amount": "float64", "volume": "float64",
        })
    except Exception:
        return None

    if len(df) < 30:          # 太短跳过
        return None

    df = df.sort_values("date").reset_index(drop=True)

    # ── 特征工程（逐股计算，不跨股）──────────────────────────────
    c = df["close"]
    v = df["volume"]

    df["return_1d"]  = c.pct_change(1).astype("float32")
    df["return_5d"]  = c.pct_change(5).astype("float32")
    df["hl_ratio"]   = ((df["high"] - df["low"]) / c.replace(0, np.nan)).astype("float32")
    df["co_ratio"]   = ((c - df["open"]) / df["open"].replace(0, np.nan)).astype("float32")
    vol_ma5          = v.rolling(5, min_periods=1).mean()
    df["vol_ratio5"] = (v / vol_ma5.replace(0, np.nan)).astype("float32")

    # ── 日历特征 ─────────────────────────────────────────────────
    df["month"]   = df["date"].dt.month.astype("float32")
    df["weekday"] = df["date"].dt.dayofweek.astype("float32")

    # ── 标签（逐股 shift，不跨股）────────────────────────────────
    # 分类目标：15日后涨跌
    df[TARGET_COL_CLS] = (c.shift(-15) > c).astype("float32")
    # 回归目标：MA3平滑的15日后收益率（与parquet对齐）
    future_ma3 = (c.shift(-15) + c.shift(-16) + c.shift(-17)) / 3
    df[TARGET_COL_REG] = ((future_ma3 / c.replace(0, np.nan)) - 1).astype("float32")

    # 丢弃 NaN 行（pct_change 头部 + shift 尾部）
    df = df.dropna(subset=RAW_FEATURE_COLS + [TARGET_COL_CLS, TARGET_COL_REG])
    if len(df) == 0:
        return None

    return df[["date"] + RAW_FEATURE_COLS + [TARGET_COL_CLS, TARGET_COL_REG]]


def load_raw_data(data_dir: str = "data/day", task: str = "regress") -> tuple:
    """
    返回 (X_train, y_train, X_val, y_val, mean, std)，
    接口与 data.load_data() 完全一致。
    """
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    print(f"Found {len(files)} CSV files in '{data_dir}'")

    chunks = []
    for i, fpath in enumerate(files):
        chunk = _process_one(fpath)
        if chunk is not None:
            chunks.append(chunk)
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i + 1}/{len(files)} ...")

    print(f"Loaded {len(chunks)} valid stocks, merging ...")
    df = pd.concat(chunks, ignore_index=True)
    del chunks

    # 全局按日期排序（时序切分的前提）
    df = df.sort_values("date").reset_index(drop=True)
    print(f"Total rows: {len(df):,}")

    X = df[RAW_FEATURE_COLS].astype("float32").values
    target_col = TARGET_COL_REG if task == "regress" else TARGET_COL_CLS
    y = df[target_col].astype("float32").values
    del df

    # 过滤目标为 NaN 的行（y_ret_ma3_15 的时序尾部会有 NaN）
    valid = ~np.isnan(y)
    X, y = X[valid], y[valid]

    # ── 异常值处理 ────────────────────────────────────────────────
    X = np.clip(X, -1e6, 1e6)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    # ── 时间顺序切分（80/20）─────────────────────────────────────
    split   = int(len(X) * 0.8)
    X_train = X[:split];  y_train = y[:split]
    X_val   = X[split:];  y_val   = y[split:]
    del X, y

    # ── 标准化（仅用训练集统计量）────────────────────────────────
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std

    print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Features: {X_train.shape[1]}")
    return X_train, y_train, X_val, y_val, mean, std


# ── 复用同一个 Dataset 类 ──────────────────────────────────────────
class StockDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
