import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class MLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


if __name__ == "__main__":
    # ── 1. 加载数据（全部放在 __main__ 里，worker 子进程不会重复执行）──
    print("Loading parquet...")
    df = pd.read_parquet(
        "final_dataset_with_target.parquet",
        columns=[
            "F1", "F2", "F3", "F4", "F5",
            "micro_sentiment_ema5", "trend60", "breadth_mom", "vol20",
            "dispersion", "high20_ratio",
            "ema30_slope_vr", "bias_60_vr", "bias_60",
            "ma90_slope", "ma30_slope", "ema30_slope", "roc_20",
            "ma15_slope", "ema15_slope", "ema15_slope_vr",
            "industry_rank_20d_pct", "industry_rs_20d",
            "board_rank_20d_pct", "board_rs_20d",
            "close",
            "macro_regime_3", "所属行业", "board", "date",
            "label_up_15",
        ],
    )
    print(f"Loaded: {df.shape}")

    # ── 2. 特征工程 ──────────────────────────────────────────────
    df["month"]   = df["date"].dt.month.astype("float32")
    df["weekday"] = df["date"].dt.dayofweek.astype("float32")
    for col in ["macro_regime_3", "所属行业", "board"]:
        df[col] = pd.Categorical(df[col]).codes.astype("float32")

    FEATURE_COLS = [
        "F1", "F2", "F3", "F4", "F5",
        "macro_regime_3", "所属行业", "board", "month", "weekday",
        "micro_sentiment_ema5", "trend60", "breadth_mom", "vol20",
        "dispersion", "high20_ratio",
        "ema30_slope_vr", "bias_60_vr", "bias_60",
        "ma90_slope", "ma30_slope", "ema30_slope", "roc_20",
        "ma15_slope", "ema15_slope", "ema15_slope_vr",
        "industry_rank_20d_pct", "industry_rs_20d",
        "board_rank_20d_pct", "board_rs_20d",
        "close",
    ]
    TARGET_COL = "label_up_15"

    X = df[FEATURE_COLS].astype("float32").values
    y = df[TARGET_COL].astype("float32").values
    del df

    # ── 3. 时间顺序切分 ──────────────────────────────────────────
    split = int(len(X) * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    del X, y

    # ── 4. 标准化 ────────────────────────────────────────────────
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std

    # ── 5. DataLoader（数据已在内存，num_workers=0 反而更快）────
    BATCH_SIZE = 8192
    NUM_EPOCHS = 20

    train_loader = DataLoader(StockDataset(X_train, y_train),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    val_loader   = DataLoader(StockDataset(X_val, y_val),
                              batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 6. 训练 ──────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = MLP(len(FEATURE_COLS)).to(device)
    print(f"Device: {device} | Features: {len(FEATURE_COLS)} | "
          f"Train: {len(X_train):,} | Val: {len(X_val):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    criterion = nn.BCEWithLogitsLoss()
    best_val  = float("inf")

    for epoch in range(1, NUM_EPOCHS + 1):
        # Train
        model.train()
        total_loss, n = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Ep{epoch:02d}/{NUM_EPOCHS} train",
                    unit="batch", dynamic_ncols=True)
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1
            pbar.set_postfix(loss=f"{total_loss/n:.4f}")

        # Val
        model.eval()
        val_loss, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in tqdm(val_loader, desc=f"Ep{epoch:02d}/{NUM_EPOCHS} val  ",
                                unit="batch", dynamic_ncols=True, leave=False):
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                val_loss += criterion(model(xb), yb).item()
                n += 1
        val_loss /= n
        scheduler.step()

        flag = " ← best" if val_loss < best_val else ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_model.pt")
        print(f"Ep{epoch:02d} | train={total_loss/len(train_loader):.4f} "
              f"| val={val_loss:.4f}{flag}")
