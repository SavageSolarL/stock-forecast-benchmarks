"""
所有模型统一接口：
    forward(x) 接收 (B, F) 的 float32 tensor，返回 (B,) logit
    通过 get_model(name, in_dim) 按名称实例化
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────── MLP ────────────────────────────────
class MLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x):           # (B, F)
        return self.net(x).squeeze(-1)


# ─────────────────────────── CNN1D ──────────────────────────────
class CNN1D(nn.Module):
    """把 F 个特征当成长度 F 的 1-D 序列（1 个 channel）"""
    def __init__(self, in_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64,  kernel_size=3, padding=1), nn.BatchNorm1d(64),  nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, 256, kernel_size=3, padding=1), nn.BatchNorm1d(256), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),    # (B, 256, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),               # (B, 256)
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):           # (B, F)
        x = x.unsqueeze(1)          # (B, 1, F)
        return self.head(self.conv(x)).squeeze(-1)


# ─────────────────────────── GRU ────────────────────────────────
class GRUModel(nn.Module):
    """把 F 个特征当成长度 F、单变量时间序列"""
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.gru = nn.GRU(1, hidden, num_layers=num_layers,
                          batch_first=True,
                          dropout=0.3 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):           # (B, F)
        x = x.unsqueeze(-1)         # (B, F, 1)
        _, h = self.gru(x)          # h: (num_layers, B, hidden)
        return self.head(h[-1]).squeeze(-1)


# ─────────────────────────── LSTM ───────────────────────────────
class LSTMModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=num_layers,
                            batch_first=True,
                            dropout=0.3 if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x):           # (B, F)
        x = x.unsqueeze(-1)         # (B, F, 1)
        _, (h, _) = self.lstm(x)    # h: (num_layers, B, hidden)
        return self.head(h[-1]).squeeze(-1)


# ─────────────────────────── Transformer ────────────────────────
class TransformerModel(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb    = nn.Embedding(512, d_model)   # 位置编码（可学习）
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=256,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):               # (B, F)
        B, F = x.shape
        x = x.unsqueeze(-1)             # (B, F, 1)
        x = self.input_proj(x)          # (B, F, d_model)
        pos = torch.arange(F, device=x.device)
        x = x + self.pos_emb(pos)       # 加位置编码
        x = self.encoder(x)             # (B, F, d_model)
        x = x.mean(dim=1)               # global avg pool
        return self.head(x).squeeze(-1)


# ─────────────────────────── Informer ───────────────────────────
class _ProbSparseAttention(nn.Module):
    """Informer 的 ProbSparse Self-Attention（真实实现）"""
    def __init__(self, d_model: int, n_heads: int, factor: int = 5):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k     = d_model // n_heads
        self.factor  = factor
        self.q_proj  = nn.Linear(d_model, d_model)
        self.k_proj  = nn.Linear(d_model, d_model)
        self.v_proj  = nn.Linear(d_model, d_model)
        self.out     = nn.Linear(d_model, d_model)

    def forward(self, x):               # (B, L, D)
        B, L, D = x.shape
        H, d = self.n_heads, self.d_k

        Q = self.q_proj(x).view(B, L, H, d).transpose(1, 2)  # (B,H,L,d)
        K = self.k_proj(x).view(B, L, H, d).transpose(1, 2)
        V = self.v_proj(x).view(B, L, H, d).transpose(1, 2)

        # 选 top-u 个查询（按最大注意力分数 - 均值注意力分数衡量重要性）
        u = max(1, min(int(self.factor * math.log(L + 1)), L))
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d)   # (B,H,L,L)
        M      = scores.max(-1).values - scores.mean(-1)                # (B,H,L)
        top_idx = M.topk(u, dim=-1).indices                             # (B,H,u)

        # 只对 top-u queries 做 softmax attention
        Q_top   = Q.gather(2, top_idx.unsqueeze(-1).expand(-1,-1,-1,d))    # (B,H,u,d)
        s_top   = torch.matmul(Q_top, K.transpose(-2,-1)) / math.sqrt(d)  # (B,H,u,L)
        a_top   = torch.softmax(s_top, dim=-1)
        out_top = torch.matmul(a_top, V)                                   # (B,H,u,d)

        # 非 top-u queries 使用 mean(V) 作为懒更新
        out = V.mean(dim=2, keepdim=True).expand(-1,-1,L,-1).clone()  # (B,H,L,d)
        out.scatter_(2, top_idx.unsqueeze(-1).expand(-1,-1,-1,d), out_top)

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out(out)


class _InformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn  = _ProbSparseAttention(d_model, n_heads)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.drop(self.attn(x)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class Informer(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 64, n_heads: int = 4,
                 num_layers: int = 2, d_ff: int = 256, factor: int = 5):
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.pos_emb    = nn.Embedding(512, d_model)
        self.encoder    = nn.Sequential(
            *[_InformerBlock(d_model, n_heads, d_ff) for _ in range(num_layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):               # (B, F)
        B, F = x.shape
        x = x.unsqueeze(-1)             # (B, F, 1)
        x = self.input_proj(x)          # (B, F, d_model)
        pos = torch.arange(F, device=x.device)
        x = x + self.pos_emb(pos)
        x = self.encoder(x)             # (B, F, d_model)
        x = x.mean(dim=1)
        return self.head(x).squeeze(-1)


# ─────────────────────────── 工厂函数 ───────────────────────────
_REGISTRY = {
    "mlp":         MLP,
    "cnn":         CNN1D,
    "gru":         GRUModel,
    "lstm":        LSTMModel,
    "transformer": TransformerModel,
    "informer":    Informer,
}


def get_model(name: str, in_dim: int) -> nn.Module:
    name = name.lower()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(_REGISTRY)}")
    return _REGISTRY[name](in_dim)
