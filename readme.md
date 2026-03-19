# 股票指数预测深度学习项目

基于 PyTorch 的 A 股股票指数预测系统，实现多种神经网络模型对股票收益率进行预测。

## 项目结构

```
stockIndex/
├── run.py              # 主入口，模型训练脚本
├── models.py           # 神经网络模型定义（6种模型）
├── trainer.py          # 训练器封装（含早停、学习率调度）
├── data.py             # Parquet 数据加载器（含特征工程）
├── data_raw.py         # 原始 CSV 数据加载器
├── metrics.py          # 评估指标计算
├── load_data.py        # 数据加载工具（独立测试用）
├── best_mlp.pt         # 已训练的 MLP 模型权重
├── data/               # 原始 CSV 数据目录
│   └── day/            # 日线数据（sh000001.csv 等）
├── results/            # 训练结果目录
│   ├── *_metrics.json  # 各模型指标
│   ├── *_history.csv   # 训练历史
│   └── summary_*.csv   # 多模型汇总
└── final_dataset_with_target.parquet  # 预处理好的特征数据
```

## 环境依赖

```bash
pip install torch pandas numpy tqdm scikit-learn pyarrow
```

## 快速开始

### 基础训练命令

```bash
# 使用 Parquet 数据（实验组，含自定义指标）
python run.py --model mlp
python run.py --model gru --epochs 30 --lr 5e-4
python run.py --model lstm --batch 4096
python run.py --model transformer
python run.py --model informer
python run.py --model cnn

# 训练全部模型
python run.py --model all
```

### 使用原始数据（对照组）

```bash
python run.py --model mlp --raw
python run.py --model all --raw
```

### 任务类型

```bash
# 回归任务（预测连续收益率）
python run.py --model mlp --task regress

# 分类任务（预测涨跌方向）
python run.py --model mlp --task classify
```

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | mlp | 模型名称：mlp/cnn/gru/lstm/transformer/informer/all |
| `--epochs` | 20 | 训练轮数 |
| `--lr` | 1e-3 | 学习率 |
| `--batch` | 8192 | 批大小 |
| `--data` | final_dataset_with_target.parquet | Parquet 文件路径 |
| `--raw` | False | 使用原始 CSV 数据（对照组） |
| `--data-dir` | data/day | 原始 CSV 目录 |
| `--output-dir` | results | 结果保存目录 |
| `--task` | regress | 任务类型：regress（回归）或 classify（分类） |

## 模型说明

| 模型 | 架构 | 特点 |
|------|------|------|
| **MLP** | 512→256→128→1 | 多层感知机，含 BatchNorm 和 Dropout |
| **CNN** | 3层 Conv1D (64→128→256) | 一维卷积，将特征视为序列处理 |
| **GRU** | 2层 GRU (hidden=128) | 门控循环单元 |
| **LSTM** | 2层 LSTM (hidden=128) | 长短期记忆网络 |
| **Transformer** | 2层编码器 (d_model=64, nhead=4) | 自注意力机制，可学习位置编码 |
| **Informer** | 2层 ProbSparse 注意力 | 高效长序列建模 |

## 数据说明

### 实验组（Parquet）
- 包含 27 个特征：基础行情、动量指标、波动率指标、行业相对强弱等
- 分类目标：`label_up_15`（15日后是否上涨）
- 回归目标：`y_ret_ma3_15`（MA3平滑的15日收益率）

### 对照组（Raw CSV）
- 13 个基础特征：open, high, low, close, amount, volume 等
- 特征工程：return_1d, return_5d, hl_ratio, co_ratio, vol_ratio5

### 数据划分
- 训练集：80%（按时间顺序）
- 验证集：20%

## 评估指标

### 分类任务
- **AUC-ROC**：ROC 曲线下面积
- **F1**：精确率与召回率的调和平均
- **Accuracy**：准确率
- **Precision/Recall**：精确率/召回率
- **MCC**：Matthews 相关系数
- **Cohen's Kappa**：一致性系数

### 回归任务
- **MSE**：均方误差
- **RMSE**：均方根误差
- **MAE**：平均绝对误差
- **R²**：决定系数
- **Explained Variance**：解释方差

## 训练配置

- **优化器**：AdamW（weight_decay=1e-4）
- **学习率调度**：余弦退火（CosineAnnealingLR）
- **损失函数**：
  - 回归：HuberLoss（delta=0.05）
  - 分类：BCEWithLogitsLoss
- **梯度裁剪**：最大范数 1.0
- **早停策略**：回归基于 R²，分类基于 AUC-ROC

## 输出文件

训练完成后会在 `results/` 目录生成：

```
results/
├── best_mlp_parquet_regress.pt      # 最优模型权重
├── mlp_parquet_regress_metrics.json # 模型指标
├── mlp_parquet_regress_history.csv  # 训练历史
└── summary_parquet_regress.csv      # 多模型汇总
```
