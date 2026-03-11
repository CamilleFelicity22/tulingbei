# DeepLOB-CNN 策略实现说明

这个文档对应脚本：`deeplob_cnn.py`。  
目标是参考 `DeepLOB.pdf` 的思路，在你当前数据上实现一个可训练、可评估、可回测的 CNN 策略版本。

## 1. 实现内容（对应论文要点）

- **输入结构**：每个样本使用最近 `seq_len=100` 条 LOB 状态（可改），每个时间点使用 E 股票 5 档盘口共 `20` 个原始特征：  
  `AskPrice1..5, AskVolume1..5, BidPrice1..5, BidVolume1..5`
- **标签构造**：使用论文中的平滑标签思想（Section III-C，公式(4)）：
  - `m_minus(t)`：过去窗口均值（含当前）
  - `m_plus(t)`：未来窗口均值
  - `l_t=(m_plus-m_minus)/m_minus`
  - `l_t > alpha` 记为 `up(2)`，`l_t < -alpha` 记为 `down(0)`，其他为 `stationary(1)`
- **模型结构（CNN）**：
  - 两层 `(1x2, stride=1x2)` 卷积，先聚合价量对，再聚合买卖侧
  - 一层 `(1xn_levels)` 卷积，跨档位融合
  - 一个 Inception 风格时间卷积块（`3x1`、`5x1`、maxpool 分支）
  - 全局池化 + 全连接输出三分类概率
- **训练方式**：
  - 按天切分 train/val/test（默认 70%/15%/15%）
  - 仅用训练集统计量做 z-score 归一化
  - 损失函数：交叉熵，优化器：Adam，支持 early stopping
- **策略回测（简化版）**：
  - 预测映射：`down=-1`、`stationary=0`、`up=1`
  - 信号翻转时平仓并反向开仓
  - 每日收盘强平（不留隔夜）
  - 价格使用 `mid_price`，输出日度与总收益（mid-mid，不含费用）

## 2. 运行方式

先安装依赖（当前环境默认没有深度学习库）：

```bash
pip install torch
```

训练与回测示例：

```bash
python deeplob_cnn.py \
  --data_dir data \
  --output_dir output_deeplob \
  --seq_len 100 \
  --horizon 20 \
  --alpha 0.0002 \
  --epochs 25 \
  --batch_size 256 \
  --device cpu
```

如有 GPU：

```bash
python deeplob_cnn.py --device cuda
```

## 3. 输出文件

在 `output_deeplob/` 下生成：

- `deeplob_summary.json`：样本规模、分类指标、策略收益摘要
- `deeplob_test_predictions.csv`：测试集预测明细（含概率）
- `deeplob_strategy_daily_pnl.csv`：按天收益
- `deeplob_cnn_model.pt`：模型权重 + 归一化参数 + 特征定义

## 4. 与原论文的差异（你当前数据适配）

- 论文是 CNN + Inception + LSTM；这里按你的需求实现了 **CNN 主体版本**（不含 LSTM）。
- 论文常用 10 档（40 维）输入；你当前 `E.csv` 是 5 档（20 维），脚本已适配。
- 交易模拟保留了论文“信号驱动 + 日内平仓”的思路，但仍是简化版，不含手续费/冲击成本/滑点建模。

## 5. 建议的下一步

- 若你想更贴近论文，可在当前 `DeepLOBCNN` 后增加 `LSTM(64)` 层。
- 可扩展为多股票联合训练（A/B/C/D/E），提升“泛化到新标的”的能力。
- 回测侧建议加入点差成本、成交延迟、持仓上限与风险约束。

