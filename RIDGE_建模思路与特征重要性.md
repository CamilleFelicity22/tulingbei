
## 1) Ridge 模型整体思路

### 1.1 入口与训练流程（`main.py`）
- 通过 `--model ridge` 选择 Ridge 后端。
- 调用 `build_dataset()` 构建全量特征数据。
- 调用 `cross_validate_by_day()` 做按天留一验证（Day-wise CV）。
- 调用 `train_final_model()` 在全训练样本上训练最终模型。
- 调用 `predict_with_model()` 生成全量预测并通过 `save_outputs()` 输出结果文件。

### 1.2 特征工程（`utils.py`）
- **单股票特征**：对 A/B/C/D/E 各自构建盘口与成交特征（如 `spread`、`imbalance_l1`、`trade_imbalance`、`ret_1tick/3tick/10tick`、滚动均值/波动率等）。
- **跨股票(板块)特征**：将 A-D 聚合得到 `board_peer_ret_mean/std`、`board_peer_trade_imb_mean`、`E_vs_board_*`、`board_sync_factor` 等。
- **时段特征**：基于 A 股连续交易时段构建 `tod_*`、`tod_cn_*`、`cn_trading_minute`、`session_bucket`。

### 1.3 Ridge 训练细节（`make_model`）
- 对每个特征做 **1%~99% 分位裁剪**（降低极端值影响）。
- 用训练集统计量做 **缺失值填充**（均值）与 **标准化**（z-score）。
- 标签先做中心化，再解线性方程：
  - \((X^T X + \alpha I)\beta = X^T y\)
- `alpha` 在不同流里不同（E 流更强正则，板块流略弱），用于抑制共线性和过拟合。

### 1.4 双流 + 分时段 + 融合
- **双流**：
  - E 流：`e_feature_cols`（以 E 自身微观结构和时间特征为主）。
  - Board 流：`board_feature_cols`（A-D 与相对 E 的板块关系特征）。
- **分时段模型**：
  - 除全时段模型外，还会尝试对 `session_bucket` 的开盘/尾盘训练专门模型。
  - 若分时段 OOF IC 相比全时段提升超过阈值（0.01），才启用该流的分时段替换。
- **融合（Blend）**：
  - 按时间桶学习权重 `lambda`（网格 0~0.6）。
  - 仅在 E 流与 Board 流预测同号时叠加 Board 信号（确认门控）。
  - 只有混合后 IC 明显优于 E 流时才启用融合。

## 2) 本次运行效果（来自终端）

你提供的终端结果如下：
- Mean IC (E-only): `0.195256`
- Mean IC (Board-only): `0.034740`
- Mean IC (Blended): `0.195292`
- Blend IC uplift over best single stream: `0.000036`
- Outputs saved to: `output/`

解读：
- E 流是主要有效信号来源。
- Board 流单独效果较弱。
- 融合的平均提升非常小（接近 0），说明当前数据下 Board 增益有限。

## 3) Feature Importance（Ridge）

说明：Ridge 没有树模型那种 gain importance，这里采用 **标准化后系数绝对值** 作为重要性；并按实际预测逻辑（是否启用分时段）计算有效权重。

本次最终模型状态（在全训练集重训后）：
- `use_session_e = True`
- `use_session_b = False`
- `use_blend = False`
- `blend_weight = [0.0, 0.0, 0.0]`

因此当前最终预测本质上主要由 **E 流 Ridge** 决定，Board 流不进入最终输出（尽管在 CV 中曾有极小提升）。

### 3.1 E 流 Top 15（按有效 |coef|）
1. `E_imbalance_l1` : 0.2991  
2. `E_mid` : 0.2890  
3. `E_imb_z_120` : 0.2877  
4. `tod_cos` : 0.1324  
5. `tod_cn_cos` : 0.1324  
6. `E_spread_mean_120` : 0.1240  
7. `E_ret_mean_60` : 0.1195  
8. `E_ret_mean_120` : 0.1187  
9. `tod_cn_sin` : 0.1120  
10. `tod_sin` : 0.1120  
11. `E_depth_imbalance` : 0.1024  
12. `E_trade_imb_mean_60` : 0.0982  
13. `E_order_imbalance` : 0.0844  
14. `E_trade_imb_mean_120` : 0.0757  
15. `E_vs_board_ret_z_120` : 0.0729  

### 3.2 Board 流 Top 15（按 |coef|，仅供参考）
1. `C_spread_mean_120` : 2.9670  
2. `E_vs_board_spread` : 2.2425  
3. `C_spread_mean_60` : 1.5045  
4. `C_imb_x_spread` : 1.0103  
5. `C_micro_gap` : 1.0103  
6. `C_spread` : 0.5526  
7. `D_mid` : 0.5172  
8. `board_peer_spread_mean` : 0.4815  
9. `C_spread_mean_20` : 0.4369  
10. `A_mid` : 0.4250  
11. `D_ret_std_120` : 0.2498  
12. `B_ret_mean_120` : 0.2332  
13. `B_ret_std_120` : 0.2173  
14. `D_imbalance_l1` : 0.2043  
15. `C_ret_1tick` : 0.1992  

备注：
- E 流与 Board 流分别独立标准化、独立拟合，系数量级不建议跨流直接比较绝对大小。
- 若要更稳健地比较“全局特征贡献”，建议补充：置换重要性（Permutation Importance）或按日滚动稳定性分析。
