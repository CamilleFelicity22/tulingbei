import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "未检测到 PyTorch。请先安装：pip install torch"
    ) from exc

EPS = 1e-9


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sorted_day_dirs(data_dir: Path) -> List[Path]:
    return sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: int(p.name))


def _get_col(df: pd.DataFrame, names: List[str]) -> pd.Series:
    for name in names:
        if name in df.columns:
            return df[name]
    raise KeyError(f"None of columns found: {names}")


def load_one_day_lob_features(day_dir: Path, n_levels: int = 5) -> pd.DataFrame:
    fp = day_dir / "E.csv"
    if not fp.exists():
        raise FileNotFoundError(f"missing file: {fp}")
    raw = pd.read_csv(fp)

    out = pd.DataFrame({"Day": int(day_dir.name), "Time": raw["Time"]})

    for i in range(1, n_levels + 1):
        out[f"AskPrice{i}"] = raw[f"AskPrice{i}"]
        out[f"AskVolume{i}"] = _get_col(raw, [f"AskVolume{i}", f"AskVolum{i}"])
        out[f"BidPrice{i}"] = raw[f"BidPrice{i}"]
        out[f"BidVolume{i}"] = _get_col(raw, [f"BidVolume{i}", f"BidVolum{i}"])

    out["mid_price"] = (out["AskPrice1"] + out["BidPrice1"]) / 2.0
    return out


def make_deeplob_labels(mid_price: np.ndarray, horizon: int, alpha: float) -> Tuple[np.ndarray, np.ndarray]:
    s = pd.Series(mid_price.astype(float))
    m_minus = s.rolling(window=horizon + 1, min_periods=horizon + 1).mean()
    m_plus = pd.concat([s.shift(-i) for i in range(1, horizon + 1)], axis=1).mean(axis=1)
    l_t = (m_plus - m_minus) / (m_minus + EPS)

    y = np.full(len(s), -1, dtype=np.int64)
    y[l_t > alpha] = 2  # up
    y[l_t < -alpha] = 0  # down
    y[(l_t >= -alpha) & (l_t <= alpha)] = 1  # stationary

    valid = (~m_minus.isna()) & (~m_plus.isna())
    return y, valid.to_numpy()


@dataclass
class SequenceBundle:
    x: np.ndarray
    y: np.ndarray
    day: np.ndarray
    time: np.ndarray
    mid: np.ndarray
    feature_names: List[str]


def build_sequence_dataset(
    data_dir: Path,
    seq_len: int = 100,
    horizon: int = 20,
    alpha: float = 0.0002,
    n_levels: int = 5,
    sample_stride: int = 1,
) -> SequenceBundle:
    day_dirs = _sorted_day_dirs(data_dir)
    if not day_dirs:
        raise ValueError(f"no day dirs found under {data_dir}")

    feature_names: List[str] = []
    for i in range(1, n_levels + 1):
        feature_names.extend([f"AskPrice{i}", f"AskVolume{i}", f"BidPrice{i}", f"BidVolume{i}"])

    x_list: List[np.ndarray] = []
    y_list: List[int] = []
    day_list: List[int] = []
    time_list: List[int] = []
    mid_list: List[float] = []

    for day_dir in day_dirs:
        df = load_one_day_lob_features(day_dir, n_levels=n_levels)
        y_raw, valid = make_deeplob_labels(df["mid_price"].to_numpy(), horizon=horizon, alpha=alpha)
        feats = df[feature_names].astype(float).to_numpy()
        times = df["Time"].to_numpy()
        mids = df["mid_price"].to_numpy()
        day_id = int(day_dir.name)

        for t in range(seq_len - 1, len(df), sample_stride):
            if not valid[t]:
                continue
            x_win = feats[t - seq_len + 1 : t + 1]
            if np.any(~np.isfinite(x_win)):
                continue
            x_list.append(x_win.astype(np.float32))
            y_list.append(int(y_raw[t]))
            day_list.append(day_id)
            time_list.append(int(times[t]))
            mid_list.append(float(mids[t]))

    if not x_list:
        raise ValueError("No valid sequences generated. Check horizon/alpha/seq_len.")

    return SequenceBundle(
        x=np.stack(x_list, axis=0),
        y=np.asarray(y_list, dtype=np.int64),
        day=np.asarray(day_list, dtype=np.int64),
        time=np.asarray(time_list, dtype=np.int64),
        mid=np.asarray(mid_list, dtype=np.float32),
        feature_names=feature_names,
    )


def split_by_day(day_arr: np.ndarray, train_ratio: float = 0.7, val_ratio: float = 0.15) -> Dict[str, np.ndarray]:
    uniq_days = np.array(sorted(np.unique(day_arr)))
    n_days = len(uniq_days)
    n_train = max(1, int(n_days * train_ratio))
    n_val = max(1, int(n_days * val_ratio))
    n_train = min(n_train, n_days - 2) if n_days >= 3 else max(1, n_days - 1)
    n_val = min(n_val, n_days - n_train - 1) if n_days - n_train >= 2 else 0

    train_days = set(uniq_days[:n_train].tolist())
    val_days = set(uniq_days[n_train : n_train + n_val].tolist())
    test_days = set(uniq_days[n_train + n_val :].tolist())

    return {
        "train": np.array([d in train_days for d in day_arr]),
        "val": np.array([d in val_days for d in day_arr]),
        "test": np.array([d in test_days for d in day_arr]),
    }


def zscore_by_train(
    x: np.ndarray, train_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_mask].mean(axis=(0, 1), keepdims=True)
    std = x[train_mask].std(axis=(0, 1), keepdims=True)
    std = np.where(std < EPS, 1.0, std)
    x_norm = (x - mean) / std
    return x_norm.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


class LOBSequenceDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


class Inception1DTime(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        bch = out_ch // 3
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, bch, kernel_size=(1, 1), padding=0),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(bch, bch, kernel_size=(3, 1), padding=(1, 0)),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, bch, kernel_size=(1, 1), padding=0),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(bch, bch, kernel_size=(5, 1), padding=(2, 0)),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=(3, 1), stride=1, padding=(1, 0)),
            nn.Conv2d(in_ch, out_ch - 2 * bch, kernel_size=(1, 1), padding=0),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)


class DeepLOBCNN(nn.Module):
    def __init__(self, n_levels: int = 5, n_classes: int = 3):
        super().__init__()
        feature_width = 4 * n_levels
        if feature_width % 4 != 0:
            raise ValueError("feature width must be divisible by 4")

        self.conv_level_1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.conv_level_2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=(1, 2), stride=(1, 2)),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.conv_merge_levels = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(1, n_levels), stride=(1, 1)),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.inception = Inception1DTime(32, 48)
        self.head = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=(1, 1)),
            nn.LeakyReLU(0.01, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]
        x = x.unsqueeze(1)  # [B, 1, T, F]
        x = self.conv_level_1(x)
        x = self.conv_level_2(x)
        x = self.conv_merge_levels(x)
        x = self.inception(x)
        x = self.head(x).squeeze(-1).squeeze(-1)
        return self.classifier(x)


@dataclass
class EvalOutput:
    loss: float
    acc: float
    f1_macro: float
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
) -> EvalOutput:
    model.eval()
    losses: List[float] = []
    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    y_prob: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            losses.append(float(loss.item()))
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = np.argmax(prob, axis=1)
            y_true.append(yb.cpu().numpy())
            y_pred.append(pred)
            y_prob.append(prob)

    y_true_a = np.concatenate(y_true)
    y_pred_a = np.concatenate(y_pred)
    y_prob_a = np.concatenate(y_prob)
    return EvalOutput(
        loss=float(np.mean(losses)),
        acc=float(accuracy_score(y_true_a, y_pred_a)),
        f1_macro=float(f1_score(y_true_a, y_pred_a, average="macro")),
        y_true=y_true_a,
        y_pred=y_pred_a,
        y_prob=y_prob_a,
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 30,
    patience: int = 6,
) -> nn.Module:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_state = None
    best_val_f1 = -1.0
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_out = evaluate(model, val_loader, device, criterion)
        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={np.mean(train_losses):.5f} "
            f"val_loss={val_out.loss:.5f} "
            f"val_acc={val_out.acc:.4f} "
            f"val_f1={val_out.f1_macro:.4f}"
        )

        if val_out.f1_macro > best_val_f1:
            best_val_f1 = val_out.f1_macro
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch={epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def _class_to_signal(cls: np.ndarray) -> np.ndarray:
    # class: 0=down, 1=stationary, 2=up
    out = np.zeros_like(cls, dtype=np.int64)
    out[cls == 0] = -1
    out[cls == 2] = 1
    return out


def simulate_deeplob_strategy(pred_df: pd.DataFrame, lot: float = 1.0) -> Tuple[float, pd.DataFrame]:
    rows = pred_df.sort_values(["Day", "Time"]).copy()
    rows["signal"] = _class_to_signal(rows["pred"].to_numpy())

    all_day_pnl = []
    total_pnl = 0.0

    for day, g in rows.groupby("Day", sort=True):
        pos = 0  # -1 short, 0 flat, 1 long
        entry = 0.0
        pnl = 0.0

        for _, r in g.iterrows():
            s = int(r["signal"])
            px = float(r["mid_price"])

            if s == 1:
                if pos == -1:
                    pnl += (entry - px) * lot
                    pos = 0
                if pos == 0:
                    pos = 1
                    entry = px
            elif s == -1:
                if pos == 1:
                    pnl += (px - entry) * lot
                    pos = 0
                if pos == 0:
                    pos = -1
                    entry = px

        # close EOD
        if len(g):
            last_px = float(g["mid_price"].iloc[-1])
            if pos == 1:
                pnl += (last_px - entry) * lot
            elif pos == -1:
                pnl += (entry - last_px) * lot

        total_pnl += pnl
        all_day_pnl.append({"Day": int(day), "pnl_mid_mid": pnl})

    return total_pnl, pd.DataFrame(all_day_pnl)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepLOB-inspired CNN implementation for E-stock LOB data.")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to day folders.")
    parser.add_argument("--output_dir", type=str, default="output_deeplob", help="Output directory.")
    parser.add_argument("--seq_len", type=int, default=100, help="Sequence length (paper default 100).")
    parser.add_argument("--horizon", type=int, default=20, help="Label horizon k.")
    parser.add_argument("--alpha", type=float, default=2e-4, help="Label threshold alpha.")
    parser.add_argument("--n_levels", type=int, default=5, help="LOB levels to use.")
    parser.add_argument("--sample_stride", type=int, default=1, help="Sampling stride in each day.")
    parser.add_argument("--batch_size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--epochs", type=int, default=25, help="Max training epochs.")
    parser.add_argument("--patience", type=int, default=6, help="Early stop patience.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Adam weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Train device.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_sequence_dataset(
        data_dir=data_dir,
        seq_len=args.seq_len,
        horizon=args.horizon,
        alpha=args.alpha,
        n_levels=args.n_levels,
        sample_stride=args.sample_stride,
    )
    split = split_by_day(bundle.day)
    x_norm, norm_mean, norm_std = zscore_by_train(bundle.x, split["train"])

    x_train, y_train = x_norm[split["train"]], bundle.y[split["train"]]
    x_val, y_val = x_norm[split["val"]], bundle.y[split["val"]]
    x_test, y_test = x_norm[split["test"]], bundle.y[split["test"]]

    if len(x_val) == 0:
        raise ValueError("验证集为空，请检查按天切分设置。")
    if len(x_test) == 0:
        raise ValueError("测试集为空，请检查按天切分设置。")

    train_loader = DataLoader(LOBSequenceDataset(x_train, y_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(LOBSequenceDataset(x_val, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(LOBSequenceDataset(x_test, y_test), batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = DeepLOBCNN(n_levels=args.n_levels).to(device)
    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_epochs=args.epochs,
        patience=args.patience,
    )

    criterion = nn.CrossEntropyLoss()
    train_eval = evaluate(model, train_loader, device, criterion)
    val_eval = evaluate(model, val_loader, device, criterion)
    test_eval = evaluate(model, test_loader, device, criterion)

    test_mask = split["test"]
    pred_df = pd.DataFrame(
        {
            "Day": bundle.day[test_mask],
            "Time": bundle.time[test_mask],
            "mid_price": bundle.mid[test_mask],
            "label": test_eval.y_true,
            "pred": test_eval.y_pred,
            "prob_down": test_eval.y_prob[:, 0],
            "prob_stationary": test_eval.y_prob[:, 1],
            "prob_up": test_eval.y_prob[:, 2],
        }
    ).sort_values(["Day", "Time"])
    pred_df.to_csv(output_dir / "deeplob_test_predictions.csv", index=False)

    total_pnl, day_pnl_df = simulate_deeplob_strategy(pred_df)
    day_pnl_df.to_csv(output_dir / "deeplob_strategy_daily_pnl.csv", index=False)

    summary = {
        "config": vars(args),
        "dataset": {
            "samples": int(len(bundle.y)),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "feature_count_per_timestep": int(bundle.x.shape[2]),
            "seq_len": int(bundle.x.shape[1]),
        },
        "metrics": {
            "train_acc": train_eval.acc,
            "train_f1_macro": train_eval.f1_macro,
            "val_acc": val_eval.acc,
            "val_f1_macro": val_eval.f1_macro,
            "test_acc": test_eval.acc,
            "test_f1_macro": test_eval.f1_macro,
        },
        "strategy": {
            "total_mid_mid_pnl": float(total_pnl),
            "daily_mean_pnl": float(day_pnl_df["pnl_mid_mid"].mean()) if len(day_pnl_df) else 0.0,
            "daily_std_pnl": float(day_pnl_df["pnl_mid_mid"].std()) if len(day_pnl_df) > 1 else 0.0,
        },
    }
    with open(output_dir / "deeplob_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "norm_mean": norm_mean,
            "norm_std": norm_std,
            "feature_names": bundle.feature_names,
            "seq_len": args.seq_len,
            "n_levels": args.n_levels,
        },
        output_dir / "deeplob_cnn_model.pt",
    )

    print("===== DeepLOB CNN Done =====")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

