import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb
except Exception:
    lgb = None

EPS = 1e-9
STOCKS = ["A", "B", "C", "D", "E"]
BLEND_BINS = [0.0, 0.2, 0.8, 1.0 + 1e-6]
SESSION_IDS = [0, 2]


@dataclass
class DatasetBundle:
    data: pd.DataFrame
    feature_cols: List[str]
    e_feature_cols: List[str]
    board_feature_cols: List[str]
    target_col: str


@dataclass
class RidgeModel:
    feature_cols: List[str]
    q_low: np.ndarray
    q_high: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        x_mat = x[self.feature_cols].astype(float).to_numpy()
        x_clip = np.clip(x_mat, self.q_low, self.q_high)
        x_filled = np.where(np.isnan(x_clip), self.feature_mean, x_clip)
        x_scaled = (x_filled - self.feature_mean) / self.feature_std
        return x_scaled @ self.coef + self.intercept


@dataclass
class DualEnsembleModel:
    e_model_all: RidgeModel
    e_model_by_session: Dict[int, RidgeModel]
    board_model_all: RidgeModel
    board_model_by_session: Dict[int, RidgeModel]
    use_session_e: bool
    use_session_b: bool
    blend_weight: np.ndarray
    use_blend: bool

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        pred_e = _predict_stream_session_models(
            x,
            self.e_model_all,
            self.e_model_by_session,
            "session_bucket",
            use_session=self.use_session_e,
        )
        if not self.use_blend:
            return pred_e
        pred_b = _predict_stream_session_models(
            x,
            self.board_model_all,
            self.board_model_by_session,
            "session_bucket",
            use_session=self.use_session_b,
        )
        tod = x["tod_cn_norm"].to_numpy()
        bucket = np.digitize(tod, bins=BLEND_BINS[1:-1], right=False)

        out = np.zeros(len(x), dtype=float)
        for b in (0, 1, 2):
            idx = bucket == b
            if not np.any(idx):
                continue
            lam = self.blend_weight[b]
            confirm = np.sign(pred_e[idx]) == np.sign(pred_b[idx])
            out[idx] = pred_e[idx] + lam * np.where(confirm, pred_b[idx], 0.0)
        return out


@dataclass
class LGBMEnsembleModel:
    e_model: Any
    board_model: Any
    e_feature_cols: List[str]
    board_feature_cols: List[str]
    blend_weight: np.ndarray
    use_blend: bool

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        pred_e = self.e_model.predict(x[self.e_feature_cols])
        if not self.use_blend:
            return pred_e
        pred_b = self.board_model.predict(x[self.board_feature_cols])
        return _predict_blender(pred_e, pred_b, x["tod_cn_norm"].to_numpy(), self.blend_weight)


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    denom = b.astype(float).where(b.abs() > EPS, np.nan)
    out = a.astype(float) / denom
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.fillna(0.0)


def _bounded_tanh(x: pd.Series, scale: float = 1.0) -> pd.Series:
    scale = max(float(scale), EPS)
    return pd.Series(np.tanh(x.astype(float) / scale), index=x.index)


def _safe_pct_change(series: pd.Series, periods: int = 1, scale: float = 0.02) -> pd.Series:
    prev = series.shift(periods)
    raw_ret = _safe_div(series - prev, prev)
    return _bounded_tanh(raw_ret, scale=scale)


def _pearson_ic(y_true: pd.Series, y_pred: pd.Series) -> float:
    valid = (~y_true.isna()) & (~y_pred.isna())
    if valid.sum() < 2:
        return np.nan
    y_t = y_true[valid]
    y_p = y_pred[valid]
    if y_t.std() < EPS or y_p.std() < EPS:
        return np.nan
    return float(np.corrcoef(y_t, y_p)[0, 1])


def _time_to_seconds(time_series: pd.Series) -> pd.Series:
    # Time format is HHMMSSmmm (some rows may miss leading zero).
    s = time_series.astype(np.int64).astype(str).str.zfill(9)
    hh = s.str.slice(0, 2).astype(int)
    mm = s.str.slice(2, 4).astype(int)
    ss = s.str.slice(4, 6).astype(int)
    mmm = s.str.slice(6, 9).astype(int)
    return hh * 3600 + mm * 60 + ss + mmm / 1000.0


def _rolling_zscore(series: pd.Series, win: int) -> pd.Series:
    mean = series.rolling(win, min_periods=5).mean()
    std = series.rolling(win, min_periods=5).std()
    z = (series - mean) / (std + EPS)
    return z.clip(-8.0, 8.0)


def _robust_zscore_by_group(values: pd.Series, groups: pd.Series, clip: float = 5.0) -> pd.Series:
    out = pd.Series(index=values.index, dtype=float)
    for g in sorted(groups.dropna().unique()):
        idx = groups == g
        v = values.loc[idx].astype(float)
        med = float(np.nanmedian(v))
        mad = float(np.nanmedian(np.abs(v - med)))
        scale = 1.4826 * mad + EPS
        z = (v - med) / scale
        out.loc[idx] = z.clip(-clip, clip)
    return out


def _engineer_one_stock(df: pd.DataFrame, stock: str) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("Time").reset_index(drop=True)

    bid_volume_5 = df["BidVolum5"] if "BidVolum5" in df.columns else df["BidVolume5"]
    ask_volume_5 = df["AskVolum5"] if "AskVolum5" in df.columns else df["AskVolume5"]

    bid_depth = (
        df["BidVolume1"] + df["BidVolume2"] + df["BidVolume3"] + df["BidVolume4"] + bid_volume_5
    )
    ask_depth = (
        df["AskVolume1"] + df["AskVolume2"] + df["AskVolume3"] + df["AskVolume4"] + ask_volume_5
    )

    mid = (df["BidPrice1"] + df["AskPrice1"]) / 2.0
    micro = _safe_div(
        df["AskPrice1"] * df["BidVolume1"] + df["BidPrice1"] * df["AskVolume1"],
        df["BidVolume1"] + df["AskVolume1"],
    )

    out = pd.DataFrame({"Time": df["Time"]})
    out[f"{stock}_mid"] = mid
    out[f"{stock}_last_price"] = df["LastPrice"]
    spread_raw = _safe_div(df["AskPrice1"] - df["BidPrice1"], mid)
    out[f"{stock}_spread"] = _bounded_tanh(spread_raw, scale=0.01)
    out[f"{stock}_imbalance_l1"] = _safe_div(df["BidVolume1"] - df["AskVolume1"], df["BidVolume1"] + df["AskVolume1"])
    out[f"{stock}_depth_imbalance"] = _safe_div(bid_depth - ask_depth, bid_depth + ask_depth)
    out[f"{stock}_order_imbalance"] = _safe_div(
        df["OrderBuyVolume"] - df["OrderSellVolume"], df["OrderBuyVolume"] + df["OrderSellVolume"]
    )
    out[f"{stock}_trade_imbalance"] = _safe_div(
        df["TradeBuyVolume"] - df["TradeSellVolume"], df["TradeBuyVolume"] + df["TradeSellVolume"]
    )
    out[f"{stock}_turnover_imbalance"] = _safe_div(
        df["TradeBuyAmount"] - df["TradeSellAmount"], df["TradeBuyAmount"] + df["TradeSellAmount"]
    )
    micro_gap_raw = _safe_div(micro - mid, mid)
    out[f"{stock}_micro_gap"] = _bounded_tanh(micro_gap_raw, scale=0.01)
    trade_intensity_raw = _safe_div(df["TradeBuyVolume"] + df["TradeSellVolume"], bid_depth + ask_depth)
    out[f"{stock}_trade_intensity"] = _bounded_tanh(trade_intensity_raw, scale=1.0)
    out[f"{stock}_ret_1tick"] = _safe_pct_change(df["LastPrice"], periods=1, scale=0.02)
    out[f"{stock}_ret_3tick"] = _safe_pct_change(df["LastPrice"], periods=3, scale=0.03)
    out[f"{stock}_ret_10tick"] = _safe_pct_change(df["LastPrice"], periods=10, scale=0.05)

    for win in (20, 60, 120):
        out[f"{stock}_ret_mean_{win}"] = out[f"{stock}_ret_1tick"].rolling(win, min_periods=3).mean()
        out[f"{stock}_ret_std_{win}"] = out[f"{stock}_ret_1tick"].rolling(win, min_periods=3).std()
        out[f"{stock}_spread_mean_{win}"] = out[f"{stock}_spread"].rolling(win, min_periods=3).mean()
        out[f"{stock}_trade_imb_mean_{win}"] = out[f"{stock}_trade_imbalance"].rolling(win, min_periods=3).mean()
        out[f"{stock}_imb_z_{win}"] = _rolling_zscore(out[f"{stock}_imbalance_l1"], win)

    out[f"{stock}_abs_ret_1tick"] = out[f"{stock}_ret_1tick"].abs()
    out[f"{stock}_imb_x_spread"] = out[f"{stock}_imbalance_l1"] * out[f"{stock}_spread"]

    return out


def _add_intraday_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sec = _time_to_seconds(out["Time"])

    # China A-share continuous sessions: 09:30-11:30 and 13:00-15:00.
    m_open = 9 * 3600 + 30 * 60
    m_close = 11 * 3600 + 30 * 60
    a_open = 13 * 3600
    a_close = 15 * 3600

    trading_minute = np.where(
        sec <= m_close,
        (sec - m_open) / 60.0,
        120.0 + (sec - a_open) / 60.0,
    )
    trading_minute = np.clip(trading_minute, 0.0, 240.0)
    cn_norm = trading_minute / 240.0

    # Keep legacy naming for compatibility; use China-session normalized time.
    out["tod_norm"] = cn_norm
    out["tod_sin"] = np.sin(2 * np.pi * cn_norm)
    out["tod_cos"] = np.cos(2 * np.pi * cn_norm)
    out["tod_cn_norm"] = cn_norm
    out["tod_cn_sin"] = np.sin(2 * np.pi * cn_norm)
    out["tod_cn_cos"] = np.cos(2 * np.pi * cn_norm)
    out["cn_trading_minute"] = trading_minute

    # 0=open (first 40m), 1=mid, 2=close (last 40m), based on China sessions.
    session_bucket = np.where(trading_minute < 40.0, 0, np.where(trading_minute < 200.0, 1, 2))
    out["session_bucket"] = session_bucket.astype(int)

    return out


def build_day_features(day_dir: Path) -> pd.DataFrame:
    day_frames: Dict[str, pd.DataFrame] = {}
    e_target: Optional[pd.Series] = None

    for stock in STOCKS:
        fp = day_dir / f"{stock}.csv"
        if not fp.exists():
            raise FileNotFoundError(f"Missing file: {fp}")
        raw = pd.read_csv(fp)
        if stock == "E" and "Return5min" in raw.columns:
            e_target = raw["Return5min"].copy()
        day_frames[stock] = _engineer_one_stock(raw, stock)

    merged = day_frames["E"].copy()
    for stock in ["A", "B", "C", "D"]:
        merged = merged.merge(day_frames[stock], on="Time", how="inner")

    peer_ret_cols = [f"{s}_ret_1tick" for s in ["A", "B", "C", "D"]]
    peer_trade_cols = [f"{s}_trade_imbalance" for s in ["A", "B", "C", "D"]]
    peer_spread_cols = [f"{s}_spread" for s in ["A", "B", "C", "D"]]

    merged["board_peer_ret_mean"] = merged[peer_ret_cols].mean(axis=1)
    merged["board_peer_ret_std"] = merged[peer_ret_cols].std(axis=1)
    merged["board_peer_ret_abs_mean"] = merged[peer_ret_cols].abs().mean(axis=1)
    merged["board_peer_trade_imb_mean"] = merged[peer_trade_cols].mean(axis=1)
    merged["board_peer_spread_mean"] = merged[peer_spread_cols].mean(axis=1)
    merged["board_peer_trade_imb_std"] = merged[peer_trade_cols].std(axis=1)
    merged["E_vs_board_ret"] = merged["E_ret_1tick"] - merged["board_peer_ret_mean"]
    merged["E_vs_board_trade_imb"] = merged["E_trade_imbalance"] - merged["board_peer_trade_imb_mean"]
    merged["E_vs_board_spread"] = merged["E_spread"] - merged["board_peer_spread_mean"]
    merged["board_sync_factor"] = merged["board_peer_ret_mean"] * merged["board_peer_trade_imb_mean"]
    merged["e_board_interact"] = merged["E_ret_1tick"] * merged["board_peer_ret_mean"]

    for win in (20, 60, 120):
        merged[f"board_ret_mean_{win}"] = merged["board_peer_ret_mean"].rolling(win, min_periods=5).mean()
        merged[f"board_ret_std_{win}"] = merged["board_peer_ret_mean"].rolling(win, min_periods=5).std()
        merged[f"E_vs_board_ret_z_{win}"] = _rolling_zscore(merged["E_vs_board_ret"], win)

    merged = _add_intraday_time_features(merged)
    merged["Day"] = int(day_dir.name)

    if e_target is not None:
        merged = merged.merge(
            pd.DataFrame({"Time": day_frames["E"]["Time"], "target_return_5min": e_target}),
            on="Time",
            how="left",
        )
    else:
        merged["target_return_5min"] = np.nan

    merged = merged.replace([np.inf, -np.inf], np.nan)
    return merged


def build_dataset(data_dir: Path) -> DatasetBundle:
    day_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()], key=lambda p: int(p.name))
    if not day_dirs:
        raise ValueError(f"No day folders found under {data_dir}")

    all_days = [build_day_features(p) for p in day_dirs]
    full = pd.concat(all_days, axis=0, ignore_index=True)

    protected_cols = {"Day", "Time", "target_return_5min"}
    feature_cols = [c for c in full.columns if c not in protected_cols]

    e_feature_cols = [
        c
        for c in feature_cols
        if c.startswith("E_")
        or c.startswith("tod_")
        or c in {"e_board_interact", "cn_trading_minute", "session_bucket"}
    ]
    board_feature_cols = [
        c
        for c in feature_cols
        if c.startswith(("A_", "B_", "C_", "D_", "board_", "tod_", "E_vs_board_"))
        or c in {"cn_trading_minute", "session_bucket"}
    ]
    board_feature_cols = sorted(list(set(board_feature_cols + ["board_sync_factor"])))

    return DatasetBundle(
        data=full,
        feature_cols=feature_cols,
        e_feature_cols=e_feature_cols,
        board_feature_cols=board_feature_cols,
        target_col="target_return_5min",
    )


def _nan_stats(x_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(x_mat, axis=0)
    std = np.nanstd(x_mat, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean)
    std = np.where((np.isnan(std)) | (std < EPS), 1.0, std)
    return mean, std


def make_model(x: pd.DataFrame, y: pd.Series, alpha: float = 8.0) -> RidgeModel:
    x_mat = x.astype(float).to_numpy()
    y_vec = y.astype(float).to_numpy()

    q_low = np.nanpercentile(x_mat, 1.0, axis=0)
    q_high = np.nanpercentile(x_mat, 99.0, axis=0)
    q_low = np.where(np.isnan(q_low), -1e9, q_low)
    q_high = np.where(np.isnan(q_high), 1e9, q_high)
    x_clip = np.clip(x_mat, q_low, q_high)

    feature_mean, feature_std = _nan_stats(x_clip)
    x_filled = np.where(np.isnan(x_clip), feature_mean, x_clip)
    x_scaled = (x_filled - feature_mean) / feature_std

    y_mean = float(np.nanmean(y_vec))
    y_centered = y_vec - y_mean

    xtx = x_scaled.T @ x_scaled
    xty = x_scaled.T @ y_centered
    reg = alpha * np.eye(xtx.shape[0])
    coef = np.linalg.solve(xtx + reg, xty)

    return RidgeModel(
        feature_cols=list(x.columns),
        q_low=q_low,
        q_high=q_high,
        feature_mean=feature_mean,
        feature_std=feature_std,
        coef=coef,
        intercept=y_mean,
    )


def _fit_blender(pred_e: np.ndarray, pred_b: np.ndarray, tod: np.ndarray, y: np.ndarray) -> np.ndarray:
    bucket = np.digitize(tod, bins=BLEND_BINS[1:-1], right=False)
    blend_weight = np.zeros(3, dtype=float)
    # Conservative confirmation gating coefficient.
    grid = np.linspace(0.0, 0.6, 13)

    for b in (0, 1, 2):
        idx = bucket == b
        if idx.sum() < 100:
            blend_weight[b] = 0.0
            continue
        y_s = y[idx]
        pe = pred_e[idx]
        pb = pred_b[idx]
        best_lam = 0.0
        best_ic = -1e9
        base_ic = _pearson_ic(pd.Series(y_s), pd.Series(pe))
        confirm = np.sign(pe) == np.sign(pb)
        for lam in grid:
            mix = pe + lam * np.where(confirm, pb, 0.0)
            ic = _pearson_ic(pd.Series(y_s), pd.Series(mix))
            if np.isnan(ic):
                continue
            if ic > best_ic:
                best_ic = ic
                best_lam = float(lam)
        if np.isnan(base_ic) or best_ic <= base_ic:
            best_lam = 0.0
        blend_weight[b] = best_lam
    return blend_weight


def _predict_blender(pred_e: np.ndarray, pred_b: np.ndarray, tod: np.ndarray, blend_weight: np.ndarray) -> np.ndarray:
    bucket = np.digitize(tod, bins=BLEND_BINS[1:-1], right=False)
    out = np.zeros_like(pred_e, dtype=float)
    for b in (0, 1, 2):
        idx = bucket == b
        if not np.any(idx):
            continue
        lam = blend_weight[b]
        confirm = np.sign(pred_e[idx]) == np.sign(pred_b[idx])
        out[idx] = pred_e[idx] + lam * np.where(confirm, pred_b[idx], 0.0)
    return out


def _fit_stream_session_models(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    y_train_ic: pd.Series,
    alpha: float,
    min_session_rows: int = 5000,
) -> Tuple[RidgeModel, Dict[int, RidgeModel]]:
    model_all = make_model(train_df[feature_cols], y_train_ic, alpha=alpha)
    model_by_session: Dict[int, RidgeModel] = {}

    for sid in SESSION_IDS:
        idx = train_df["session_bucket"] == sid
        if int(idx.sum()) < min_session_rows:
            continue
        model_by_session[sid] = make_model(
            train_df.loc[idx, feature_cols],
            y_train_ic.loc[idx],
            alpha=alpha * 1.8,
        )
    return model_all, model_by_session


def _predict_stream_session_models(
    df: pd.DataFrame,
    model_all: RidgeModel,
    model_by_session: Dict[int, RidgeModel],
    session_col: str,
    use_session: bool = True,
) -> np.ndarray:
    pred = model_all.predict(df)
    if not use_session:
        return pred
    for sid, model in model_by_session.items():
        idx = (df[session_col] == sid).to_numpy()
        if not np.any(idx):
            continue
        pred[idx] = model.predict(df.loc[idx])
    return pred


def _fit_fold_models(
    train_df: pd.DataFrame, bundle: DatasetBundle
) -> Tuple[RidgeModel, Dict[int, RidgeModel], RidgeModel, Dict[int, RidgeModel]]:
    y_train_ic = _robust_zscore_by_group(train_df[bundle.target_col], train_df["Day"], clip=5.0)
    e_model_all, e_model_by_session = _fit_stream_session_models(
        train_df, bundle.e_feature_cols, y_train_ic, alpha=15.0
    )
    b_model_all, b_model_by_session = _fit_stream_session_models(
        train_df, bundle.board_feature_cols, y_train_ic, alpha=12.0
    )
    return e_model_all, e_model_by_session, b_model_all, b_model_by_session


def _fit_inner_blender(train_df: pd.DataFrame, bundle: DatasetBundle) -> Tuple[np.ndarray, bool, bool, bool]:
    days = sorted(train_df["Day"].unique())
    pred_e_seg_oof = np.zeros(len(train_df), dtype=float)
    pred_b_seg_oof = np.zeros(len(train_df), dtype=float)
    pred_e_base_oof = np.zeros(len(train_df), dtype=float)
    pred_b_base_oof = np.zeros(len(train_df), dtype=float)
    y = train_df[bundle.target_col].to_numpy()
    tod = train_df["tod_cn_norm"].to_numpy()

    for day in days:
        tr_idx = train_df["Day"] != day
        va_idx = train_df["Day"] == day
        tr = train_df.loc[tr_idx]
        va = train_df.loc[va_idx]
        e_model_all, e_model_by_session, b_model_all, b_model_by_session = _fit_fold_models(tr, bundle)
        pred_e_seg_oof[va_idx.to_numpy()] = _predict_stream_session_models(
            va,
            e_model_all,
            e_model_by_session,
            "session_bucket",
            use_session=True,
        )
        pred_b_seg_oof[va_idx.to_numpy()] = _predict_stream_session_models(
            va,
            b_model_all,
            b_model_by_session,
            "session_bucket",
            use_session=True,
        )
        pred_e_base_oof[va_idx.to_numpy()] = _predict_stream_session_models(
            va,
            e_model_all,
            e_model_by_session,
            "session_bucket",
            use_session=False,
        )
        pred_b_base_oof[va_idx.to_numpy()] = _predict_stream_session_models(
            va,
            b_model_all,
            b_model_by_session,
            "session_bucket",
            use_session=False,
        )

    ic_e_seg = _pearson_ic(pd.Series(y), pd.Series(pred_e_seg_oof))
    ic_e_base = _pearson_ic(pd.Series(y), pd.Series(pred_e_base_oof))
    ic_b_seg = _pearson_ic(pd.Series(y), pd.Series(pred_b_seg_oof))
    ic_b_base = _pearson_ic(pd.Series(y), pd.Series(pred_b_base_oof))
    use_session_e = bool((not np.isnan(ic_e_seg)) and (np.isnan(ic_e_base) or ic_e_seg > ic_e_base + 0.01))
    use_session_b = bool((not np.isnan(ic_b_seg)) and (np.isnan(ic_b_base) or ic_b_seg > ic_b_base + 0.01))

    pred_e_oof = pred_e_seg_oof if use_session_e else pred_e_base_oof
    pred_b_oof = pred_b_seg_oof if use_session_b else pred_b_base_oof

    blend_weight = _fit_blender(pred_e_oof, pred_b_oof, tod, y)
    mix_oof = _predict_blender(pred_e_oof, pred_b_oof, tod, blend_weight)
    ic_e = _pearson_ic(pd.Series(y), pd.Series(pred_e_oof))
    ic_mix = _pearson_ic(pd.Series(y), pd.Series(mix_oof))
    use_blend = bool((not np.isnan(ic_mix)) and (np.isnan(ic_e) or ic_mix > ic_e))
    return blend_weight, use_blend, use_session_e, use_session_b


def cross_validate_by_day(bundle: DatasetBundle, random_state: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    df = bundle.data
    tgt = bundle.target_col

    trainable = df[~df[tgt].isna()].copy()
    days = sorted(trainable["Day"].unique())
    oof = pd.Series(index=trainable.index, dtype=float)
    rows = []

    for val_day in days:
        tr_idx = trainable["Day"] != val_day
        va_idx = trainable["Day"] == val_day
        tr = trainable.loc[tr_idx].copy()
        va = trainable.loc[va_idx].copy()
        y_va = trainable.loc[va_idx, tgt]

        e_model_all, e_model_by_session, b_model_all, b_model_by_session = _fit_fold_models(tr, bundle)
        blend_weight, use_blend, use_session_e, use_session_b = _fit_inner_blender(tr, bundle)

        pred_e = _predict_stream_session_models(
            va,
            e_model_all,
            e_model_by_session,
            "session_bucket",
            use_session=use_session_e,
        )
        pred_b = _predict_stream_session_models(
            va,
            b_model_all,
            b_model_by_session,
            "session_bucket",
            use_session=use_session_b,
        )
        if use_blend:
            pred_mix = _predict_blender(pred_e, pred_b, va["tod_cn_norm"].to_numpy(), blend_weight)
        else:
            pred_mix = pred_e
        pred = pd.Series(pred_mix, index=va.index)
        oof.loc[pred.index] = pred.values

        ic = _pearson_ic(y_va, pred)
        ic_e = _pearson_ic(y_va, pd.Series(pred_e, index=va.index))
        ic_b = _pearson_ic(y_va, pd.Series(pred_b, index=va.index))
        rows.append(
            {
                "Day": int(val_day),
                "IC_E_only": ic_e,
                "IC_Board_only": ic_b,
                "IC": ic,
                "use_blend": int(use_blend),
                "use_session_e": int(use_session_e),
                "use_session_b": int(use_session_b),
                "n_samples": int(va_idx.sum()),
            }
        )

    cv_df = pd.DataFrame(rows).sort_values("Day").reset_index(drop=True)
    return cv_df, oof


def train_final_model(bundle: DatasetBundle, random_state: int = 42) -> DualEnsembleModel:
    df = bundle.data
    tgt = bundle.target_col

    trainable = df[~df[tgt].isna()].copy()
    e_model_all, e_model_by_session, b_model_all, b_model_by_session = _fit_fold_models(trainable, bundle)
    blend_weight, use_blend, use_session_e, use_session_b = _fit_inner_blender(trainable, bundle)
    return DualEnsembleModel(
        e_model_all=e_model_all,
        e_model_by_session=e_model_by_session,
        board_model_all=b_model_all,
        board_model_by_session=b_model_by_session,
        use_session_e=use_session_e,
        use_session_b=use_session_b,
        blend_weight=blend_weight,
        use_blend=use_blend,
    )


def predict_with_model(model: Any, bundle: DatasetBundle) -> pd.Series:
    return pd.Series(model.predict(bundle.data), index=bundle.data.index)


def _require_lightgbm() -> None:
    if lgb is None:
        raise ImportError(
            "未安装 lightgbm。请先执行: python3 -m pip install lightgbm"
        )


def _make_lgbm(random_state: int = 42) -> Any:
    _require_lightgbm()
    return lgb.LGBMRegressor(
        objective="regression",
        n_estimators=220,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=300,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=2.0,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def _fit_fold_models_lgbm(
    train_df: pd.DataFrame, bundle: DatasetBundle, random_state: int
) -> Tuple[Any, Any]:
    y_train_ic = _robust_zscore_by_group(train_df[bundle.target_col], train_df["Day"], clip=5.0)
    e_model = _make_lgbm(random_state=random_state)
    b_model = _make_lgbm(random_state=random_state + 1000)
    e_model.fit(train_df[bundle.e_feature_cols], y_train_ic)
    b_model.fit(train_df[bundle.board_feature_cols], y_train_ic)
    return e_model, b_model


def _fit_inner_blender_lgbm(
    train_df: pd.DataFrame, bundle: DatasetBundle, random_state: int
) -> Tuple[np.ndarray, bool]:
    days = sorted(train_df["Day"].unique())
    pred_e_oof = np.zeros(len(train_df), dtype=float)
    pred_b_oof = np.zeros(len(train_df), dtype=float)
    y = train_df[bundle.target_col].to_numpy()
    tod = train_df["tod_cn_norm"].to_numpy()

    for i, day in enumerate(days):
        tr_idx = train_df["Day"] != day
        va_idx = train_df["Day"] == day
        tr = train_df.loc[tr_idx].copy()
        va = train_df.loc[va_idx].copy()
        e_model, b_model = _fit_fold_models_lgbm(tr, bundle, random_state + i)
        pred_e_oof[va_idx.to_numpy()] = e_model.predict(va[bundle.e_feature_cols])
        pred_b_oof[va_idx.to_numpy()] = b_model.predict(va[bundle.board_feature_cols])

    blend_weight = _fit_blender(pred_e_oof, pred_b_oof, tod, y)
    mix_oof = _predict_blender(pred_e_oof, pred_b_oof, tod, blend_weight)
    ic_e = _pearson_ic(pd.Series(y), pd.Series(pred_e_oof))
    ic_mix = _pearson_ic(pd.Series(y), pd.Series(mix_oof))
    use_blend = bool((not np.isnan(ic_mix)) and (np.isnan(ic_e) or ic_mix > ic_e))
    return blend_weight, use_blend


def cross_validate_by_day_lgbm(
    bundle: DatasetBundle, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.Series]:
    _require_lightgbm()
    df = bundle.data
    tgt = bundle.target_col

    trainable = df[~df[tgt].isna()].copy()
    days = sorted(trainable["Day"].unique())
    oof = pd.Series(index=trainable.index, dtype=float)
    rows = []

    for i, val_day in enumerate(days):
        print(f"[LGBM] Fold {i + 1}/{len(days)}: validate Day={int(val_day)}")
        tr_idx = trainable["Day"] != val_day
        va_idx = trainable["Day"] == val_day
        tr = trainable.loc[tr_idx].copy()
        va = trainable.loc[va_idx].copy()
        y_va = va[tgt]

        e_model, b_model = _fit_fold_models_lgbm(tr, bundle, random_state + i)

        pred_e = e_model.predict(va[bundle.e_feature_cols])
        pred_b = b_model.predict(va[bundle.board_feature_cols])
        # Fast and stable baseline: keep E-stream as primary prediction.
        pred_mix = pred_e
        use_blend = False

        pred = pd.Series(pred_mix, index=va.index)
        oof.loc[pred.index] = pred.values

        rows.append(
            {
                "Day": int(val_day),
                "IC_E_only": _pearson_ic(y_va, pd.Series(pred_e, index=va.index)),
                "IC_Board_only": _pearson_ic(y_va, pd.Series(pred_b, index=va.index)),
                "IC": _pearson_ic(y_va, pred),
                "use_blend": int(use_blend),
                "n_samples": int(va_idx.sum()),
            }
        )

    cv_df = pd.DataFrame(rows).sort_values("Day").reset_index(drop=True)
    return cv_df, oof


def train_final_model_lgbm(bundle: DatasetBundle, random_state: int = 42) -> LGBMEnsembleModel:
    _require_lightgbm()
    df = bundle.data
    tgt = bundle.target_col
    trainable = df[~df[tgt].isna()].copy()

    e_model, b_model = _fit_fold_models_lgbm(trainable, bundle, random_state)
    blend_weight = np.zeros(3, dtype=float)
    use_blend = False
    return LGBMEnsembleModel(
        e_model=e_model,
        board_model=b_model,
        e_feature_cols=bundle.e_feature_cols,
        board_feature_cols=bundle.board_feature_cols,
        blend_weight=blend_weight,
        use_blend=use_blend,
    )


def save_outputs(
    output_dir: Path,
    bundle: DatasetBundle,
    cv_df: pd.DataFrame,
    oof_pred: pd.Series,
    full_pred: pd.Series,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cv_df.to_csv(output_dir / "cv_daily_ic.csv", index=False)

    summary = {
        "mean_ic": float(np.nanmean(cv_df["IC"])) if len(cv_df) > 0 else np.nan,
        "std_ic": float(np.nanstd(cv_df["IC"])) if len(cv_df) > 0 else np.nan,
        "n_days": int(len(cv_df)),
        "n_train_rows": int((~bundle.data[bundle.target_col].isna()).sum()),
        "n_all_rows": int(len(bundle.data)),
    }
    (output_dir / "cv_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_part = bundle.data.loc[oof_pred.index, ["Day", "Time", bundle.target_col]].copy()
    train_part["pred_return_5min"] = oof_pred.values
    train_part.to_csv(output_dir / "oof_predictions.csv", index=False)

    full = bundle.data[["Day", "Time"]].copy()
    full["pred_return_5min"] = full_pred.values
    full.to_csv(output_dir / "predictions_all_rows.csv", index=False)

    unlabeled = bundle.data[bundle.data[bundle.target_col].isna()][["Day", "Time"]].copy()
    if len(unlabeled) > 0:
        unlabeled["pred_return_5min"] = full_pred.loc[unlabeled.index].values
        unlabeled.to_csv(output_dir / "predictions_test_rows.csv", index=False)
