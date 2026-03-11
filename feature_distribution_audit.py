import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from utils import build_dataset

EPS = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature distribution audit for engineered features.")
    parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory to save audit outputs.",
    )
    parser.add_argument(
        "--tail_sigma",
        type=float,
        default=6.0,
        help="Tail threshold in std units for extreme-ratio calculation.",
    )
    parser.add_argument(
        "--min_unique_ratio",
        type=float,
        default=0.001,
        help="Warn if unique_ratio is lower than this threshold.",
    )
    parser.add_argument(
        "--max_nan_ratio",
        type=float,
        default=0.10,
        help="Warn if nan_ratio is higher than this threshold.",
    )
    return parser.parse_args()


def _feature_stats(s: pd.Series, tail_sigma: float) -> Dict[str, float]:
    x = pd.to_numeric(s, errors="coerce")
    n_total = int(len(x))
    n_valid = int(x.notna().sum())
    if n_total == 0:
        return {}

    nan_ratio = 1.0 - (n_valid / max(n_total, 1))
    if n_valid == 0:
        return {
            "count": n_total,
            "valid_count": 0,
            "nan_ratio": 1.0,
            "zero_ratio": np.nan,
            "min": np.nan,
            "p01": np.nan,
            "p05": np.nan,
            "p25": np.nan,
            "p50": np.nan,
            "p75": np.nan,
            "p95": np.nan,
            "p99": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "mad": np.nan,
            "iqr": np.nan,
            "unique_count": 0,
            "unique_ratio": 0.0,
            "const_ratio": np.nan,
            "tail_ratio_sigma": np.nan,
            "abs_gt_1_ratio": np.nan,
            "abs_gt_3_ratio": np.nan,
            "in_minus1_1_ratio": np.nan,
            "saturation_ratio_095": np.nan,
            "saturation_ratio_099": np.nan,
        }

    xv = x.dropna()
    mean = float(xv.mean())
    std = float(xv.std(ddof=0))
    med = float(xv.median())
    mad = float(np.median(np.abs(xv - med)))
    q = xv.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    iqr = float(q.loc[0.75] - q.loc[0.25])

    near_zero = float((xv.abs() <= EPS).mean())
    unique_count = int(xv.nunique(dropna=True))
    unique_ratio = unique_count / max(n_valid, 1)
    top_freq = float(xv.value_counts(dropna=True, normalize=True).iloc[0])

    if std > EPS:
        tail_ratio = float((np.abs((xv - mean) / std) > tail_sigma).mean())
    else:
        tail_ratio = 0.0

    abs_x = xv.abs()
    return {
        "count": n_total,
        "valid_count": n_valid,
        "nan_ratio": float(nan_ratio),
        "zero_ratio": near_zero,
        "min": float(xv.min()),
        "p01": float(q.loc[0.01]),
        "p05": float(q.loc[0.05]),
        "p25": float(q.loc[0.25]),
        "p50": float(q.loc[0.50]),
        "p75": float(q.loc[0.75]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
        "max": float(xv.max()),
        "mean": mean,
        "std": std,
        "mad": mad,
        "iqr": iqr,
        "unique_count": unique_count,
        "unique_ratio": float(unique_ratio),
        "const_ratio": top_freq,
        "tail_ratio_sigma": tail_ratio,
        "abs_gt_1_ratio": float((abs_x > 1.0).mean()),
        "abs_gt_3_ratio": float((abs_x > 3.0).mean()),
        "in_minus1_1_ratio": float((abs_x <= 1.0).mean()),
        "saturation_ratio_095": float((abs_x >= 0.95).mean()),
        "saturation_ratio_099": float((abs_x >= 0.99).mean()),
    }


def _risk_flags(
    row: pd.Series,
    min_unique_ratio: float,
    max_nan_ratio: float,
) -> str:
    flags: List[str] = []
    if row["nan_ratio"] > max_nan_ratio:
        flags.append("high_nan")
    if row["unique_ratio"] < min_unique_ratio:
        flags.append("low_unique")
    if row["const_ratio"] > 0.98:
        flags.append("near_constant")
    if row["tail_ratio_sigma"] > 0.01:
        flags.append("heavy_tail")
    if row["saturation_ratio_099"] > 0.30:
        flags.append("near_bound_saturation")
    if row["abs_gt_3_ratio"] > 0.01:
        flags.append("large_value_ratio_high")
    return "|".join(flags)


def _to_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No flagged features."
    # Use plain text table inside code block to avoid optional tabulate dependency.
    return "```\n" + df.to_string(index=False) + "\n```"


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_dataset(Path(args.data_dir))
    df = bundle.data.copy()
    feature_cols = list(bundle.feature_cols)

    rows = []
    for c in feature_cols:
        stats = _feature_stats(df[c], tail_sigma=args.tail_sigma)
        stats["feature"] = c
        rows.append(stats)

    report = pd.DataFrame(rows)
    report["risk_flags"] = report.apply(
        _risk_flags,
        axis=1,
        min_unique_ratio=args.min_unique_ratio,
        max_nan_ratio=args.max_nan_ratio,
    )
    report = report.sort_values(
        by=["risk_flags", "tail_ratio_sigma", "nan_ratio", "const_ratio"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    csv_path = output_dir / "feature_distribution_audit.csv"
    report.to_csv(csv_path, index=False)

    flagged = report[report["risk_flags"] != ""].copy()
    flagged_path = output_dir / "feature_distribution_flagged.csv"
    flagged.to_csv(flagged_path, index=False)

    summary = {
        "n_features": int(len(report)),
        "n_flagged_features": int(len(flagged)),
        "max_nan_ratio": float(report["nan_ratio"].max()),
        "max_tail_ratio_sigma": float(report["tail_ratio_sigma"].max()),
        "max_const_ratio": float(report["const_ratio"].max()),
        "median_in_minus1_1_ratio": float(report["in_minus1_1_ratio"].median()),
        "mean_in_minus1_1_ratio": float(report["in_minus1_1_ratio"].mean()),
    }
    json_path = output_dir / "feature_distribution_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = output_dir / "FEATURE_DISTRIBUTION_AUDIT.md"
    top_show = flagged.head(30)[
        [
            "feature",
            "risk_flags",
            "nan_ratio",
            "tail_ratio_sigma",
            "const_ratio",
            "in_minus1_1_ratio",
            "saturation_ratio_099",
        ]
    ]
    md_lines = [
        "# Feature Distribution Audit",
        "",
        f"- Total features: `{summary['n_features']}`",
        f"- Flagged features: `{summary['n_flagged_features']}`",
        f"- Max nan ratio: `{summary['max_nan_ratio']:.6f}`",
        f"- Max tail ratio (> {args.tail_sigma} sigma): `{summary['max_tail_ratio_sigma']:.6f}`",
        f"- Max constant ratio: `{summary['max_const_ratio']:.6f}`",
        f"- Mean in [-1,1] ratio: `{summary['mean_in_minus1_1_ratio']:.6f}`",
        "",
        "## Top flagged features",
        "",
    ]
    if len(top_show) == 0:
        md_lines.append("No flagged features.")
    else:
        md_lines.append(_to_markdown_table(top_show))
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("===== Feature Distribution Audit Done =====")
    print(f"Feature count: {len(report)}")
    print(f"Flagged count: {len(flagged)}")
    print(f"Saved: {csv_path.resolve()}")
    print(f"Saved: {flagged_path.resolve()}")
    print(f"Saved: {json_path.resolve()}")
    print(f"Saved: {md_path.resolve()}")


if __name__ == "__main__":
    main()
