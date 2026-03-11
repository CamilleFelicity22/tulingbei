import argparse
from pathlib import Path

import numpy as np

from utils import (
    build_dataset,
    cross_validate_by_day,
    cross_validate_by_day_lgbm,
    predict_with_model,
    save_outputs,
    train_final_model,
    train_final_model_lgbm,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict stock E 5-minute return using dual-stream modeling."
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Path to data directory.")
    parser.add_argument("--output_dir", type=str, default="output", help="Path to output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--model",
        type=str,
        default="ridge",
        choices=["ridge", "lightgbm"],
        help="Model backend: ridge or lightgbm.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    bundle = build_dataset(data_dir)
    if args.model == "ridge":
        cv_df, oof_pred = cross_validate_by_day(bundle, random_state=args.seed)
        model = train_final_model(bundle, random_state=args.seed)
    else:
        cv_df, oof_pred = cross_validate_by_day_lgbm(bundle, random_state=args.seed)
        model = train_final_model_lgbm(bundle, random_state=args.seed)
    full_pred = predict_with_model(model, bundle)

    save_outputs(output_dir, bundle, cv_df, oof_pred, full_pred)

    mean_ic = float(np.nanmean(cv_df["IC"])) if len(cv_df) else np.nan
    mean_ic_e = float(np.nanmean(cv_df["IC_E_only"])) if len(cv_df) else np.nan
    mean_ic_b = float(np.nanmean(cv_df["IC_Board_only"])) if len(cv_df) else np.nan
    print("===== Training Done =====")
    print(f"Model: {args.model}")
    print(f"Rows: {len(bundle.data)}")
    print(
        f"Feature count: total={len(bundle.feature_cols)}, "
        f"E_only={len(bundle.e_feature_cols)}, board_only={len(bundle.board_feature_cols)}"
    )
    print(f"Daily CV IC:\n{cv_df.to_string(index=False)}")
    print(f"Mean IC (E-only): {mean_ic_e:.6f}")
    print(f"Mean IC (Board-only): {mean_ic_b:.6f}")
    print(f"Mean IC (Blended): {mean_ic:.6f}")
    print(f"Blend IC uplift over best single stream: {mean_ic - max(mean_ic_e, mean_ic_b):.6f}")
    print(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
