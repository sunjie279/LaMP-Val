import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error

from utils import individual_adaptive_pacing, set_seed

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute traditional and personalized auction metrics")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--csv_dir", type=str, required=True)
    parser.add_argument("--Budget", type=int, default=100_000)
    parser.add_argument("--item_num", type=int, default=900, help="No more than 923")
    parser.add_argument("--lambda_upper_bound", type=float, default=0.2)
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    assert args.item_num <= 923, "item_num should be no more than 923"
    print("=" * 50)
    print("[Start Time] ", datetime.now())
    print("[Env] ", os.getenv("CONDA_DEFAULT_ENV"))
    print("[Setting] ", args)
    set_seed(2024)
    print("=" * 50)

    csv_files = sorted(
        file for file in os.listdir(args.csv_dir) if file.startswith("test-") and file.endswith(".csv")
    )
    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))

    rows = []
    for file in csv_files:
        model = file[5:-4]
        test_df = pd.read_csv(os.path.join(args.csv_dir, file))

        weighted_f1 = f1_score(
            test_df["bidding"], test_df["bidding_pred"], average="weighted", labels=["YES", "NO"]
        )
        mae = mean_absolute_error(test_df["value"], test_df["value_pred"])
        log_true = np.log(test_df["value"] + 1)
        log_pred = np.log(np.maximum(test_df["value_pred"], 0) + 1)
        mae_log = mean_absolute_error(log_true, log_pred)
        rmsle = float(np.sqrt(mean_squared_error(log_true, log_pred)))

        yes_pred = int((test_df["bidding_pred"] == "YES").sum())
        no_pred = int((test_df["bidding_pred"] == "NO").sum())
        yes_true = int((test_df["bidding"] == "YES").sum())
        no_true = int((test_df["bidding"] == "NO").sum())
        ratio_true = yes_true / max(no_true, 1)
        ratio_pred = yes_pred / max(no_pred, 1)
        rer = abs(ratio_pred - ratio_true) / ratio_true

        other_highest_values = []
        test_values_pred = []
        test_values_label = []
        test_biddings_label = []

        for item in sorted(set(test_df.item_name)):
            items_train = train_df[train_df.item_name == item]
            items_test = test_df[test_df.item_name == item]

            other_highest_value = items_train.sort_values(by="value", ascending=False).iloc[0]["value"]
            test_item = items_test.sort_values(by="value", ascending=False).iloc[0]

            other_highest_values.append(other_highest_value)
            test_values_pred.append(test_item["value_pred"] * (test_item["bidding_pred"] == "YES"))
            test_values_label.append(test_item["value"])
            test_biddings_label.append(test_item["bidding"] == "YES")

        B = args.Budget
        M = args.item_num
        lambda_upper_bound = args.lambda_upper_bound
        test_wins, test_paids = individual_adaptive_pacing(
            M, B, lambda_upper_bound, test_values_pred, other_highest_values
        )
        pu = float(np.sum(test_wins * np.array(test_biddings_label[:M]) * (np.array(test_values_label[:M]) - test_paids)))
        pv = float(np.sum(test_wins * np.array(test_biddings_label[:M]) * np.array(test_values_label[:M])))

        rows.append(
            {
                "Model": model,
                "PU": round(pu, 2),
                "PV": round(pv, 2),
                "Weighted F1": round(float(weighted_f1), 4),
                "MAE": round(float(mae), 2),
                "RMSLE": round(rmsle, 4),
                "Log MAE": round(float(mae_log), 4),
                "YES_pred": yes_pred,
                "NO_pred": no_pred,
                "RER": round(float(rer), 4),
            }
        )

    results = pd.DataFrame(rows)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.expand_frame_repr", False)
    print(results, "\n")

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(
                {
                    "Budget": args.Budget,
                    "item_num": args.item_num,
                    "lambda_upper_bound": args.lambda_upper_bound,
                    "results": rows,
                },
                f,
                indent=2,
            )
