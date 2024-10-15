import os
import pandas as pd
import numpy as np
import random
from sklearn.metrics import f1_score, mean_absolute_error
from utils import individual_adaptive_pacing, set_seed

import argparse
from datetime import datetime

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="paths and settings of exp")
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--csv_dir', type=str, default=None)
    parser.add_argument('--Budget', type=int, default=1_000_000)
    parser.add_argument('--item_num', type=int, default=900, help="No more than 923")
    parser.add_argument('--lambda_upper_bound', type=float, default=0.2)
    args = parser.parse_args()

    assert args.item_num <= 923, "item_num should be no more than 923"
    print('=' * 50)
    current_time = datetime.now()
    print("[Start Time] ", current_time)
    conda_env = os.getenv('CONDA_DEFAULT_ENV')
    print("[Env] ", conda_env)
    print("[Setting] ", args)
    set_seed(2024)
    print('=' * 50)

    csv_files = [file for file in os.listdir(args.csv_dir) if file.endswith(".csv")]
    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))

    results = pd.DataFrame(columns=["Model", "Weighted F1", "MAE", "Log MAE"])

    for file in csv_files:
        model = file[5:-4]
        test_df = pd.read_csv(os.path.join(args.csv_dir, file))

        weighted_f1 = f1_score(test_df['bidding'], test_df['bidding_pred'], average='weighted', labels=['YES', 'NO'])
        mae = mean_absolute_error(test_df['value'], test_df['value_pred'])
        mae_log = mean_absolute_error(np.log(test_df['value']+1), np.log(test_df['value_pred']+1))
        
        # EU and EV
        other_highest_values = []
        test_values_pred = []
        test_values_label = []
        test_biddings_label = []
        
        for item in sorted(set(test_df.item_name)):
            items_train = train_df[train_df.item_name == item]
            items_test = test_df[test_df.item_name == item]
            
            other_highest_value = items_train.sort_values(by='value', ascending=False).iloc[0]['value']
            # test_item = items_test.sort_values(by='value_pred', ascending=False).iloc[0]
            test_item = items_test.sort_values(by='value', ascending=False).iloc[0]

            other_highest_values.append(other_highest_value)
            test_values_pred.append(test_item['value_pred'] * (test_item['bidding_pred']=='YES'))
            # test_values_pred.append(test_item['value_pred'])
            test_values_label.append(test_item['value'])
            test_biddings_label.append(test_item['bidding']=='YES')
            
        B = args.Budget
        M = args.item_num
        lambda_upper_bound = args.lambda_upper_bound
        test_wins, test_paids = individual_adaptive_pacing(M, B, lambda_upper_bound, test_values_pred, other_highest_values)
        EU = np.sum(test_wins * np.array(test_biddings_label[:M]) * (test_values_label[:M] - test_paids))
        EV = np.sum(test_wins * np.array(test_biddings_label[:M]) * test_values_label[:M])

        results = results._append({
                "Model": model,
                "Weighted F1": weighted_f1,
                "MAE": mae,
                "Log MAE": mae_log,
                "EU": EU,
                "EV": EV
            }, ignore_index=True)
        
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.expand_frame_repr', False)  # 防止换行显示
    print(results, '\n\n')
