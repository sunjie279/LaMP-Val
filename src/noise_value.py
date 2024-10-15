import argparse
from utils import individual_adaptive_pacing, set_seed
import numpy as np
import os

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="paths and settings of exp")
    parser.add_argument('--M', type=int, default=500, help="number of items")
    parser.add_argument('--N', type=int, default=20, help="number of bidders")
    parser.add_argument('--B', type=float, default=50, help="budget")
    parser.add_argument('--lambda_upper_bound', type=float, default=1)
    parser.add_argument('--sigma', type=float, default=0.1, help="std of the gaussian noise")
    parser.add_argument('--seed', type=int, default=2024)
    args = parser.parse_args()
    
    set_seed(args.seed)
   
    print('=' * 50)
    conda_env = os.getenv('CONDA_DEFAULT_ENV')
    print("[Env] ", conda_env)
    print("[Setting] ", args)
    print('=' * 50)
    
    value_uniform = np.random.uniform(low=0, high=1, size=(args.M, args.N))
    gaussian_noise = np.random.normal(loc=0, scale=args.sigma, size=(args.M)) # 仅需要一个人的 noise 即可
    values_pred = np.clip(value_uniform[:, 0] + gaussian_noise, a_min=0, a_max=1)

    values_true = value_uniform[:,0]
    others_highest_bid = (np.max(value_uniform[:,1:], axis=1)).reshape(-1)
    
    bids, wins, paids = individual_adaptive_pacing(args.M, args.B, args.lambda_upper_bound, values_pred, others_highest_bid)
    utility = ((values_true - paids) * wins).sum()
    
    print(f"[utility] {utility:.4f}")