import os
import sys
import time
import json
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

# Add STC-code to path to reuse utilities and models
STC_DIR = Path("/workspace/STC-code")
if str(STC_DIR) not in sys.path:
    sys.path.insert(0, str(STC_DIR))

from utils.common import compute_metrics
from models.student_attention import AttentionST

class StudentMLP(nn.Module):
    def __init__(self, num_nodes, in_steps=12, out_steps=12, channels=64):
        super().__init__()
        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.mlp = nn.Sequential(
            nn.Linear(in_steps, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
            nn.ReLU(),
            nn.Linear(channels, out_steps)
        )
    def forward(self, x):
        # x shape: [B, N, T]
        B, N, T = x.shape
        h = self.mlp(x.reshape(B * N, T))
        return h.reshape(B, N, self.out_steps)

def load_data(dataset_name):
    DATASETS = {
        "acn-ev": {
            "h5_file": "acn-ev.h5", 
            "subdir": "ACN-EV", 
            "adj": "adj_mx_acn.pkl"
        },
        "ecl": {
            "h5_file": "ecl.h5", 
            "subdir": "ECL", 
            "adj": "adj_mx_ecl.pkl"
        },
        "opsd-wind": {
            "h5_file": "opsd_wind.h5", 
            "subdir": "OPSD", 
            "adj": "adj_mx_opsd.pkl"
        },
        "sdwpf": {
            "h5_file": "sdwpf.h5", 
            "subdir": "SDWPF", 
            "adj": "adj_mx_sdwpf.pkl"
        },
        "solar-al": {
            "h5_file": "solar_al.h5", 
            "subdir": "SolarAl", 
            "adj": "adj_mx_solar.pkl"
        }
    }
    info = DATASETS[dataset_name]
    data_dir = STC_DIR / "data" / info["subdir"]
    df = pd.read_hdf(data_dir / info["h5_file"])
    
    adj_path = data_dir / info["adj"]
    with open(adj_path, 'rb') as f:
        _, _, adj_mx = pickle.load(f, encoding='latin1')
    adj_mx = torch.tensor(adj_mx, dtype=torch.float32)
    edge_index = adj_mx.nonzero().t().contiguous()
    
    return df, edge_index

def train_one_seed(args, student_type, train_loader, test_inputs, test_trues, edge_index, device, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    num_nodes = test_inputs.shape[1]
    if student_type == "attn":
        model = AttentionST(num_nodes=num_nodes).to(device)
    else:
        model = StudentMLP(num_nodes=num_nodes).to(device)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()
    
    # Simple training loop
    model.train()
    for epoch in range(args.epochs):
        epoch_loss = 0
        for x, target in train_loader:
            x, target = x.to(device), target.to(device)
            optimizer.zero_grad()
            if student_type == "attn":
                pred = model(x, edge_index)
            else:
                pred = model(x)
            loss = criterion(pred, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
    
    # Evaluation
    model.eval()
    with torch.no_grad():
        x_test = test_inputs.to(device)
        if student_type == "attn":
            preds = model(x_test, edge_index)
        else:
            preds = model(x_test)
        
        # [B, N, T] -> [B, T, N] for compute_metrics
        preds_m = preds.cpu().numpy().transpose(0, 2, 1)
        trues_m = test_trues.numpy().transpose(0, 2, 1)
        
        # Scaling is handled by the data being loaded raw (we compare against raw ground truth)
        # However, to match the paper's nMAE, we should check if data was normalized in original scripts.
        # STC-code usually evaluates on scaled data but nMAE is scale-invariant-ish? 
        # Actually ST-Chronos script uses the unscaled ground truth.
        _, _, _, nmae = compute_metrics(preds_m, trues_m)
        return nmae

def main(args):
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    df, edge_index = load_data(args.dataset)
    values = df.to_numpy(dtype=np.float32)
    
    # Match the 80% split from teacher scripts
    test_start = int(len(df) * 0.8)
    test_values = values[test_start:]
    
    # Load cache
    cache_path = Path(f"analysis/results/rescue_cache/{args.teacher}_{args.dataset}_w{args.windows}.pt")
    if not cache_path.exists():
        print(f"Error: Cache file {cache_path} not found.")
        sys.exit(1)
        
    soft_targets = torch.load(cache_path, map_location='cpu')
    num_windows = soft_targets.shape[0]
    print(f"Loaded {num_windows} windows from {args.teacher} cache.")
    
    # Prepare inputs and ground truth
    inputs, trues = [], []
    for i in range(num_windows):
        # x: [node, time]
        inputs.append(test_values[i : i + 12].T)
        trues.append(test_values[i + 12 : i + 24].T)
        
    x_test = torch.from_numpy(np.stack(inputs)) # [B, N, T]
    y_true = torch.from_numpy(np.stack(trues))  # [B, N, T]
    
    # DataLoader for Distillation (X -> SoftTarget)
    train_ds = torch.utils.data.TensorDataset(x_test, soft_targets)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    
    students = [args.student] if args.student != "all" else ["attn", "mlp"]
    all_results = []
    
    # Load existing results if any
    results_file = Path("analysis/results/rescue_stats.csv")
    if results_file.exists():
        existing_df = pd.read_csv(results_file)
        all_results = existing_df.to_dict('records')

    for student in students:
        print(f"\nTraining Student: {student} (Teacher: {args.teacher})")
        seed_nmaes = []
        for s in range(args.seeds):
            seed = 42 + s
            nmae = train_one_seed(args, student, train_loader, x_test, y_true, edge_index.to(device), device, seed)
            print(f"  Seed {seed}: nMAE = {nmae:.4f}")
            seed_nmaes.append(nmae)
        
        res = {
            "teacher": args.teacher,
            "student": student,
            "dataset": args.dataset,
            "windows": args.windows,
            "nmae_mean": np.mean(seed_nmaes),
            "nmae_std": np.std(seed_nmaes),
            "seeds": args.seeds,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Update or append
        found = False
        for i, r in enumerate(all_results):
            if r["teacher"] == args.teacher and r["student"] == student and r["dataset"] == args.dataset:
                all_results[i] = res
                found = True
                break
        if not found:
            all_results.append(res)
            
    pd.DataFrame(all_results).to_csv(results_file, index=False)
    print(f"\nResults saved to {results_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher", type=str, required=True, choices=["timesfm", "moirai"])
    parser.add_argument("--student", type=str, default="all", choices=["attn", "mlp", "all"])
    parser.add_argument("--dataset", type=str, default="acn-ev")
    parser.add_argument("--windows", type=int, default=1000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    
    main(parser.parse_args())
