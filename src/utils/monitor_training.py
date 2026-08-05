"""
Monitor training progress by plotting loss curve from log file.
Can be run while training is still in progress.

Usage:
    python monitor_training.py logs/train_teacher_v2_metr-la.log
    python monitor_training.py logs/train_teacher_v2_metr-la.log --save  # save PNG instead of showing
"""

import re
import sys
import os
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_log(log_path):
    """Parse training log to extract epoch metrics."""
    results = []
    
    with open(log_path) as f:
        for line in f:
            # Match: Epoch X/Y | Train Loss: 0.123 | Val Loss: 0.456 | Val MAE: 7.89 | Time: 12.3s
            match = re.search(
                r'Epoch\s+(\d+)/(\d+)\s*\|\s*Train Loss:\s*([\d.]+)\s*\|\s*'
                r'Val Loss:\s*([\d.]+)\s*\|\s*Val MAE:\s*([\d.]+)',
                line
            )
            if match:
                results.append({
                    "epoch": int(match.group(1)),
                    "total_epochs": int(match.group(2)),
                    "train_loss": float(match.group(3)),
                    "val_loss": float(match.group(4)),
                    "val_mae": float(match.group(5)),
                })
            
            # Check for saved model
            save_match = re.search(r'Saved best model \(val_loss=([\d.]+)\)', line)
            if save_match and results:
                results[-1]["saved"] = True
    
    return results


def plot_training(results, log_path, save_path=None):
    """Plot training & validation loss + MAE."""
    if not results:
        print("No epoch data found in log file.")
        return
    
    epochs = [r["epoch"] for r in results]
    train_loss = [r["train_loss"] for r in results]
    val_loss = [r["val_loss"] for r in results]
    val_mae = [r["val_mae"] for r in results]
    total = results[0]["total_epochs"]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curve
    ax1.plot(epochs, train_loss, 'b-o', label='Train Loss', markersize=4, alpha=0.8)
    ax1.plot(epochs, val_loss, 'r-s', label='Val Loss', markersize=4, alpha=0.8)
    
    # Mark best model saves
    for r in results:
        if r.get("saved"):
            ax1.axvline(x=r["epoch"], color='green', linestyle='--', alpha=0.3)
    
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (MSE)")
    ax1.set_title(f"Training Progress ({len(epochs)}/{total} epochs)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # MAE curve
    ax2.plot(epochs, val_mae, 'g-^', label='Val MAE', markersize=5, alpha=0.8, linewidth=2)
    best_mae = min(val_mae)
    best_epoch = epochs[val_mae.index(best_mae)]
    ax2.axhline(y=best_mae, color='red', linestyle='--', alpha=0.5, label=f'Best: {best_mae:.4f} (ep{best_epoch})')
    
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MAE ↓")
    ax2.set_title(f"Validation MAE (Best: {best_mae:.4f})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    log_name = os.path.basename(log_path)
    fig.suptitle(f"Training Monitor: {log_name}", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        # Default: save next to log file
        out = log_path.replace('.log', '_curve.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f"Saved: {out}")
    
    plt.close()
    
    # Print summary
    print(f"\n{'='*50}")
    print(f"Progress: {len(epochs)}/{total} epochs")
    print(f"Best Val MAE: {best_mae:.4f} (epoch {best_epoch})")
    print(f"Last Val MAE: {val_mae[-1]:.4f}")
    print(f"Last Train Loss: {train_loss[-1]:.6f}")
    print(f"Last Val Loss: {val_loss[-1]:.6f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monitor training progress")
    parser.add_argument("log_file", type=str, help="Path to training log file")
    parser.add_argument("--save", type=str, default=None, help="Custom save path for plot")
    args = parser.parse_args()
    
    if not os.path.exists(args.log_file):
        print(f"Log file not found: {args.log_file}")
        sys.exit(1)
    
    results = parse_log(args.log_file)
    plot_training(results, args.log_file, args.save)
