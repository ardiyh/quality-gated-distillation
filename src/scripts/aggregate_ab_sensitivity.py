import re
import json
from pathlib import Path

datasets = {"ecl": "ecl", "acn-ev": "acnev"}
alphas = [0.1, 0.5, 1.0]
betas  = [0.0, 0.05, 0.1, 0.5]

results = {}
for ds_label, ds_slug in datasets.items():
    results[ds_label] = {}
    for alpha in alphas:
        for beta in betas:
            tag = f"ab_a{alpha}_b{beta}"
            log = Path(f"/tmp/ablation_{ds_slug}_{tag}.log")
            if not log.exists():
                results[ds_label][tag] = "MISSING"
                continue
            text = log.read_text(errors="ignore")
            matches = re.findall(r"nMAE[:\s=]+([0-9.]+)", text, flags=re.I)
            results[ds_label][tag] = float(matches[-1]) if matches else "N/A"

out_path = Path("results/ab_sensitivity.json")
out_path.write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))

print("\n=== α/β Grid: ECL nMAE ===")
print(f"{'β →':>10}", end="")
for b in betas:
    print(f"  β={b:.2f}", end="")
print()
for a in alphas:
    print(f"α={a:.1f}  ", end="")
    for b in betas:
        tag = f"ab_a{a}_b{b}"
        v = results["ecl"].get(tag, "?")
        print(f"  {float(v)*100:.2f}%" if isinstance(v, float) else f"  {'N/A':>6}", end="")
    print()

print("\n=== α/β Grid: ACN-EV nMAE ===")
print(f"{'β →':>10}", end="")
for b in betas:
    print(f"  β={b:.2f}", end="")
print()
for a in alphas:
    print(f"α={a:.1f}  ", end="")
    for b in betas:
        tag = f"ab_a{a}_b{b}"
        v = results["acn-ev"].get(tag, "?")
        print(f"  {float(v)*100:.2f}%" if isinstance(v, float) else f"  {'N/A':>6}", end="")
    print()
