import json
import pandas as pd

with open(r"C:\Users\verga\Documents\GitHub\Quantifying-Predictive-Uncertainty-in-Autoregressive-Language-Models\outputs\multi_model_icl\results_k_shot_grid.json", "r", encoding="utf-8") as f:
    grid = json.load(f)

k_values = grid["metadata"]["n_examples_range"]
models = grid["metadata"]["model_ids"]
categories = grid["metadata"]["categories"]
results_by_model = grid["results_by_model"]

rows = []

for model_id in models:
    for cat in categories:
        cat_res = results_by_model[model_id]["categories"][cat]
        mean_entropy = cat_res["mean_entropy"]
        delta_h = cat_res["delta_h"]
        percent_reduction = cat_res["percent_reduction"]
        
        for k, H, dH, pct in zip(k_values, mean_entropy, delta_h, percent_reduction):
            rows.append({
                "model": model_id,
                "category": cat,
                "k": k,
                "mean_entropy": H,
                "delta_H": dH,
                "percent_reduction": pct,
            })

df = pd.DataFrame(rows)
df.to_csv("entropy_kshot_summary.csv", index=False)
print("Tabla guardada en entropy_kshot_summary.csv")
