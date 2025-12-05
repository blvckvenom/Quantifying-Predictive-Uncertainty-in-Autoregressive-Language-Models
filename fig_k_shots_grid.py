import json
import matplotlib.pyplot as plt
import os

# Ruta a los resultados (ajusta si es necesario)
RESULTS_GRID_PATH = r"C:\Users\verga\Documents\GitHub\Quantifying-Predictive-Uncertainty-in-Autoregressive-Language-Models\outputs\multi_model_icl\results_k_shot_grid.json"

with open(RESULTS_GRID_PATH, "r", encoding="utf-8") as f:
    grid = json.load(f)

k_values = grid["metadata"]["n_examples_range"]         # [0,1,2,3,5]
models = grid["metadata"]["model_ids"]                  # ['distilgpt2','gpt2','gpt2-medium']
categories = grid["metadata"]["categories"]             # ['factual','logical','creative']
results_by_model = grid["results_by_model"]



for cat in categories:
    plt.figure(figsize=(6, 4))
    
    for model_id in models:
        cat_res = results_by_model[model_id]["categories"][cat]
        mean_entropy = cat_res["mean_entropy"]          # lista en mismo orden que k_values
        std_entropy = cat_res["std_entropy"]
        
        plt.errorbar(
            k_values,
            mean_entropy,
            yerr=std_entropy,
            marker="o",
            linestyle="-",
            capsize=3,
            label=model_id,
        )
    
    plt.xlabel("Número de ejemplos en contexto (k)")
    plt.ylabel("Entropía promedio (bits)")
    plt.title(f"Entropía vs. k-shot por modelo ({cat})")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    
    # Guarda la figura como PNG
    out_path = os.path.join("fig", f"entropy_vs_k_{cat}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

print("Figuras guardadas en carpeta 'fig/'")
