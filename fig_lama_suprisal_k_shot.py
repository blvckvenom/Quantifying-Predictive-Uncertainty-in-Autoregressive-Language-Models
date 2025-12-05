import json
import matplotlib.pyplot as plt
import os

LAMA_PATH = r"C:\Users\verga\Documents\GitHub\Quantifying-Predictive-Uncertainty-in-Autoregressive-Language-Models\outputs\multi_model_icl\results_lama_surprisal_k_shot.json"

with open(LAMA_PATH, "r", encoding="utf-8") as f:
    lama = json.load(f)

k_values = lama["k_values"]            # [0,1,2,3,5]
models = lama["models"]                # ['distilgpt2','gpt2','gpt2-medium']
per_model = lama["per_model"]


plt.figure(figsize=(6, 4))

for model_id in models:
    model_res = per_model[model_id]["per_k"]
    
    mean_list = []
    std_list = []
    
    for k in k_values:
        k_str = str(k)
        summary = model_res[k_str]["summary"]
        mean_list.append(summary["mean_surprisal_media_bits"])
        std_list.append(summary["std_surprisal_media_bits"])
    
    plt.errorbar(
        k_values,
        mean_list,
        yerr=std_list,
        marker="o",
        linestyle="-",
        capsize=3,
        label=model_id,
    )

plt.xlabel("Número de ejemplos en contexto (k)")
plt.ylabel("Surprisal promedio (bits)")
plt.title("Surprisal promedio en LAMA vs. k-shot (por modelo)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()

out_path = os.path.join("fig", "lama_surprisal_vs_k.png")
plt.savefig(out_path, dpi=300)
plt.close()

print("Figura guardada en:", out_path)
