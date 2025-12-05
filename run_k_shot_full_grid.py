"""
Script para ejecutar el experimento k-shot completo
usando el pipeline modular del paquete llm_uncertainty_analysis.

No modifica nada de la lógica existente ni pisa los outputs anteriores:
genera un JSON nuevo con los resultados del grid k = [0, 1, 2, 3, 5].
"""

import json
from pathlib import Path

import numpy as np  # 👈 importante para convertir tipos NumPy

from llm_uncertainty_analysis.experiments import run_multi_model_icl_experiment


def make_json_serializable(obj):
    """
    Convierte recursivamente objetos que vienen como np.float32, np.int64,
    np.ndarray, etc., a tipos nativos de Python para que json.dump no falle.
    """
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(make_json_serializable(v) for v in obj)
    elif isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


def main():
    # 🔧 Parámetros del experimento k-shot
    model_ids = ["distilgpt2", "gpt2", "gpt2-medium"]
    k_values = [0, 1, 2, 3, 5]  # k-shot completo
    n_queries_per_config = 10   # mismo orden de magnitud que en la intermedia
    device = "cuda"             # usa "cpu" si no tienes GPU o si da problemas

    print("🚀 Ejecutando experimento k-shot completo...")
    print(f"Modelos: {model_ids}")
    print(f"k-values: {k_values}")
    print(f"Queries por configuración: {n_queries_per_config}")
    print(f"Device: {device}")

    results = run_multi_model_icl_experiment(
        model_ids=model_ids,
        n_examples_range=k_values,
        n_queries_per_config=n_queries_per_config,
        device=device,
    )

    # 🧹 Convertir todo a tipos serializables por JSON
    results_serializable = make_json_serializable(results)

    # 📂 Carpeta de salida (siguiendo tu estructura outputs/multi_model_icl/)
    out_dir = Path("outputs") / "multi_model_icl"
    out_dir.mkdir(parents=True, exist_ok=True)

    output_path = out_dir / "results_k_shot_grid.json"

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)

    print(f"✅ Resultados k-shot guardados en: {output_path}")


if __name__ == "__main__":
    main()
