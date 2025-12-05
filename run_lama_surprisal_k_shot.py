import sys
sys.stdout.reconfigure(encoding="utf-8")

import json
import random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Usamos tu loader ya existente
from load_real_datasets import load_lama_dataset


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_k_shot_prompt(
    all_examples: List[Dict[str, Any]],
    query_idx: int,
    k: int,
) -> (str, str):
    """
    Construye un prompt estilo QA con k ejemplos de LAMA (few-shot)
    + la consulta objetivo.

    Formato:

    Q: <prompt_1>
    A: <answer_1>

    ...

    Q: <prompt_query>
    A:
    """
    query = all_examples[query_idx]
    query_prompt = query["prompt"]
    query_answer = query["answer"]

    if k == 0:
        # Prompt puro con la pregunta de LAMA
        prompt = f"Q: {query_prompt}\nA:"
        return prompt, query_answer

    # Elegir k ejemplos distintos del query
    indices = list(range(len(all_examples)))
    indices.remove(query_idx)
    support_indices = random.sample(indices, k=min(k, len(indices)))

    parts = []
    for idx in support_indices:
        ex = all_examples[idx]
        parts.append(f"Q: {ex['prompt']}\nA: {ex['answer']}\n")

    # Último bloque: la consulta que queremos evaluar
    parts.append(f"Q: {query_prompt}\nA:")

    prompt = "\n".join(parts)
    return prompt, query_answer


def compute_answer_surprisal_bits(
    model,
    tokenizer,
    prompt: str,
    answer: str,
    device: torch.device,
) -> Dict[str, float]:
    """
    Calcula la surprisal de la respuesta de LAMA dada la prob. de tokens
    del modelo autoregresivo.

    - Construye input = prompt + " " + answer
    - Calcula la log-prob de cada token de la respuesta
    - Devuelve:
        * surprisal_total_bits = -log2 P(answer | prompt)
        * surprisal_media_bits = surprisal_total_bits / n_tokens_respuesta
    """
    # Codificamos prompt y respuesta por separado
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    # Agregamos un espacio inicial para que se “pegue” bien al prompt
    answer_ids = tokenizer.encode(" " + answer, add_special_tokens=False)

    # Secuencia completa
    input_ids = prompt_ids + answer_ids
    input_ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        outputs = model(input_ids_tensor)
        logits = outputs.logits  # [1, seq_len, vocab_size]

    log_probs = torch.log_softmax(logits, dim=-1)

    # GPT2 predice token t usando logits en posicion t-1
    # Queremos la log-prob de cada token de la respuesta
    start = len(prompt_ids)  # primer índice de la respuesta en input_ids
    end = len(input_ids)

    token_logprobs = []

    for pos in range(start, end):
        token_id = input_ids[pos]
        # logits para predecir este token = logits en pos-1
        prev_pos = pos - 1
        token_lp = log_probs[0, prev_pos, token_id].item()  # float
        token_logprobs.append(token_lp)

    # log-prob total (base e)
    logprob_total = float(sum(token_logprobs))
    # surprisal en bits = -log2 P
    surprisal_total_bits = -logprob_total / np.log(2.0)

    n_tokens_answer = max(len(answer_ids), 1)
    surprisal_media_bits = surprisal_total_bits / n_tokens_answer

    return {
        "surprisal_total_bits": float(surprisal_total_bits),
        "surprisal_media_bits": float(surprisal_media_bits),
        "n_answer_tokens": float(n_tokens_answer),
    }


def run_lama_surprisal_experiment():
    print("=" * 70)
    print("LAMA SURPRISAL k-SHOT EXPERIMENT (FACTUAL ONLY)")
    print("=" * 70)

    set_seed(42)

    # Config general
    MODELS = ["distilgpt2", "gpt2", "gpt2-medium"]
    K_VALUES = [0, 1, 2, 3, 5]
    N_EXAMPLES = 100  # puedes subir a 200/300 si quieres más robustez
    OUTPUT_PATH = Path("results_lama_surprisal_k_shot.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1) Cargar LAMA factual
    print("\n[Carga] LAMA (FACTUAL)")
    lama_examples = load_lama_dataset(n_samples=1000)

    # Filtrar por si acaso
    lama_examples = [
        ex for ex in lama_examples
        if ex.get("category", "factual") == "factual"
           and ex.get("prompt")
           and ex.get("answer")
    ]

    print(f"Total ejemplos LAMA factuales disponibles: {len(lama_examples)}")

    # Sub-muestreo para este experimento
    if len(lama_examples) > N_EXAMPLES:
        indices = list(range(len(lama_examples)))
        random.shuffle(indices)
        indices = indices[:N_EXAMPLES]
        lama_examples = [lama_examples[i] for i in indices]

    print(f"Ejemplos usados en este experimento: {len(lama_examples)}")

    results = {
        "task": "lama_surprisal_k_shot",
        "models": MODELS,
        "k_values": K_VALUES,
        "n_examples": len(lama_examples),
        "device": str(device),
        "seed": 42,
        "per_model": {},
    }

    # 2) Loop por modelo
    for model_name in MODELS:
        print("\n" + "=" * 70)
        print(f"MODEL: {model_name}")
        print("=" * 70)

        print(f"Cargando modelo '{model_name}'...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.to(device)
        model.eval()

        model_results = {"per_k": {}}

        # 3) Loop por k
        for k in K_VALUES:
            print(f"\n--- k = {k} ---")
            per_example = []
            surprisal_vals = []

            for idx in range(len(lama_examples)):
                ex = lama_examples[idx]
                prompt, answer = build_k_shot_prompt(lama_examples, idx, k)

                metrics = compute_answer_surprisal_bits(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    answer=answer,
                    device=device,
                )

                per_example.append({
                    "index": int(idx),
                    "prompt": ex["prompt"],
                    "answer": ex["answer"],
                    "surprisal_total_bits": metrics["surprisal_total_bits"],
                    "surprisal_media_bits": metrics["surprisal_media_bits"],
                    "n_answer_tokens": metrics["n_answer_tokens"],
                })
                surprisal_vals.append(metrics["surprisal_media_bits"])

            surprisal_arr = np.array(surprisal_vals, dtype=float)
            summary = {
                "mean_surprisal_media_bits": float(np.mean(surprisal_arr)),
                "std_surprisal_media_bits": float(np.std(surprisal_arr)),
                "min_surprisal_media_bits": float(np.min(surprisal_arr)),
                "max_surprisal_media_bits": float(np.max(surprisal_arr)),
                "n_examples": int(len(per_example)),
            }

            print(
                f"  k={k}: "
                f"H_media = {summary['mean_surprisal_media_bits']:.3f} "
                f"+/- {summary['std_surprisal_media_bits']:.3f} bits/token"
            )

            model_results["per_k"][str(k)] = {
                "summary": summary,
                "examples": per_example,
            }

        results["per_model"][model_name] = model_results

        # Liberar memoria de GPU entre modelos
        del model
        del tokenizer
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 4) Guardar resultados en JSON
    print("\n" + "=" * 70)
    print("GUARDANDO RESULTADOS")
    print("=" * 70)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"✅ Resultados guardados en: {OUTPUT_PATH.resolve()}")


if __name__ == "__main__":
    run_lama_surprisal_experiment()
