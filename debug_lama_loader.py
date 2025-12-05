from load_real_datasets import load_lama_dataset

def main():
    examples = load_lama_dataset(n_samples=5)
    print("\n=== RESUMEN DESDE debug_lama_loader ===")
    print(f"Total de ejemplos devueltos: {len(examples)}")
    print("Primer ejemplo:")
    print(examples[0])

if __name__ == "__main__":
    main()
