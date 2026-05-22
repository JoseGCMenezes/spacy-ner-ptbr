import json

with open("metrics.json") as f:
    metrics = json.load(f)

print("=== RESULTADOS NER ===\n")
print(f"{'':12} {'P':>8} {'R':>8} {'F1':>8}")
print("-" * 40)

for ent, scores in metrics["ents_per_type"].items():
    print(f"{ent:<12} {scores['p']*100:>8.2f} {scores['r']*100:>8.2f} {scores['f']*100:>8.2f}")

print("-" * 40)
print(f"{'TOTAL':<12} {metrics['ents_p']*100:>8.2f} {metrics['ents_r']*100:>8.2f} {metrics['ents_f']*100:>8.2f}")