import json
from pathlib import Path

sum_file = Path("experiments/image_generation/outputs/benchmark/benchmark_summary.json")
with open(sum_file, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"Total benchmark prompts: {data['total_prompts']}")
print(f"Total run time: {data['total_duration_seconds']:.1f}s ({data['total_duration_seconds']/60:.2f} min)")
print(f"Overall Avg Base Time: {data['avg_base_time_seconds']:.2f}s")
print(f"Overall Avg LoRA Time: {data['avg_adapter_time_seconds']:.2f}s")
print(f"Peak VRAM: {data['max_peak_vram_mb']:.1f} MB")
print()

categories = {}
for r in data["results"]:
    cat = r["category"]
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(r)

print("| Category | Prompt ID | Base Time | LoRA Time | Peak VRAM |")
print("|---|---|---|---|---|")
for cat, items in categories.items():
    for item in items:
        print(f"| {cat} | `{item['id']}` | {item['base_time_s']:.1f}s | {item['adapter_time_s']:.1f}s | {item['adapter_peak_vram_mb']:.1f} MB |")

print()
print("Per-category averages:")
for cat, items in categories.items():
    avg_b = sum(i["base_time_s"] for i in items) / len(items)
    avg_a = sum(i["adapter_time_s"] for i in items) / len(items)
    print(f"- **{cat}**: Base {avg_b:.1f}s, Adapter {avg_a:.1f}s")
