import json

with open('experiments/language_model_finetuning/reports/PHASE_3_1_RAW_OUTPUT_COMPARISON.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

for item in data:
    if item['category'] in ['tool_selection', 'error_recovery']:
        print(f"=== Task ID: {item['task_id']} ({item['category']}) ===")
        print(f"Base: {item['base_model']['score']} | Adapter: {item['fine_tuned_adapter']['score']}")
        print(f"Base Notes: {item['base_model']['notes']}")
        print("Base Output:\n" + item['base_model']['output'])
        print("Adapter Output:\n" + item['fine_tuned_adapter']['output'])
        print("="*60)
