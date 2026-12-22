import json

with open(r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        if obj.get('step_index') in [2763, 2764, 2765, 2783]:
            print(f"Step {obj.get('step_index')} ({obj.get('type')}):")
            print(obj.get('content', '')[:1000])
            print("=" * 60)

