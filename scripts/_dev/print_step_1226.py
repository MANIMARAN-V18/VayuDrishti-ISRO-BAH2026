import json

with open(r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        idx = obj.get('step_index')
        if idx in range(1220, 1231):
            calls = obj.get('tool_calls', [])
            print(f"Step {idx} calls: {calls}")

