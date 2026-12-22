import json

with open(r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        content = str(obj.get('content', '')) + str(obj.get('tool_calls', ''))
        if 'alert_system.py' in content and 'dry-run' in content:
            print(f"Step {obj.get('step_index')}: {content[:300]}...\n")

