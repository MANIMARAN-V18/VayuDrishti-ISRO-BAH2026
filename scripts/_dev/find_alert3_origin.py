import json

with open(r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        obj = json.loads(line)
        content = str(obj.get('content', '')) + str(obj.get('tool_calls', ''))
        if 'Visakhapatnam' in content or 'GVM Corporation' in content or 'alert_system.py' in content and '11:31' in content:
            print(f"Step {obj.get('step_index')}: {content[:350]}...\n")

