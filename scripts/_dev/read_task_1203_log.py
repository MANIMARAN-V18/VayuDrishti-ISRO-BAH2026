import json
import os

log_path = r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\tasks\task-1203.log'
if os.path.exists(log_path):
    with open(log_path, 'r', encoding='utf-8') as f:
        print("task-1203.log content:")
        print(f.read())
else:
    print("task-1203.log does not exist on disk, checking transcript...")
    with open(r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\logs\transcript.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            obj = json.loads(line)
            if obj.get('step_index') in [1221, 1222, 1223, 1224]:
                print(f"Step {obj.get('step_index')}: {str(obj)[:1000]}")

