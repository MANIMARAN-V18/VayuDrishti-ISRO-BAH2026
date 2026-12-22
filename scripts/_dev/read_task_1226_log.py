import os

log_path = r'C:\Users\MANIMARAN\.gemini\antigravity\brain\6fc2cedb-ba6c-4cbf-a03e-b55d3cdd4f85\.system_generated\tasks\task-1226.log'
if os.path.exists(log_path):
    with open(log_path, 'r', encoding='utf-8') as f:
        print("task-1226.log content:")
        print(f.read())
else:
    print("task-1226.log does not exist.")

