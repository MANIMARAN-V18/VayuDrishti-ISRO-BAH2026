import os

for root, dirs, files in os.walk('.'):
    if 'venv' in root or '.git' in root or '__pycache__' in root:
        continue
    for f in files:
        if f.endswith(('.py', '.md', '.txt')):
            fpath = os.path.join(root, f)
            with open(fpath, 'r', encoding='utf-8', errors='ignore') as fp:
                for idx, line in enumerate(fp, 1):
                    lower = line.lower()
                    if 'impossib' in lower or 'physical consistency' in lower or 'physical-consistency' in lower:
                        clean_line = line.strip().encode('ascii', 'replace').decode('ascii')
                        print(f"{fpath}:{idx}: {clean_line}")

