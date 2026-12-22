import os

with open('app.py', 'r', encoding='utf-8', errors='ignore') as fp:
    for idx, line in enumerate(fp, 1):
        if 'physical' in line.lower() or 'impossib' in line.lower():
            print(f"{idx}: {line.strip().encode('ascii', 'replace').decode('ascii')}")

