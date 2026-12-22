import os
import pandas as pd

files = os.listdir(r'E:\project\vayuDrishti')
for city in ['guwahati', 'thiruvananthapuram', 'dehradun', 'jodhpur', 'raipur']:
    matching = [f for f in files if city in f.lower()]
    print(f"Files for {city}: {len(matching)}")
    for m in matching:
        print("  ", m)

