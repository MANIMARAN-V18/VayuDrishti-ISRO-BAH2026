import os
files = os.listdir(r'E:\project\vayuDrishti')
aqi_files = [f for f in files if f.startswith('aqi_')]
for f in sorted(aqi_files):
    print(f)

