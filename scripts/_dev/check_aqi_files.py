import os

files = os.listdir(r'E:\project\vayuDrishti')
aqi_files = [f for f in files if f.startswith('aqi_')]
print(f"Total aqi_ files: {len(aqi_files)}")
cities_in_aqi_files = set()
for f in aqi_files:
    # print sample
    cities_in_aqi_files.add(f.split('_')[-1].replace('.xlsx', ''))
print("Cities found in aqi_ files:", cities_in_aqi_files)

