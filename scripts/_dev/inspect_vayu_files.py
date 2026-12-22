import os
import glob
import pandas as pd

files = os.listdir(r'E:\project\vayuDrishti')
print("Total files in E:\\project\\vayuDrishti:", len(files))

csv_files = [f for f in files if f.endswith('.csv')]
print("CSV files:", csv_files)

# Check daily_master.csv vs daily_master_15city.csv
dm_path = r'E:\project\vayuDrishti\daily_master.csv'
if os.path.exists(dm_path):
    dm = pd.read_csv(dm_path)
    print("daily_master.csv shape:", dm.shape, "cities:", dm['City'].unique())

dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')
print("daily_master_15city cities and counts:")
print(dm15['City'].value_counts())

