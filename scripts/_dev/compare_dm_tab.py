import pandas as pd
import numpy as np

dm_tab = pd.read_csv('data/daily_master.csv', sep='\t')
print("data/daily_master.csv shape with tab:", dm_tab.shape)
print("data/daily_master.csv columns:", dm_tab.columns.tolist())
print("Cities:", dm_tab['City'].unique())

dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')
print("dm15 shape:", dm15.shape)

# Compare dm_tab with dm15
merged = pd.merge(dm_tab, dm15, on=['City', 'Date'], suffixes=('_tab', '_15'))
print("Merged rows:", len(merged))
diff = np.abs(merged['AQI_avg_tab'] - merged['AQI_avg_15'])
print("Max diff:", diff.max())
print("Mismatches (> 0.01):", (diff > 0.01).sum())

