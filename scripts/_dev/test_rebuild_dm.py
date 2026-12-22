import pandas as pd
import numpy as np

hm = pd.read_csv(r'E:\project\vayuDrishti\hourly_master.csv')
dm = pd.read_csv(r'E:\project\vayuDrishti\daily_master.csv')
dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')

# check aggregation of hm by City and Date
print("hm Date dtype:", hm['Date'].dtype)
print("dm Date dtype:", dm['Date'].dtype)

# Group hm by City and Date
hm_daily = hm.groupby(['City', 'Date'])['AQI'].mean().reset_index()
hm_daily.rename(columns={'AQI': 'AQI_avg'}, inplace=True)
hm_daily['AQI_avg'] = hm_daily['AQI_avg'].round(2)

print("hm_daily shape:", hm_daily.shape)
print("dm shape:", dm.shape)

# Compare hm_daily with dm
merged = pd.merge(dm, hm_daily, on=['City', 'Date'], suffixes=('_dm', '_hm'))
print("Merged with dm rows:", len(merged))
diff = np.abs(merged['AQI_avg_dm'] - merged['AQI_avg_hm'])
print("Max diff with dm:", diff.max())
print("Mismatches (> 0.01):", (diff > 0.01).sum())

# Now check dm vs dm15 for the 10 cities:
dm15_10 = dm15[dm15['City'].isin(dm['City'].unique())]
print("dm15 10 cities shape:", dm15_10.shape)
merged15 = pd.merge(dm, dm15_10, on=['City', 'Date'], suffixes=('_dm', '_dm15'))
print("Merged dm with dm15 rows:", len(merged15))
diff15 = np.abs(merged15['AQI_avg_dm'] - merged15['AQI_avg_dm15'])
print("Max diff dm vs dm15:", diff15.max())
print("Mismatches dm vs dm15 (> 0.01):", (diff15 > 0.01).sum())

