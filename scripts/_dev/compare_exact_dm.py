import pandas as pd
import numpy as np

dm_data = pd.read_csv('data/daily_master.csv', sep='\t')
dm_15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')

print("dm_data shape:", dm_data.shape)
print("dm_15 shape:", dm_15.shape)

dm_data['Date_std'] = pd.to_datetime(dm_data['Date']).dt.strftime('%Y-%m-%d')
dm_15['Date_std'] = pd.to_datetime(dm_15['Date']).dt.strftime('%Y-%m-%d')

merged = pd.merge(dm_data, dm_15, on=['City', 'Date_std'], suffixes=('_data', '_15'))
print("Merged rows:", len(merged))

# Compare AQI_avg
diff = np.abs(merged['AQI_avg_data'] - merged['AQI_avg_15'])
print("Max diff:", diff.max())
print("Number of differences > 1e-4:", (diff > 1e-4).sum())
print("NaN count in data:", merged['AQI_avg_data'].isna().sum(), "in 15:", merged['AQI_avg_15'].isna().sum())
nan_match = (merged['AQI_avg_data'].isna() == merged['AQI_avg_15'].isna()).all()
print("NaN patterns match exactly:", nan_match)

