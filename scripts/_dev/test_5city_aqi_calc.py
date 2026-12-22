import sys
sys.path.append('.')
import pandas as pd
import numpy as np
from cpcb_live_api import calculate_cpcb_subindex_aqi

dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')
dp = pd.read_csv('data/daily_pollutants.csv')

for city in ['Guwahati', 'Thiruvananthapuram', 'Dehradun', 'Jodhpur', 'Raipur']:
    sub_dm = dm15[dm15['City'] == city].copy()
    sub_dp = dp[dp['City'] == city].copy()
    merged = pd.merge(sub_dm, sub_dp, on=['City', 'Date'])
    
    # Calculate AQI from pollutants
    calc_aqis = []
    for _, row in merged.iterrows():
        res = calculate_cpcb_subindex_aqi(
            pm25=row['PM2.5'],
            pm10=row['PM10'],
            no2=row['NO2'],
            so2=row['SO2'],
            co=row['CO']
        )
        calc_aqis.append(res if res is not None else np.nan)
    
    merged['calc_aqi'] = calc_aqis
    diff = np.abs(merged['AQI_avg'] - merged['calc_aqi'])
    print(f"{city}: merged {len(merged)} rows. Mean diff: {diff.mean():.4f}, Max diff: {diff.max():.4f}, Min diff: {diff.min():.4f}")
    print(merged[['Date', 'AQI_avg', 'calc_aqi', 'PM2.5', 'PM10']].head(3))

