import os
import pandas as pd
import zipfile
import xml.etree.ElementTree as ET

dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')
print("dm15 cities:", dm15['City'].unique())

for city in ['Guwahati', 'Thiruvananthapuram', 'Dehradun', 'Jodhpur', 'Raipur']:
    sub = dm15[dm15['City'] == city]
    print(f"{city}: {len(sub)} rows, AQI_avg min={sub['AQI_avg'].min()}, max={sub['AQI_avg'].max()}, head 3:")
    print(sub.head(3))

