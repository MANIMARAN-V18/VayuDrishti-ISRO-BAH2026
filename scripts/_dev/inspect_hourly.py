import pandas as pd
import numpy as np

hm = pd.read_csv(r'E:\project\vayuDrishti\hourly_master.csv')
print('hourly_master shape:', hm.shape)
print('hourly_master columns:', hm.columns.tolist())
print(hm.head(3))

dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')
print('daily_master_15city shape:', dm15.shape)
print('daily_master_15city columns:', dm15.columns.tolist())
print(dm15.head(3))

print('Cities in hm:', hm['City'].unique())
print('Cities in dm15:', dm15['City'].unique())

