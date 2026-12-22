import pandas as pd

dm_tab = pd.read_csv('data/daily_master.csv', sep='\t')
dm15 = pd.read_csv(r'E:\project\vayuDrishti\daily_master_15city.csv')

print("dm_tab head:")
print(dm_tab.head(3))
print("dm15 head:")
print(dm15.head(3))
print("dm_tab Date format:", dm_tab['Date'].iloc[0])
print("dm15 Date format:", dm15['Date'].iloc[0])

