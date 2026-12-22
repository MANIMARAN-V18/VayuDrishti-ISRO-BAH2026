import pandas as pd

dm = pd.read_csv('data/daily_master.csv')
print("data/daily_master.csv shape:", dm.shape)
print("data/daily_master.csv columns:", dm.columns.tolist())
print("data/daily_master.csv cities:", dm['City'].unique())
print(dm.head(3))

