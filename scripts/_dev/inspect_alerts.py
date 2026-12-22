import sqlite3
import pandas as pd

conn = sqlite3.connect('data/alerts_history.db')
df = pd.read_sql_query("SELECT * FROM alerts", conn)
print("Alerts DB records:")
print(df)
conn.close()

if pd.Series(['data/alerts_history.csv']).map(lambda x: pd.io.common.file_exists(x)).iloc[0]:
    df_csv = pd.read_csv('data/alerts_history.csv')
    print("\nAlerts CSV records:")
    print(df_csv)

