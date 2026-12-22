import sqlite3
import pandas as pd

conn = sqlite3.connect('data/alerts_history.db')
df = pd.read_sql_query("SELECT id, timestamp, district_or_station, aqi, email_status, review_status FROM alerts WHERE id IN (1, 2, 3)", conn)
print("Alerts 1-3:")
print(df)
conn.close()

