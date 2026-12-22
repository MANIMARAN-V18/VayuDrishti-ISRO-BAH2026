import sqlite3
import pandas as pd

conn = sqlite3.connect('data/alerts_history.db')
cur = conn.cursor()
cur.execute("SELECT * FROM alerts WHERE id = 3")
row = cur.fetchone()
col_names = [description[0] for description in cur.description]
conn.close()

print("Alert 3 SQLite details:")
for col, val in zip(col_names, row):
    print(f"  {col}: {val}")

df_csv = pd.read_csv('data/alerts_history.csv')
alert3_csv = df_csv[df_csv['id'] == 3]
print("\nAlert 3 CSV details:")
print(alert3_csv.to_dict(orient='records'))

