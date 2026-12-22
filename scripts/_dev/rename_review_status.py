import sqlite3
import pandas as pd
import os

DB_PATH = os.path.join("data", "alerts_history.db")
CSV_PATH = os.path.join("data", "alerts_history.csv")

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()

# Rename review_status = 'Verified' to 'Auto-checked'
cur.execute("UPDATE alerts SET review_status = 'Auto-checked' WHERE review_status = 'Verified'")
conn.commit()

df_db = pd.read_sql_query("SELECT id, district_or_station, email_status, review_status FROM alerts", conn)
print("Updated SQLite review_status counts:")
print(df_db["review_status"].value_counts())
conn.close()

if os.path.exists(CSV_PATH):
    df_csv = pd.read_csv(CSV_PATH)
    if "review_status" in df_csv.columns:
        df_csv.loc[df_csv["review_status"] == "Verified", "review_status"] = "Auto-checked"
        df_csv.to_csv(CSV_PATH, index=False)
        print("\nUpdated CSV review_status counts:")
        print(df_csv["review_status"].value_counts())

