"""
scripts/migrate_alerts_db.py
1. Relabels Alert ID 3 to 'Unverified (pre-fix: CO included)'.
2. Creates separate 'dry_run_log' table in data/alerts_history.db.
3. Moves all 'Dry Run' rows from 'alerts' to 'dry_run_log' so 'alerts' holds ONLY real alerts.
4. Synchronizes persistent CSVs: data/alerts_history.csv and data/dry_run_history.csv.
"""

import os
import sqlite3
import pandas as pd

DB_PATH = os.path.join("data", "alerts_history.db")
ALERTS_CSV_PATH = os.path.join("data", "alerts_history.csv")
DRY_RUN_CSV_PATH = os.path.join("data", "dry_run_history.csv")

def migrate():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    
    print("=" * 80)
    print("MIGRATING ALERTS DATABASE & RELABELING ALERT 3")
    print("=" * 80)
    
    # 1. Relabel alert 3
    cur.execute("""
        UPDATE alerts 
        SET review_status = 'Unverified (pre-fix: CO included)' 
        WHERE id = 3
    """)
    print("Updated Alert ID 3 review_status to 'Unverified (pre-fix: CO included)'")
    
    # 2. Create dry_run_log table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS dry_run_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_alert_id INTEGER,
            timestamp TEXT,
            district_or_station TEXT,
            city TEXT,
            state TEXT,
            aqi REAL,
            source TEXT,
            pollutants_info TEXT,
            email_status TEXT,
            review_status TEXT
        )
    """)
    
    # 3. Copy existing 'Dry Run' records into dry_run_log
    cur.execute("""
        INSERT INTO dry_run_log (original_alert_id, timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status)
        SELECT id, timestamp, district_or_station, city, state, aqi, source, pollutants_info, email_status, review_status
        FROM alerts
        WHERE email_status = 'Dry Run'
    """)
    moved_count = cur.rowcount
    print(f"Moved {moved_count} 'Dry Run' record(s) into 'dry_run_log' table.")
    
    # 4. Remove 'Dry Run' records from 'alerts' table
    cur.execute("DELETE FROM alerts WHERE email_status = 'Dry Run'")
    deleted_count = cur.rowcount
    print(f"Deleted {deleted_count} 'Dry Run' record(s) from 'alerts' table.")
    
    conn.commit()
    
    # 5. Verify tables
    cur.execute("SELECT COUNT(*) FROM alerts")
    real_alerts_count = cur.fetchone()[0]
    
    cur.execute("SELECT COUNT(*) FROM dry_run_log")
    dry_runs_count = cur.fetchone()[0]
    
    print(f"\nFinal SQLite Table Counts:")
    print(f"  - alerts (real alerts only): {real_alerts_count} rows")
    print(f"  - dry_run_log:              {dry_runs_count} rows")
    
    # 6. Synchronize CSVs
    df_alerts = pd.read_sql_query("SELECT * FROM alerts ORDER BY id", conn)
    df_alerts.to_csv(ALERTS_CSV_PATH, index=False)
    print(f"Synchronized {len(df_alerts)} rows to {ALERTS_CSV_PATH}")
    
    df_dry = pd.read_sql_query("SELECT * FROM dry_run_log ORDER BY id", conn)
    df_dry.to_csv(DRY_RUN_CSV_PATH, index=False)
    print(f"Synchronized {len(df_dry)} rows to {DRY_RUN_CSV_PATH}")
    
    print("\nVerification of First 5 Real Alerts in 'alerts' table:")
    for _, r in df_alerts.head(5).iterrows():
        print(f"  ID {r['id']:<3} | {r['timestamp']} | {r['district_or_station'][:30]:<30} | AQI={r['aqi']:<5} | status={r['email_status']} | review={r['review_status']}")
        
    conn.close()

if __name__ == "__main__":
    migrate()
