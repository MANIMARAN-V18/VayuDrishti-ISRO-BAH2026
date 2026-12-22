"""Read-only audit of the dashboard scan button, alert rules, and alerts database.

Never modifies any file or database, never makes network/SMTP calls, and never
prints API keys, passwords, or recipient email addresses.
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_PATH = ROOT / "app.py"
ALERT_PATH = ROOT / "alert_system.py"
DB_PATH = ROOT / "data" / "alerts_history.db"


def audit_code() -> None:
    app_lines = APP_PATH.read_text(encoding="utf-8").splitlines()
    alert_lines = ALERT_PATH.read_text(encoding="utf-8").splitlines()

    print("=== 1. SCAN BUTTON IN app.py ===")
    for idx, line in enumerate(app_lines, 1):
        if "SCAN ALL 594 DISTRICTS" in line:
            print(f"Scan button found at app.py:{idx}: {line.strip()}")
        if "log_alert(" in line and 2770 <= idx <= 2800:
            print(f"Calls log_alert at app.py:{idx}")
        if "compute_district_value(" in line and 2770 <= idx <= 2800:
            print(f"Calls compute_district_value at app.py:{idx}")

    print("\n=== 2. COOLDOWN KEY IN alert_system.py ===")
    for idx, line in enumerate(alert_lines, 1):
        if "target_key =" in line or "WHERE district_or_station =" in line:
            print(f"alert_system.py:{idx}: {line.strip()}")
    print("Example key (scan 1, 51 stations): 'Delhi District (51 stations)'")
    print("Example key (scan 2, 50 stations): 'Delhi District (50 stations)'")


def audit_database() -> None:
    print("\n=== 3. ALERTS DATABASE (READ-ONLY mode=ro) ===")
    if not DB_PATH.exists():
        print(f"Database not found at {DB_PATH}")
        return

    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in cur.fetchall()]
        print(f"Tables: {tables}")

        for tbl in tables:
            if not re.fullmatch(r"[A-Za-z0-9_]+", tbl):
                continue
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            count = cur.fetchone()[0]
            print(f"  {tbl}: {count} rows")

        if "alerts" not in tables:
            print("No 'alerts' table found.")
            return

        cur.execute("PRAGMA table_info(alerts)")
        cols = [row[1] for row in cur.fetchall()]
        print(f"Columns in 'alerts': {cols}")

        district_col = (
            "district"
            if "district" in cols
            else ("district_or_station" if "district_or_station" in cols else None)
        )
        required = ["id", district_col, "aqi", "timestamp", "email_status"]
        missing = [c for c in required if c is None or c not in cols]
        if missing:
            print(f"Missing expected columns: {missing}")

        select_cols = [c for c in ["id", district_col, "aqi", "timestamp", "email_status"] if c and c in cols]
        query = (
            f"SELECT {', '.join(select_cols)} FROM alerts "
            "WHERE timestamp LIKE '2026-10-30%' OR timestamp LIKE '30 Oct 2026%' "
            "ORDER BY id"
        )
        cur.execute(query)
        rows = cur.fetchall()
        print(f"Rows dated 2026-10-30 ({len(rows)} found):")
        for row in rows:
            print(" ", dict(zip(select_cols, row)))
    finally:
        conn.close()


if __name__ == "__main__":
    audit_code()
    audit_database()
