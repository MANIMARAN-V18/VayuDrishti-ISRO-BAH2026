import sys
import os
sys.path.insert(0, 'scripts')
from inspect_raw_cpcb_excel import parse_xlsx_sheet

def check_raw_city_day(xlsx_path, date_prefix, city_name):
    print(f"\n=======================================================")
    print(f"RAW CPCB EXCEL AUDIT: {city_name} on {date_prefix}")
    print(f"Source file: {os.path.basename(xlsx_path)}")
    print(f"=======================================================")
    
    rows = parse_xlsx_sheet(xlsx_path)
    header = rows[10]
    print(f"Header columns: {header}")
    co_idx = header.index("CO") if "CO" in header else -1
    print(f"CO column index: {co_idx}")

    matching_rows = []
    for r in rows[11:]:
        if len(r) > 0 and r[0].startswith(date_prefix):
            matching_rows.append(r)

    print(f"Total 15-minute intervals for {date_prefix}: {len(matching_rows)}")
    co_values = []
    for r in matching_rows:
        val = r[co_idx] if len(r) > co_idx else "EMPTY"
        co_values.append(val)

    print(f"Sample raw rows (first 10 intervals of the day):")
    for r in matching_rows[:10]:
        print(f"  {r[0]} | PM2.5: {r[2] if len(r)>2 else ''} | PM10: {r[3] if len(r)>3 else ''} | NO2: {r[4] if len(r)>4 else ''} | SO2: {r[5] if len(r)>5 else ''} | CO: '{r[co_idx] if len(r)>co_idx else ''}'")

    val_counts = {}
    for v in co_values:
        val_counts[v] = val_counts.get(v, 0) + 1

    print(f"\nDistribution of CO values across all {len(co_values)} intervals for {date_prefix}:")
    for val, count in val_counts.items():
        print(f"  Value: {repr(val)} -> Count: {count} ({count/len(co_values)*100:.1f}%)")

if __name__ == "__main__":
    # Guwahati: 2024-03-01 -> daily_combined has CO=0.0
    check_raw_city_day("E:/project/vayuDrishti/RealTimeReport_1789853029314.xlsx", "01-03-2024", "Guwahati")
    
    # Thiruvananthapuram: 2024-03-26 -> daily_combined has CO=0.0
    check_raw_city_day("E:/project/vayuDrishti/RealTimeReport_1789853076686.xlsx", "26-03-2024", "Thiruvananthapuram")
    
    # Raipur: 2024-04-01 -> daily_combined has CO=0.0
    check_raw_city_day("E:/project/vayuDrishti/RealTimeReport_1789853207870.xlsx", "01-04-2024", "Raipur")

