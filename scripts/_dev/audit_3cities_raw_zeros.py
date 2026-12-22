import os
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter

def parse_excel_rows(xlsx_path):
    with zipfile.ZipFile(xlsx_path, 'r') as z:
        # Load shared strings
        shared_strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in tree.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si'):
                texts = [t.text for t in si.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t') if t.text]
                shared_strings.append("".join(texts))
        
        # Parse sheet1.xml
        sheet_tree = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        rows = []
        for row_el in sheet_tree.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row'):
            cells = []
            for c_el in row_el.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c'):
                val_el = c_el.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                c_type = c_el.get('t')
                val = ""
                if val_el is not None and val_el.text:
                    if c_type == 's':
                        idx = int(val_el.text)
                        val = shared_strings[idx] if idx < len(shared_strings) else ""
                    else:
                        val = val_el.text
                cells.append(val)
            rows.append(cells)
    return rows

def audit_city_days(city_name, xlsx_path, target_dates):
    print("=" * 80)
    print(f"AUDITING RAW CPCB EXCEL: {city_name.upper()}")
    print(f"File: {os.path.basename(xlsx_path)}")
    print("=" * 80)
    
    if not os.path.exists(xlsx_path):
        print(f"File not found: {xlsx_path}")
        return
        
    rows = parse_excel_rows(xlsx_path)
    if not rows:
        print("No rows found!")
        return
        
    # Find header row
    header = None
    header_idx = 0
    for i, r in enumerate(rows[:20]):
        r_str = " ".join(r).lower()
        if "from date" in r_str or "to date" in r_str or "co" in r_str or "date" in r_str:
            header = r
            header_idx = i
            break
            
    if header is None:
        header = rows[0]
        header_idx = 0
        
    print(f"Header row (index {header_idx}): {header}")
    
    # Identify Date/From Date column and CO column
    date_col = None
    co_col = None
    for idx, col in enumerate(header):
        c_low = col.lower()
        if "from date" in c_low or "date" in c_low and date_col is None:
            date_col = idx
        if "co" in c_low and "content" not in c_low:
            co_col = idx
            
    print(f"Detected columns -> Date col: {date_col} ('{header[date_col] if date_col is not None else 'None'}'), CO col: {co_col} ('{header[co_col] if co_col is not None else 'None'}')")
    
    if date_col is None or co_col is None:
        print("Could not locate Date and CO columns.")
        return

    # Check target dates
    for target_date in target_dates:
        # e.g. target_date = "2024-02-02" or "02-02-2024" or "02/02/2024" or "02-Feb-2024"
        d_parts = target_date.split("-") # ['2024', '02', '02']
        patterns = [
            target_date,
            f"{d_parts[2]}-{d_parts[1]}-{d_parts[0]}",
            f"{d_parts[2]}/{d_parts[1]}/{d_parts[0]}",
            f"{int(d_parts[2])}-{int(d_parts[1])}-{d_parts[0]}",
        ]
        
        matching_rows = []
        for r in rows[header_idx + 1:]:
            if len(r) > date_col:
                d_val = r[date_col]
                for p in patterns:
                    if p in d_val:
                        matching_rows.append(r)
                        break
                        
        print(f"\n--- Target Day: {target_date} (found {len(matching_rows)} hourly/interval records) ---")
        if matching_rows:
            co_vals = []
            for r in matching_rows:
                c_val = r[co_col] if len(r) > co_col else ""
                co_vals.append(c_val)
                
            distrib = Counter(co_vals)
            print(f"Sample raw records (first 5 of the day):")
            for r in matching_rows[:5]:
                d_val = r[date_col] if len(r) > date_col else ""
                c_val = r[co_col] if len(r) > co_col else ""
                print(f"  Timestamp: '{d_val}' | CO raw value: {repr(c_val)}")
                
            print(f"CO value distribution across all {len(matching_rows)} readings:")
            for val, cnt in distrib.items():
                print(f"  Value: {repr(val)} -> Count: {cnt} ({cnt/len(matching_rows)*100:.1f}%)")
        else:
            print("  No records matched date pattern. Sample date values in file:")
            for r in rows[header_idx+1:header_idx+6]:
                print("   ", r[date_col] if len(r) > date_col else "empty")

if __name__ == "__main__":
    base_dir = r"E:\project\vayuDrishti"
    
    # 1. LUCKNOW: 2024-02-02, 2024-02-03, 2024-02-05
    f_lko = os.path.join(base_dir, "aqi_hourly_station_level_b_r_ambedkar_university,_lucknow_-_uppcb_2024_February_lucknow_2024.xlsx")
    audit_city_days("Lucknow", f_lko, ["2024-02-02", "2024-02-03", "2024-02-05"])
    
    # 2. KOLKATA: 2024-02-06, 2024-02-19, 2024-02-20
    f_kol = os.path.join(base_dir, "aqi_hourly_station_level_ballygunge,_kolkata_-_wbpcb_2024_February_kolkata_2024.xlsx")
    audit_city_days("Kolkata", f_kol, ["2024-02-06", "2024-02-19", "2024-02-20"])
    
    # 3. PUDUCHERRY: 2024-02-04, 2024-02-13, 2024-02-14
    f_pud = os.path.join(base_dir, "aqi_hourly_station_level_jawahar_nagar,_puducherry_-_ppcc_2024_February_puducherry_2024.xlsx")
    audit_city_days("Puducherry", f_pud, ["2024-02-04", "2024-02-13", "2024-02-14"])

