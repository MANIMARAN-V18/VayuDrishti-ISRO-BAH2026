import os
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter

def parse_excel_rows(xlsx_path):
    with zipfile.ZipFile(xlsx_path, 'r') as z:
        shared_strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in tree.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si'):
                texts = [t.text for t in si.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t') if t.text]
                shared_strings.append("".join(texts))
        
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

def audit_city(city_name, filename, target_dates):
    path = os.path.join(r"E:\project\vayuDrishti", filename)
    print("=" * 80)
    print(f"RAW CPCB EXCEL AUDIT: {city_name.upper()}")
    print(f"File: {filename}")
    print("=" * 80)
    
    rows = parse_excel_rows(path)
    
    # Locate header row
    header = None
    header_idx = None
    for i, r in enumerate(rows[:25]):
        r_str = " ".join(r).lower()
        if "from date" in r_str and "pm2.5" in r_str:
            header = r
            header_idx = i
            break
            
    if header is None:
        # Fallback search for row containing CO
        for i, r in enumerate(rows[:25]):
            if any("co" == c.lower() or "from date" in c.lower() for c in r):
                header = r
                header_idx = i
                break

    print(f"Header row {header_idx}: {header}")
    
    date_col = None
    co_col = None
    for idx, c in enumerate(header):
        c_low = c.lower().strip()
        if "from date" in c_low or c_low == "date":
            date_col = idx
        if c_low == "co":
            co_col = idx
            
    print(f"Detected columns -> Date col: {date_col} ('{header[date_col]}'), CO col: {co_col} ('{header[co_col]}')")
    
    for t_date in target_dates:
        # target dates format: "YYYY-MM-DD", CPCB format is typically "DD-MM-YYYY" or "DD/MM/YYYY"
        parts = t_date.split("-")
        day_patterns = [
            f"{parts[2]}-{parts[1]}-{parts[0]}",  # "02-02-2024"
            f"{parts[2]}/{parts[1]}/{parts[0]}",  # "02/02/2024"
            t_date                                # "2024-02-02"
        ]
        
        matching = []
        for r in rows[header_idx + 1:]:
            if len(r) > date_col:
                d_val = r[date_col]
                if any(p in d_val for p in day_patterns):
                    matching.append(r)
                    
        print(f"\nTarget City-Day: {city_name} on {t_date} (found {len(matching)} intervals):")
        if matching:
            co_values = [r[co_col] if len(r) > co_col else "" for r in matching]
            distrib = Counter(co_values)
            print("  Sample raw readings (first 5 intervals):")
            for r in matching[:5]:
                ts = r[date_col] if len(r) > date_col else ""
                co_v = r[co_col] if len(r) > co_col else ""
                pm25_v = r[2] if len(r) > 2 else ""
                pm10_v = r[3] if len(r) > 3 else ""
                print(f"    {ts} | PM2.5: {pm25_v} | PM10: {pm10_v} | CO raw: {repr(co_v)}")
            print("  CO Value Distribution:")
            for val, cnt in distrib.items():
                print(f"    Value: {repr(val)} -> Count: {cnt} ({cnt/len(matching)*100:.1f}%)")
        else:
            print("  No intervals found for date.")

if __name__ == "__main__":
    # Lucknow: RealTimeReport_1789852905177.xlsx
    audit_city("Lucknow", "RealTimeReport_1789852905177.xlsx", ["2024-02-02", "2024-02-03", "2024-02-05"])
    
    # Kolkata: RealTimeReport_1789852654578.xlsx
    audit_city("Kolkata", "RealTimeReport_1789852654578.xlsx", ["2024-02-06", "2024-02-19", "2024-02-20"])
    
    # Puducherry: RealTimeReport_1789852869366.xlsx
    audit_city("Puducherry", "RealTimeReport_1789852869366.xlsx", ["2024-02-04", "2024-02-13", "2024-02-14"])

