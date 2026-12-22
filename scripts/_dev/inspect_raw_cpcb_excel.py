import zipfile
import xml.etree.ElementTree as ET
import os
import glob
import pandas as pd

def parse_xlsx_sheet(xlsx_path):
    """Parses an xlsx file into rows of text values using only standard library zipfile and XML."""
    z = zipfile.ZipFile(xlsx_path)
    # 1. Parse shared strings
    shared_strings = []
    if 'xl/sharedStrings.xml' in z.namelist():
        tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
        # namespace
        ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        for si in tree.findall('ns:si', ns):
            t = si.find('ns:t', ns)
            if t is not None and t.text:
                shared_strings.append(t.text)
            else:
                # check r/t
                text_parts = [elem.text for elem in si.findall('.//ns:t', ns) if elem.text]
                shared_strings.append("".join(text_parts))

    # 2. Parse sheet1.xml
    sheet_xml = z.read('xl/worksheets/sheet1.xml')
    tree = ET.fromstring(sheet_xml)
    ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

    rows = []
    for row in tree.findall('.//ns:row', ns):
        row_vals = []
        for c in row.findall('ns:c', ns):
            cell_type = c.get('t')
            v = c.find('ns:v', ns)
            val = v.text if v is not None else ""
            if cell_type == 's' and val:
                idx = int(val)
                val = shared_strings[idx] if idx < len(shared_strings) else val
            row_vals.append(val)
        if any(row_vals):
            rows.append(row_vals)
    return rows

def check_city_file(file_path, city_name, sample_date):
    print(f"\nChecking raw CPCB file for {city_name} on date {sample_date}:")
    print(f"File: {file_path}")
    if not os.path.exists(file_path):
        print("  File not found!")
        return

    rows = parse_xlsx_sheet(file_path)
    print(f"  Total raw rows in sheet: {len(rows)}")
    if not rows:
        return

    # Print header rows
    for i in range(min(10, len(rows))):
        print(f"  Row {i}: {rows[i][:10]}")

    # Search for sample_date in rows
    matching_rows = []
    for r in rows:
        row_str = " ".join(r)
        if sample_date in row_str:
            matching_rows.append(r)

    print(f"  Matching rows for {sample_date}: {len(matching_rows)}")
    for mr in matching_rows[:5]:
        print(f"    {mr}")

if __name__ == "__main__":
    # Test 1: Guwahati March 2024
    gw_file = glob.glob(r"C:\Users\MANIMARAN\Downloads\*guwahati*March*.xlsx")
    if gw_file:
        check_city_file(gw_file[0], "Guwahati", "2024-03-01")

    # Test 2: Thiruvananthapuram March 2024
    tv_file = glob.glob(r"C:\Users\MANIMARAN\Downloads\*thiruvananthapuram*March*.xlsx")
    if tv_file:
        check_city_file(tv_file[0], "Thiruvananthapuram", "2024-03-26")

    # Test 3: Raipur April 2024
    rp_file = glob.glob(r"C:\Users\MANIMARAN\Downloads\*raipur*April*.xlsx")
    if rp_file:
        check_city_file(rp_file[0], "Raipur", "2024-04-01")

