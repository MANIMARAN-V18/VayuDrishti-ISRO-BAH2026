"""
scripts/merge_pollutants.py
Reproducible pipeline to parse raw CPCB CAAQMS 15-minute Excel reports (RealTimeReport_*.xlsx)
and generate daily_pollutants.csv with daily-averaged criteria pollutants.
"""

import os
import glob
import zipfile
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np

CITY_FILE_MAP = {
    "Delhi": [
        "RealTimeReport_1789851988722.xlsx",
        "RealTimeReport_1789852082735.xlsx",
        "RealTimeReport_1789852100924.xlsx",
        "RealTimeReport_1789852122993.xlsx",
        "RealTimeReport_1789852143833.xlsx",
        "RealTimeReport_1789852162130.xlsx"
    ],
    "Mumbai": [
        "RealTimeReport_1789852303258.xlsx",
        "RealTimeReport_1789852321142.xlsx",
        "RealTimeReport_1789852338810.xlsx",
        "RealTimeReport_1789852357238.xlsx",
        "RealTimeReport_1789852374337.xlsx",
        "RealTimeReport_1789852405637.xlsx"
    ],
    "Chennai": "RealTimeReport_1789852577764.xlsx",
    "Kolkata": "RealTimeReport_1789852654578.xlsx",
    "Bengaluru": "RealTimeReport_1789852807871.xlsx",
    "Hyderabad": "RealTimeReport_1789852840132.xlsx",
    "Puducherry": "RealTimeReport_1789852869366.xlsx",
    "Lucknow": "RealTimeReport_1789852905177.xlsx",
    "Patna": "RealTimeReport_1789852942471.xlsx",
    "Ahmedabad": "RealTimeReport_1789852983133.xlsx",
    "Guwahati": "RealTimeReport_1789853029314.xlsx",
    "Thiruvananthapuram": "RealTimeReport_1789853076686.xlsx",
    "Dehradun": "RealTimeReport_1789853112280.xlsx",
    "Jodhpur": "RealTimeReport_1789853164689.xlsx",
    "Raipur": "RealTimeReport_1789853207870.xlsx"
}

def parse_openxml_rows(xlsx_path):
    with zipfile.ZipFile(xlsx_path, 'r') as z:
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
            for si in tree.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si'):
                texts = [t.text for t in si.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t') if t.text]
                strings.append("".join(texts))
        
        sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
        rows = []
        for r_el in sheet.findall('.//{http://schemas.openxmlformats.org/spreadsheetml/2006/main}row'):
            cells = []
            for c_el in r_el.findall('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c'):
                v_el = c_el.find('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v')
                t_val = c_el.get('t')
                val = ""
                if v_el is not None and v_el.text:
                    if t_val == 's' and int(v_el.text) < len(strings):
                        val = strings[int(v_el.text)]
                    else:
                        val = v_el.text
                cells.append(val)
            rows.append(cells)
    return rows

def process_city_file(city, xlsx_path):
    rows = parse_openxml_rows(xlsx_path)
    header = None
    header_idx = None
    for i, r in enumerate(rows[:25]):
        r_str = " ".join(r).lower()
        if "from date" in r_str and "pm2.5" in r_str:
            header = r
            header_idx = i
            break
            
    if header is None:
        raise ValueError(f"Could not locate header row in {xlsx_path}")
        
    date_col = 0
    pollutant_cols = {}
    for idx, c in enumerate(header):
        c_clean = c.strip().upper()
        if "PM2.5" in c_clean or c_clean == "PM25": pollutant_cols["PM2.5"] = idx
        elif "PM10" in c_clean: pollutant_cols["PM10"] = idx
        elif "NO2" in c_clean: pollutant_cols["NO2"] = idx
        elif "SO2" in c_clean: pollutant_cols["SO2"] = idx
        elif "CO" in c_clean: pollutant_cols["CO"] = idx

    records = []
    for r in rows[header_idx + 1:]:
        if len(r) <= date_col: continue
        d_str = r[date_col].strip()
        if not d_str: continue
        # Parse timestamp: e.g. "01-01-2024 00:00"
        try:
            date_part = d_str.split()[0]
            # Convert DD-MM-YYYY to YYYY-MM-DD
            if "-" in date_part:
                parts = date_part.split("-")
                if len(parts[0]) == 4:
                    iso_date = date_part
                else:
                    iso_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
            elif "/" in date_part:
                parts = date_part.split("/")
                iso_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
            else:
                continue
        except Exception:
            continue
            
        row_dict = {"City": city, "Date": iso_date}
        for p, col_idx in pollutant_cols.items():
            raw_v = r[col_idx] if len(r) > col_idx else ""
            try:
                row_dict[p] = float(raw_v) if raw_v.strip() not in ["", "NA", "None"] else np.nan
            except Exception:
                row_dict[p] = np.nan
        records.append(row_dict)
        
    df = pd.DataFrame(records)
    if df.empty:
        return pd.DataFrame(columns=["City", "Date", "PM2.5", "PM10", "NO2", "SO2", "CO"])
        
    # Aggregate daily mean
    daily = df.groupby(["City", "Date"], as_index=False)[["PM2.5", "PM10", "NO2", "SO2", "CO"]].mean()
    return daily

def main(output_path=None):
    base_dir = r"E:\project\vayuDrishti"
    all_dailies = []
    
    for city, file_entry in CITY_FILE_MAP.items():
        file_list = [file_entry] if isinstance(file_entry, str) else file_entry
        city_dfs = []
        for filename in file_list:
            f_path = os.path.join(base_dir, filename)
            if os.path.exists(f_path):
                print(f"Processing {city:<20} from {filename}...")
                df_c = process_city_file(city, f_path)
                city_dfs.append(df_c)
            else:
                print(f"WARNING: File {filename} not found for {city}")
        if city_dfs:
            combined_city = pd.concat(city_dfs, ignore_index=True)
            all_dailies.append(combined_city)
            
    if all_dailies:
        master_pollutants = pd.concat(all_dailies, ignore_index=True)
        # Round criteria pollutants to 2 decimal places matching committed schema
        pollutant_cols = ["PM2.5", "PM10", "NO2", "SO2", "CO"]
        master_pollutants[pollutant_cols] = master_pollutants[pollutant_cols].round(2)
        master_pollutants = master_pollutants.sort_values(["City", "Date"]).reset_index(drop=True)
        print(f"Generated daily pollutants dataset: {len(master_pollutants)} records across {master_pollutants['City'].nunique()} cities.")
        if output_path:
            master_pollutants.to_csv(output_path, index=False)
            print(f"Saved rebuilt pollutants dataset to {output_path}")
        return master_pollutants
    return None

if __name__ == "__main__":
    main()

