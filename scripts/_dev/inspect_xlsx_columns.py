import zipfile
import xml.etree.ElementTree as ET

xlsx_path = r'E:\project\vayuDrishti\RealTimeReport_1789853029314.xlsx'
with zipfile.ZipFile(xlsx_path, 'r') as z:
    strings = []
    if 'xl/sharedStrings.xml' in z.namelist():
        tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
        strings = [elem.text for elem in tree.iter('{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t')]
    
    print("Total strings in sharedStrings.xml:", len(strings))
    # Look for 'AQI' in strings
    aqi_strings = [s for s in strings if s and 'aqi' in s.lower()]
    print("AQI strings found:", aqi_strings)

    # Let's inspect the first 40 strings
    print("First 30 strings:")
    for i, s in enumerate(strings[:30]):
        print(f"  {i}: {s}")

