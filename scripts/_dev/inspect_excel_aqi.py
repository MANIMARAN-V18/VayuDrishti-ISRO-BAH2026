import pandas as pd
import openpyxl

wb = openpyxl.load_workbook(r'E:\project\vayuDrishti\RealTimeReport_1789853029314.xlsx', read_only=True)
print("Sheet names:", wb.sheetnames)
sheet = wb[wb.sheetnames[0]]
for i, row in enumerate(sheet.iter_rows(values_only=True)):
    if i < 20:
        print(f"Row {i}:", row[:10])
    else:
        break

