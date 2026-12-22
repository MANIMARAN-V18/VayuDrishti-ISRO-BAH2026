import os
files = os.listdir(r'E:\project\vayuDrishti')
reports = [f for f in files if f.startswith('RealTimeReport')]
print(f"Total RealTimeReports: {len(reports)}")
for r in sorted(reports):
    print("  ", r)

