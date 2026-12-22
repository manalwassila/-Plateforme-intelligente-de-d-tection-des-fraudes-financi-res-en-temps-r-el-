from pathlib import Path
import csv, random
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/bronze/demo_transactions.csv"
random.seed(17)
fields = ["Time", "Amount", *[f"V{i}" for i in range(1, 29)], "Class"]
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for i in range(400):
        fraud = int(i % 25 == 0)
        row = {
            "Time": i * 60,
            "Amount": round(random.uniform(5, 180) if not fraud else random.uniform(250, 900), 2),
            "Class": fraud,
        }
        for j in range(1, 29):
            # Synthetic signal is deliberately simple, solely for pipeline demonstration.
            mean = (-2 if fraud and j == 1 else (2 if fraud and j == 2 else 0))
            row[f"V{j}"] = round(random.gauss(mean, 1), 4)
        writer.writerow(row)
print(f"Wrote synthetic demo: {OUT}")
