from pathlib import Path
import csv, random
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/bronze/demo_transactions.csv"
random.seed(17)
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["Time", "Amount", "V1", "V2", "V3", "Class"])
    writer.writeheader()
    for i in range(400):
        fraud = int(i % 25 == 0)
        writer.writerow({"Time": i*60, "Amount": round(random.uniform(5,180) if not fraud else random.uniform(250,900),2),
                         "V1": round(random.gauss(-2 if fraud else 0,1),4), "V2": round(random.gauss(2 if fraud else 0,1),4),
                         "V3": round(random.gauss(-1 if fraud else 0,1),4), "Class": fraud})
print(f"Données synthétiques générées dans {OUT}")
