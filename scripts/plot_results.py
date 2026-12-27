# usage: python3 scripts/plot_results.py results/gemm_O3_novec_OFF.csv
import csv
import sys
import matplotlib.pyplot as plt

data = {}
with open(sys.argv[1]) as f:
    for row in csv.DictReader(line for line in f if not line.startswith("#")):
        if row["m"] == row["n"]:
            data.setdefault(row["kernel"], []).append((int(row["n"]), float(row["gflops"])))

for name, pts in data.items():
    plt.plot(*zip(*pts), marker="o", label=name)
plt.xscale("log", base=2)
plt.xlabel("matrix size")
plt.ylabel("GFLOP/s")
plt.legend()
plt.savefig(sys.argv[1].replace(".csv", ".png"), dpi=150)
