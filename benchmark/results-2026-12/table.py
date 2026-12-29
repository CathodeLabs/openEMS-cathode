"""Prints the tables of README.md from the raw timings."""
import json
from pathlib import Path
from statistics import median as m
H = Path(__file__).resolve().parent
R = {}
for f in ("m5-max", "rtx-4070-ti-super"):
    R |= json.loads((H / f"{f}.json").read_text())
B = ["meander_A", "divider_A", "coupled_A", "patch_B", "array_B", "notch_B"]
NAMES = dict(zip(B, ["Meander line", "Power divider", "Coupled lines", "Patch antenna", "Patch array", "Notch filter"]))
def cell(s, n):
    return f"{s:.2f} → {n:.2f} s, **{s / n:.1f}×**"
def t(k):
    return m(R[k]["stock"]), m(R[k]["new"])
E3 = ("cpu", "cuda", "gpu")
print("| | CPU | CUDA | Metal |\n|---|---|---|---|")
for b in B:
    print(f"| {NAMES[b]} |", " | ".join(cell(*t(f"{b} {e}")) for e in E3), "|")
print("| **All six boards** |", " | ".join(cell(*map(sum, zip(*(t(f"{b} {e}") for b in B)))) for e in E3), "|")
for k, l in (("fields", "Field animation"), ("lens", "Gradient-index lens"), ("dispersive", "Frequency-dependent material"),
             ("freqfields", "Fields at eight frequencies"), ("round", "Cylindrical model")):
    print(f"| {l} |", " | ".join(cell(*t(f"{k} {e}")) if f"{k} {e}" in R else "not measured" for e in E3), "|")
print("\n| | openEMS | openEMS-cathode | Speedup |\n|---|---|---|---|")
for k, l in (("far field", "3D antenna pattern (`nf2ff`)"), ("S-parameters", "S-parameters (`CalcPort`)")):
    s, n = t(k)
    print(f"| {l} | {s * 1e3:.0f} ms | {n * 1e3:.1f} ms | **{s / n:.0f}×** |")
