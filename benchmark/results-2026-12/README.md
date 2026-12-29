# Where the speed numbers come from

These are the measurements behind the chart in the main README, taken on
December 29, 2026. Raw timings are in [m5-max.json](m5-max.json) and
[rtx-4070-ti-super.json](rtx-4070-ti-super.json).

## Simulations

Seconds for the whole program, from start to exit: openEMS, then
openEMS-cathode using the same engine.

| | CPU | CUDA | Metal |
|---|---|---|---|
| Meander line | 0.99 → 0.37 s, **2.7×** | 0.63 → 0.28 s, **2.3×** | 0.54 → 0.27 s, **2.0×** |
| Power divider | 1.00 → 0.39 s, **2.6×** | 0.64 → 0.30 s, **2.1×** | 0.55 → 0.27 s, **2.0×** |
| Coupled lines | 0.98 → 0.39 s, **2.5×** | 0.62 → 0.28 s, **2.2×** | 0.54 → 0.27 s, **2.0×** |
| Patch antenna | 2.75 → 1.20 s, **2.3×** | 2.02 → 0.61 s, **3.3×** | 2.00 → 0.74 s, **2.7×** |
| Patch array | 2.78 → 1.21 s, **2.3×** | 2.05 → 0.61 s, **3.4×** | 1.99 → 0.74 s, **2.7×** |
| Notch filter | 2.82 → 1.23 s, **2.3×** | 2.04 → 0.61 s, **3.4×** | 2.00 → 0.75 s, **2.6×** |
| **All six boards** | 11.31 → 4.79 s, **2.4×** | 8.00 → 2.68 s, **3.0×** | 7.62 → 3.04 s, **2.5×** |
| Field animation | 6.53 → 0.69 s, **9.5×** | 9.18 → 2.23 s, **4.1×** | 6.57 → 0.65 s, **10.1×** |
| Gradient-index lens | 1.76 → 0.54 s, **3.3×** | 2.37 → 0.29 s, **8.2×** | 1.23 → 0.34 s, **3.6×** |
| Frequency-dependent material | 1.22 → 0.52 s, **2.3×** | 0.60 → 0.33 s, **1.8×** | 0.67 → 0.42 s, **1.6×** |
| Fields at eight frequencies | 1.49 → 0.66 s, **2.2×** | 0.85 → 0.43 s, **2.0×** | 0.69 → 0.39 s, **1.8×** |
| Cylindrical model | 0.66 → 0.56 s, **1.2×** | not measured | 0.54 → 0.42 s, **1.3×** |

- The boards are simple test layouts written for this comparison, run for
  1,536 timesteps. The first three have 0.9 million cells, the others 3.6
  million.
- **Field animation:** the patch antenna with 0.9 million cells, saving the
  electric field as 36 VTK files (377 MB). In openEMS, most of that time goes
  into writing the files.
- **Gradient-index lens:** a Luneburg lens whose permittivity is a formula, on
  the same mesh. On the GPU engines, most of the gain is in the setup.
- **Frequency-dependent material:** the patch antenna on a Lorentz substrate.
- **Fields at eight frequencies:** the patch antenna, recording the field in the
  whole volume at 3 to 10 GHz (HDF5, 146 MB).
- **Cylindrical model:** 0.8 million cells with a sub-grid near the axis. It
  gains the least, and isn't in the chart.
- Runs this short count setup heavily. In long runs only the time-stepping
  speed matters, and the gain can be smaller.

## After the simulation

Both run on the CPU, measured on the Mac.

| | openEMS | openEMS-cathode | Speedup |
|---|---|---|---|
| 3D antenna pattern (`nf2ff`) | 5088 ms | 38.7 ms | **131×** |
| S-parameters (`CalcPort`) | 44 ms | 1.3 ms | **33×** |

- **3D antenna pattern:** a full sphere in 1° steps at 3 frequencies, from a
  181 × 181 line recording box. The gain depends on the resolution: about 5×
  for 5° steps at one frequency.
- **S-parameters:** the notch filter from the Python tutorial with its own
  settings, 2 ports and 1,601 frequencies. We saw 7× with 201 frequencies, and
  over 100× with much denser recordings.

## What was compared

| | |
|---|---|
| openEMS | [`732e44e`](https://github.com/thliebig/openEMS/commit/732e44e), the commit this repository started from |
| openEMS-cathode | `5996dc6` |
| CPU, Metal | MacBook Pro M5 Max, macOS 26.6, Apple clang 21, 12 threads, plugged in |
| CUDA | RTX 4070 Ti SUPER 16 GB, Core i5-13600K, Windows 11, driver 610.88, CUDA 12.9, MSVC 19.44, default threads (20) |

Both sides use the same engine (`--engine=cpu` or `--engine=gpu`), release
builds and default settings. openEMS already has all three. Its older
`sse-compressed` and `multithreaded` engines are not part of this.

Each number is the median of 5 runs (3 for the cylindrical model), with the two builds taking turns. On the
Mac, one extra run per test comes first and isn't counted. On the PC, that is one
run per build at the start. Both computers were in normal use.

The recorded voltages and fields at the probes are identical in every pair of
runs. The antenna pattern agrees to about 3 parts in 10 million, and the
S-parameters to 9 decimals.

## Run it yourself

Install both versions, then:

```bash
python3 compare.py --stock ~/opt/openEMS --new ~/opt/openEMS-cathode --engines cpu,gpu
```

`--tests ports` runs the S-parameter comparison. It also needs the Python
modules and the `python/openEMS` folder of both sources, see `--help`.
`python3 table.py` prints the tables above from the JSON files. The CUDA
numbers were taken with an equivalent script on the same model files.
