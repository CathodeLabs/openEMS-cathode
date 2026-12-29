<h1 align="center">openEMS-cathode</h1>

<p align="center">
  <img src="resources/openems-speed.png" alt="openEMS-cathode compared with openEMS on CPU, CUDA and Metal" width="100%">
</p>

<p align="center">
  <a href="#building">Build</a> ·
  <a href="#gpu-builds">GPU setup</a> ·
  <a href="#getting-started">Getting started</a>
</p>

openEMS-cathode runs your existing openEMS models and scripts, only faster. Circuit boards
simulate 2.4 to 3 times faster, and a 3D antenna pattern that took 5 seconds takes 0.04.

It is built by [Cathode](https://cathode.ai) on top of [openEMS](https://github.com/thliebig/openEMS),
by Thorsten Liebig and contributors.

**openEMS** is a free, open-source FDTD (Finite-Difference Time-Domain) electromagnetic field solver.
It is the core simulation engine of the [openEMS-Project](https://github.com/thliebig/openEMS-Project)
and is used together with [CSXCAD](https://github.com/thliebig/CSXCAD) for geometry and material description.

- **License:** GPLv3
- **Website:** https://openEMS.de
- **Docs:** https://docs.openems.de
- **Discussions:** https://github.com/thliebig/openEMS-Project/discussions

---

## Features

- 3-D FDTD solver for electromagnetic wave propagation
- Cartesian and cylindrical (including multi-grid) coordinate systems
- SIMD-accelerated engines (SSE2, multi-threaded)
- Uniaxial PML and Mur ABC absorbing boundary conditions
- Total-field / scattered-field (TFSF) excitation
- Lumped RLC elements
- Dispersive materials: Drude, Lorentz, Debye (full multi-polar)
- Near-field to far-field (NF2FF) transformation (standalone tool + library)
- SAR calculations (1g / 10g averaging)
- HDF5 and VTK field dump output
- Scripting via **Octave / Matlab** and **Python** (Cython bindings)

---

## Repository Layout

```
openEMS/
├── openems.h / openems.cpp   # Top-level openEMS class (orchestrator)
├── main.cpp                  # openEMS binary entry point
├── FDTD/                     # Operator + Engine (Yee-mesh EC coefficients, time-stepping)
│   └── extensions/           # Physics add-ons (PML, excitation, lumped elements, …)
├── Common/                   # Processing classes (field dumps, ports, NF2FF, SAR)
├── tools/                    # Utility helpers (array types, constants, …)
├── nf2ff/                    # Near-field to far-field tool (libnf2ff + nf2ff binary)
├── matlab/                   # Octave/Matlab scripting interface
├── python/openEMS/           # Cython bindings + pure-Python helpers (ports, automesh, …)
└── benchmark/                # Speed benchmark (bench.py)
```

---

## Building

openEMS is normally built as part of the **openEMS-Project** meta-repo using the
`update_openEMS.sh` script, which handles all dependencies automatically.
See the [openEMS-Project README](https://github.com/thliebig/openEMS-Project) for the
recommended full-stack build.

### Stand-alone CMake build

Required dependencies: CSXCAD, fparser, TinyXML, HDF5, zlib, Boost (≥ 1.46,
components: thread, date\_time, serialization, chrono, program\_options).

```bash
mkdir build && cd build
cmake .. \
  -DCMAKE_INSTALL_PREFIX=~/opt/openEMS \
  -DFPARSER_ROOT_DIR=~/opt/openEMS \
  -DCSXCAD_ROOT_DIR=~/opt/openEMS
make -j$(nproc)
make install
```

Developer-local path overrides go in `localConfig.cmake` (gitignored) at the repo
root — this avoids having to pass `-D` flags every time:

```cmake
# localConfig.cmake
SET(CMAKE_INSTALL_PREFIX  "$ENV{HOME}/opt/openEMS")
SET(FPARSER_ROOT_DIR      "$ENV{HOME}/opt/openEMS")
SET(CSXCAD_ROOT_DIR       "$ENV{HOME}/opt/openEMS")
```

The build produces `libopenEMS.so` and the `openEMS` binary, both installed under
`<prefix>/lib` and `<prefix>/bin`.

### GPU builds

On macOS the Metal backend is built by default. It needs macOS 13 or newer
to run. The backend compiles the kernels on the first simulation.

For NVIDIA, add `-DENABLE_HIP=ON -DOPENEMS_HIP_AS_CUDA=ON` to the solver
CMake command above. This compiles the shared HIP sources with the CUDA
Toolkit, without ROCm or HIP headers. Use CMake 3.24 or newer and a CUDA
compiler with C++17 support. On Windows this is the default NVIDIA build.
For AMD, use the HIP compiler with `-DOPENEMS_HIP_AS_CUDA=OFF`.

After installing, run a model with the GPU engine and check the device
in the `Create FDTD engine` line of the log.

```bash
openEMS model.xml --engine=gpu -v
```

In Python use `FDTD.Run(Sim_Path, engine='gpu', verbose=1)`. Use
`--gpu-device=N` or `gpu_device=N` to select a device from the list.

The CUDA Toolkit build automatically replays blocks of timesteps with CUDA
Graphs: of the full grid if the model fits the reported cache, else of deep
tiles that do. Set `OPENEMS_GPU_REPLAY=0` for direct launches or
`OPENEMS_GPU_REPLAY=1` to request replay also with explicit tile, trial,
fusion and cache settings, which retain precedence. With `-v`, the
`Engine_GPU: replayed steps` line reports how many steps used a graph.
Both paths use the same precision and update order. Rebuild GPU plugins
together with the solver.

See the [benchmark guide](benchmark/README.md) for interleaved comparisons
with the CPU engine and other builds.

### Octave post-install

After `make install`, run the Octave setup once to compile the HDF5 helper:
```bash
octave --no-gui --eval "setup()"
```

### Python bindings

The CSXCAD Python module must be installed first (from the CSXCAD repo):
```bash
python3 -m venv ~/.venv/openEMS
source ~/.venv/openEMS/bin/activate

# 1. Install CSXCAD Python module
export CSXCAD_INSTALL_PATH=~/opt/openEMS
cd /path/to/CSXCAD/python && pip install .

# 2. Install openEMS Python module
export OPENEMS_INSTALL_PATH=~/opt/openEMS
cd /path/to/openEMS/python && pip install .
```

Verify from outside the source tree:
```bash
python3 -c "import CSXCAD; print(CSXCAD.__version__)"
python3 -c "import openEMS; print(openEMS.__version__)"
```

---

## Getting Started

After installation, follow the official tutorials to run your first simulation:

- **Octave/Matlab tutorials:** https://docs.openems.de/en/latest/octave/Tutorials/index.html — also available locally in `matlab/Tutorials/`
- **Python tutorials:** https://docs.openems.de/en/latest/python/openEMS/Tutorials/index.html — also available locally in `python/Tutorials/`

---

## Testing

**Octave smoke-test** (fastest sanity check):
```bash
cd .github/smoketests/octave
octave MSL_NotchFilter.m
```

**Python smoke-test:**
```bash
cd .github/smoketests/python
python3 MSL_NotchFilter.py
```

**Full Octave test suite:**
```bash
cd TESTSUITE
octave --no-gui run_testsuite.m          # add --list, --all-engines or a test name
```
It reports PASS/FAIL per test and exits non-zero on failure. See
[TESTSUITE/README.md](TESTSUITE/README.md).

**Python unit tests:**
```bash
python3 -m unittest discover -s python/Tests -p "test_*.py" -v
```

**Speed benchmark:**
```bash
python3 benchmark/bench.py run
```
See [benchmark/README.md](benchmark/README.md), also for comparing two builds.

---

## Contributing

Pull requests are welcome. [AGENTS.md](AGENTS.md) has the working rules —
architecture, build and test cycle, code style, changelog and commit
conventions — and applies to human and AI-assisted contributions alike.
Disclosure and sign-off requirements are in [AI_POLICY.md](AI_POLICY.md).

---

## License

openEMS is free software licensed under the **GNU General Public License v3**.
See [COPYING](COPYING) for the full text.

Copyright © 2010-2026 Thorsten Liebig and contributors.
