#!/usr/bin/env python3
"""Times two openEMS installs against each other. See README.md.

    python3 compare.py --stock ~/opt/stock --new ~/opt/cathode --engines cpu,gpu

Runs alternate between the two installs. Times are for the whole process.
Needs only Python, except for the S-parameter test, which needs numpy, the
CSXCAD and openEMS Python modules, and --stock-python / --new-python.
"""
import argparse, importlib.util, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
MODELS = ["lens", "dispersive", "freqfields", "round"]
BOARDS = ["meander_A", "divider_A", "coupled_A", "patch_B", "array_B", "notch_B"]


# With a library path set, both programs could load the same libopenEMS.
ENV = {k: v for k, v in os.environ.items()
       if not k.startswith("OPENEMS_") and k not in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")}


def timed(cmd, cwd):
    start = time.perf_counter()
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, env=ENV, capture_output=True, text=True)
    wall = time.perf_counter() - start
    if p.returncode:
        sys.exit(f"{cmd[0]} failed:\n{(p.stdout + p.stderr)[-2000:]}")
    return wall


def probes(d):
    """Probe files without their comment lines, which hold the date."""
    return {f.name: [l for l in f.read_text().splitlines() if not l.startswith("%")]
            for f in sorted(Path(d).iterdir()) if not f.suffix}


def simulate(prefix, case, engine, threads):
    with tempfile.TemporaryDirectory() as d:
        wall = timed([prefix / "bin/openEMS", HERE / "cases" / f"{case}.xml",
                      f"--engine={engine}", f"--numThreads={threads}"], d)
        return wall, probes(d), len(list(Path(d).iterdir()))


def compare(name, run, repeat):
    """run(build) -> (seconds, output). The first round is not counted."""
    times, same = {"stock": [], "new": []}, True
    for i in range(repeat + 1):
        out = {}
        for b in ("stock", "new") if i % 2 else ("new", "stock"):
            t, out[b] = run(b)
            if i:
                times[b].append(round(t, 5))
        same &= out["stock"] == out["new"]
    s, n = median(times["stock"]), median(times["new"])
    print(f"{name:24} {s:9.4f} s {n:9.4f} s {s / n:7.1f}x", "" if same else " outputs differ", flush=True)
    return dict(times, same=same)


def far_input(d, out):
    steps = lambda stop: ",".join(f"{math.radians(a):.9g}" for a in range(stop))
    planes = "".join(f'<Planes E_Field="{d}/nf2ff_E_{i}.h5" H_Field="{d}/nf2ff_H_{i}.h5"/>' for i in range(6))
    return (f'<?xml version="1.0"?><nf2ff Outfile="{out}" freq="3e9,5e9,7e9">'
            f"<theta>{steps(181)}</theta><phi>{steps(360)}</phi>{planes}</nf2ff>")


def load_ports(tag, folder):
    import openEMS
    mods = {}
    for n in ("utilities", "ports"):
        spec = importlib.util.spec_from_file_location(f"{tag}_{n}", Path(folder) / f"{n}.py")
        mods[n] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mods[n])
        if n == "utilities":
            openEMS.utilities = sys.modules["openEMS.utilities"] = mods[n]
    return mods["ports"]


def notch_filter(d):
    """Simulates the notch filter of the Python tutorial with its own settings.
    Returns a function that makes its two ports with a given ports module."""
    import numpy as np
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS, ports as current
    from openEMS.physical_constants import C0
    length, width, h, eps, stub, fmax, unit = 50000, 600, 254, 3.66, 12e3, 7e9, 1e-6
    res = C0 / (fmax * eps ** .5) / unit / 50
    third = np.array([2 * res / 3, -res / 3]) / 4

    def make(mod):
        csx = ContinuousStructure()
        m = csx.GetGrid()
        m.SetDeltaUnit(unit)
        for a in "xy":
            m.AddLine(a, 0); m.AddLine(a, width / 2 + third); m.AddLine(a, -width / 2 - third)
            m.SmoothMeshLines(a, res / 4)
        m.AddLine("x", [-length, length]); m.SmoothMeshLines("x", res)
        m.AddLine("y", [-15 * width, 15 * width + stub]); m.AddLine("y", width / 2 + stub + third)
        m.SmoothMeshLines("y", res)
        m.AddLine("z", np.linspace(0, h, 5)); m.AddLine("z", 3000); m.SmoothMeshLines("z", res)
        pec = csx.AddMetal("PEC")
        end, kw = [0, width / 2, 0], dict(MeasPlaneShift=length / 3, priority=10)
        return csx, pec, [
            mod.MSLPort(csx, 1, pec, [-length, -width / 2, h], end, "x", "z", excite=-1, FeedShift=10 * res, **kw),
            mod.MSLPort(csx, 2, pec, [length, -width / 2, h], end, "x", "z", **kw)]

    csx, pec, _ = make(current)
    csx.AddMaterial("RO4350B", epsilon=eps).AddBox([-length, -15 * width, 0], [length, 15 * width + stub, h])
    pec.AddBox([-width / 2, width / 2, h], [width / 2, width / 2 + stub, h], priority=10)
    fdtd = openEMS()
    fdtd.SetGaussExcite(fmax / 2, fmax / 2)
    fdtd.SetBoundaryCond(["PML_8", "PML_8", "MUR", "MUR", "PEC", "MUR"])
    fdtd.SetCSX(csx)
    fdtd.Run(str(d), engine="cpu")
    return make


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stock", type=Path, required=True, help="install prefix")
    p.add_argument("--new", type=Path, required=True, help="install prefix")
    p.add_argument("--engines", default="cpu")
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--tests", default="boards,fields,models,far", help="boards, fields, models, far, ports")
    p.add_argument("--stock-python", type=lambda s: Path(s).resolve(), help="python/openEMS folder of the stock source")
    p.add_argument("--new-python", type=lambda s: Path(s).resolve(), help="python/openEMS folder of the new source")
    p.add_argument("-o", type=lambda s: Path(s).resolve(), default="results.json")
    a = p.parse_args()
    prefix, tests, res = {"stock": a.stock.resolve(), "new": a.new.resolve()}, a.tests.split(","), {}
    cases = (BOARDS if "boards" in tests else []) + (["fields"] if "fields" in tests else []) + (MODELS if "models" in tests else [])
    for e in a.engines.split(","):
        for c in cases:
            def run(b):
                t, *out = simulate(prefix[b], c, e, a.threads)
                return t, out
            res[f"{c} {e}"] = compare(f"{c} {e}", run, a.repeat)
        if "boards" in tests:
            s, n = (sum(median(res[f"{c} {e}"][b]) for c in BOARDS) for b in ("stock", "new"))
            print(f"{'all boards ' + e:24} {s:9.4f} s {n:9.4f} s {s / n:7.1f}x")
    if "far" in tests:
        with tempfile.TemporaryDirectory() as d:
            timed([a.new.resolve() / "bin/openEMS", HERE / "cases/antenna.xml", "--engine=" + a.engines.split(",")[-1]], d)
            def run(b):
                f = Path(d) / f"far_{b}.xml"
                f.write_text(far_input(d, f"{d}/far_{b}.h5"))
                return timed([prefix[b] / "bin/nf2ff", f], d), None
            res["far field"] = compare("far field", run, a.repeat)
            res["far field"].pop("same")  # equal to about 3e-7, not bit for bit
    if "ports" in tests:
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            make = notch_filter(d)
            mods = {b: load_ports(b, f) for b, f in (("stock", a.stock_python), ("new", a.new_python))}
            freq = np.linspace(1e6, 7e9, 1601)
            def run(b):
                csx, _, ports = make(mods[b])
                start = time.perf_counter()
                for port in ports:
                    port.CalcPort(str(d), freq, ref_impedance=50)
                s = np.array([port.uf_ref / ports[0].uf_inc for port in ports])
                return time.perf_counter() - start, s.round(9).tolist()
            res["S-parameters"] = compare("S-parameters", run, a.repeat)
    a.o.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
