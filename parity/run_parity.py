"""Run every parity scenario through diepcustom and through diepsim, then compare.

usage: python3 parity/run_parity.py <path/to/diepcustom> [--scenario NAME] [--double]

A scenario passes when every tracked entity exists in both runs on the same
ticks with position error < POS_TOL, health error < HP_TOL, and the players'
scores, levels and auto turret angles agree. Reports the first divergence per
scenario.

diepsim computes in float32 and the reference in float64, so where entities
keep bumping into each other (a Necromancer's squares) rounding grows until
the runs drift apart. --double rebuilds the C tracer with every float turned
into a double, which takes rounding out of the picture: what is left is the
game logic. A scenario may set "f32_ticks" to stop the float32 comparison
early; the --double run always compares every tick.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# diepsim runs in float32 and the reference in float64. Drone orbits amplify
# rounding, so positions drift smoothly by a few hundredths of a unit over
# ~200 ticks (a tank is 50 units across); real logic errors show up as jumps.
POS_TOL = 0.1
VEL_TOL = 0.02
HP_TOL = 0.01
SIZE_TOL = 0.01
ANGLE_TOL = 0.01  # auto turret angles, radians
AUTO_TANKS = {39, 40, 41, 44, 50}  # tanks with auto turrets (their angles are compared too)
SHAPES = {"square": 0, "triangle": 1, "pentagon": 2, "alpha": 3, "crasher_small": 4, "crasher_large": 5}


def flatten(sc):
    out = [f"scenario {sc['name']} {sc['ticks']}"]
    for t in sc["tanks"]:
        st = t.get("stats", [0] * 8)
        out.append(f"tank {t['tank']} {t['level']} {t['x']} {t['y']} " + " ".join(map(str, st)))
    for s in sc.get("shapes", []):
        out.append(f"shape {SHAPES[s['type']]} {s['x']} {s['y']}")
    for ev in sc["events"]:
        fl = 0
        mv = ev.get("move", [0, 0]); ms = ev.get("mouse", [0, 0])
        if "move" in ev: fl |= 1
        if "mouse" in ev: fl |= 2
        if "fire" in ev: fl |= 4
        if "repel" in ev: fl |= 8
        if "stat" in ev: fl |= 16
        if "upgrade" in ev: fl |= 32
        out.append("ev %d %d %d %r %r %r %r %d %d %d %d" % (
            ev["t"], ev["i"], fl, mv[0], mv[1], ms[0], ms[1], ev.get("fire", 0), ev.get("repel", 0),
            ev.get("stat", 0), ev.get("upgrade", 0)))
    out.append("end")
    return "\n".join(out) + "\n"


def parse(text):
    runs, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue  # log output from the reference server
        if "scenario" in d:
            cur = runs.setdefault(d["scenario"], [])
        elif cur is not None:
            cur.append(d)
    return runs


def build_double():
    """Compile a copy of the C tracer in which every float is a double; returns the binary's path."""
    out = os.path.join(ROOT, "build", "double")
    literal = re.compile(r"(?<![\w.%])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)f\b")
    mathfn = re.compile(r"\b(cos|sin|atan2|sqrt|fmod|pow|floor|ceil|trunc|fabs|fmax|fmin|log1p)f\b")
    for rel in ("src/diep.h", "src/tankdefs.h", "parity/trace_c.c"):
        s = open(os.path.join(ROOT, rel)).read()
        s = re.sub(r"\bfloat\b", "double", mathfn.sub(r"\1", literal.sub(r"\1", s)))
        s = re.sub(r'scanf\("[^"]*"', lambda m: m.group(0).replace("%f", "%lf"), s)
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        open(os.path.join(out, rel), "w").write(s)
    exe = os.path.join(ROOT, "build", "trace_c_double")
    subprocess.run([os.environ.get("CC", "cc"), "-O2", "-w", "-o", exe, os.path.join(out, "parity", "trace_c.c"), "-lm"],
                   check=True)
    return exe


def compare(ref, sim, ticks=None):
    worst = {"pos": 0.0, "vel": 0.0, "hp": 0.0, "size": 0.0, "turret": 0.0}
    if len(ref) != len(sim):
        return f"tick count differs: ref {len(ref)} sim {len(sim)}", worst
    for a, b in list(zip(ref, sim))[:ticks]:
        t = a["t"]
        ra = {r[0]: r for r in a["rows"]}
        rb = {r[0]: r for r in b["rows"]}
        if set(ra) != set(rb):
            only_ref = sorted(set(ra) - set(rb))
            only_sim = sorted(set(rb) - set(ra))
            return (f"tick {t}: entity set differs; only in ref {[(k, ra[k][1]) for k in only_ref][:6]}, "
                    f"only in sim {[(k, rb[k][1]) for k in only_sim][:6]}"), worst
        for k in ra:
            x, y = ra[k], rb[k]
            if x[1] != y[1]:
                return f"tick {t}: entity {k} kind ref {x[1]} sim {y[1]}", worst
            dp = max(abs(x[2] - y[2]), abs(x[3] - y[3]))
            dv = max(abs(x[4] - y[4]), abs(x[5] - y[5]))
            dh = abs(x[6] - y[6]) / max(1.0, abs(x[6]))
            ds = abs(x[7] - y[7]) / max(1.0, abs(x[7]))
            worst["pos"] = max(worst["pos"], dp)
            worst["vel"] = max(worst["vel"], dv)
            worst["hp"] = max(worst["hp"], dh)
            worst["size"] = max(worst["size"], ds)
            if dp > POS_TOL or dv > VEL_TOL or dh > HP_TOL or ds > SIZE_TOL or x[8] != y[8]:
                return (f"tick {t}: entity {k} (kind {x[1]}) diverges\n"
                        f"    ref x={x[2]:.4f} y={x[3]:.4f} vx={x[4]:.4f} vy={x[5]:.4f} hp={x[6]:.4f} size={x[7]:.4f} dying={x[8]}\n"
                        f"    sim x={y[2]:.4f} y={y[3]:.4f} vx={y[4]:.4f} vy={y[5]:.4f} hp={y[6]:.4f} size={y[7]:.4f} dying={y[8]}"), worst
        for i, (pa, pb) in enumerate(zip(a["players"], b["players"])):
            if abs(pa[0] - pb[0]) > 0.01 * max(1, abs(pa[0])) or pa[1] != pb[1]:
                return f"tick {t}: player {i} score/level ref {pa[:2]} sim {pb[:2]}", worst
            if len(pa[2]) != len(pb[2]):
                return f"tick {t}: player {i} auto turret count ref {len(pa[2])} sim {len(pb[2])}", worst
            for k, (ta, tb) in enumerate(zip(pa[2], pb[2])):
                da = abs((ta - tb + math.pi) % (2 * math.pi) - math.pi)
                worst["turret"] = max(worst["turret"], da)
                if da > ANGLE_TOL:
                    return f"tick {t}: player {i} auto turret {k} angle ref {ta:.4f} sim {tb:.4f}", worst
    return None, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diepcustom")
    ap.add_argument("--scenario")
    ap.add_argument("--double", action="store_true", help="compare a double-precision build of the C core")
    args = ap.parse_args()
    scenarios = json.load(open(os.path.join(HERE, "scenarios.json")))
    if args.scenario:
        scenarios = [s for s in scenarios if s["name"] == args.scenario]
    tmp = os.path.join(ROOT, "build", "parity_scenarios.json")
    json.dump(scenarios, open(tmp, "w"))

    dc = os.path.abspath(args.diepcustom)
    ref = subprocess.run(["npx", "tsx", os.path.join(HERE, "trace_ref.ts"), os.path.join(dc, "src"), tmp],
                         cwd=dc, capture_output=True, text=True)
    if ref.returncode != 0:
        print(ref.stderr[-3000:])
        sys.exit(1)
    exe = build_double() if args.double else os.path.join(ROOT, "build", "trace_c")
    sim = subprocess.run([exe], input="".join(flatten(s) for s in scenarios),
                         capture_output=True, text=True)
    if sim.returncode != 0:
        print("trace_c failed", sim.stderr[-2000:])
        sys.exit(1)
    R, S = parse(ref.stdout), parse(sim.stdout)
    failed = 0
    for sc in scenarios:
        n = sc["name"]
        ticks = None if args.double else sc.get("f32_ticks")
        err, worst = compare(R.get(n, []), S.get(n, []), ticks)
        tag = "PASS" if err is None else "FAIL"
        failed += err is not None
        turret = f" max|dturret|={worst['turret']:.2e}" if any(t["tank"] in AUTO_TANKS for t in sc["tanks"]) else ""
        print(f"{tag} {n:24s} max|dpos|={worst['pos']:.2e} max|dvel|={worst['vel']:.2e} max rel dhp={worst['hp']:.2e}{turret}"
              + (f" (first {ticks} of {sc['ticks']} ticks)" if ticks else ""))
        if err:
            print("    " + err)
    print(f"{len(scenarios) - failed}/{len(scenarios)} scenarios match")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
