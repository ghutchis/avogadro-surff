#!/usr/bin/env python3
"""Drive SURFF in a real Avogadro over JSON-RPC, including Auto Optimize.

    python scripts/check_surff_rpc.py --app /path/to/Avogadro2 [--orca PATH]

Checks, on caffeine: SURFF is offered; energy matches the ORCA 7.0.0
reference; forces are finite; optimize() lowers the energy; Auto Optimize
takes a 1.3x-stretched caffeine (bonds kept) back to the optimize() minimum,
leaves the bonds alone, and is undone in one step; a +1 cation matches its
reference. Process counts and leftover temp dirs are reported.

Without --orca the app is launched with OPI_ORCA unset, as from the Finder,
so ORCA must come from the saved user option (Force Field dialog), the OPI
config, or PATH. With --orca, OPI_ORCA is set to that path.

Requirements:
  - The plugin installed in that Avogadro (Manage Plugins > Install from
    Directory...); the app runs with your real settings.
  - An Avogadro whose Auto Optimize registers startAutoOptimize and
    stopAutoOptimize over RPC, and applies model user options (avogadrolibs
    fix-autoopt-undo-merge, 518f70d46 or later, until that is merged).
  - An Avogadro window opens for about three minutes: leave it alone.
macOS and Linux only. Exit status 0 means no check failed.
"""
import argparse, copy, glob, json, math, os, socket, struct, subprocess, sys, tempfile, time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--app", required=True, help="Avogadro2 executable")
parser.add_argument("--orca", help="set OPI_ORCA to this ORCA binary")
args = parser.parse_args()
APP = args.app
if APP.endswith(".app"):
    APP = os.path.join(APP, "Contents", "MacOS", "Avogadro2")
LABEL = "orca-env" if args.orca else "no-orca-env"
NAME = f"surff-rpc-{os.getpid()}"
HARTREE = 2625.4996394798254
E_REF = -680.048591582891 * HARTREE     # caffeine, charge 0, kJ/mol (ORCA 7.0.0)
E_REF_P1 = -679.746521699521 * HARTREE  # caffeine, charge +1
ROOT = Path(__file__).resolve().parent.parent
BOOT = json.load(open(ROOT / "tests" / "data" / "caffeine.json"))
CAFF = BOOT["cjson"]
results = []


def log(what, ok, detail=""):
    results.append((what, ok))
    print(f"[{'PASS' if ok else 'FAIL' if ok is False else 'INFO'}] {what}: {detail}", flush=True)


def read_exactly(sock, n):
    data = b""
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise ConnectionError("closed")
        data += chunk
    return data


def call(method, params=None, wait=False, timeout=120):
    opts = dict(params or {})
    if wait:
        opts.update(wait=True, timeout=timeout)
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": opts}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout + 15)
        s.connect(os.path.join(tempfile.gettempdir(), NAME))
        s.sendall(struct.pack(">I", len(body)) + body)
        (n,) = struct.unpack(">I", read_exactly(s, 4))
        reply = json.loads(read_exactly(s, n))
    if "error" in reply:
        raise RuntimeError(json.dumps(reply["error"]))
    res = reply.get("result")
    return res.get("data", res) if wait and isinstance(res, dict) else res


def tcall(method, params=None, **kw):
    t = time.time()
    try:
        return call(method, params, **kw), None, time.time() - t
    except Exception as exc:  # report, keep going
        return None, str(exc), time.time() - t


def coords(mol):
    return mol["atoms"]["coords"]["3d"]


def load(mol):
    call("loadMolecule", {"content": json.dumps(mol), "format": "cjson"})
    time.sleep(0.5)


def current():
    return json.loads(call("getMolecule", {"format": "cjson"})["content"])


def dist_rmsd(a, b):
    """Alignment-free RMSD over all interatomic distances (Angstrom)."""
    n = len(a) // 3
    p = [a[3 * i:3 * i + 3] for i in range(n)]
    q = [b[3 * i:3 * i + 3] for i in range(n)]
    tot, cnt = 0.0, 0
    for i in range(n):
        for j in range(i + 1, n):
            d = math.dist(p[i], p[j]) - math.dist(q[i], q[j])
            tot += d * d
            cnt += 1
    return math.sqrt(tot / cnt) if cnt else 0.0


def procs():
    out = subprocess.run(["ps", "-axo", "pid,ppid,command"], capture_output=True, text=True).stdout
    py = [l for l in out.splitlines() if "avogadro-surff SURFF" in l and "grep" not in l]
    # The main ORCA binary runs as ".../orca <job>.inp".
    orca = [l for l in out.splitlines()
            if any(os.path.basename(w) == "orca" for w in l.split()[2:3])]
    return len(py), len(orca)


def tmpdirs():
    return sorted(glob.glob(os.path.join(tempfile.gettempdir(), "avogadro-surff-*")))


# ----------------------------------------------------------------------------
tmp_before = tmpdirs()
env = dict(os.environ)
env.pop("OPI_ORCA", None)
if args.orca:
    env["OPI_ORCA"] = args.orca
APPLOG = os.path.join(tempfile.gettempdir(), f"{NAME}.log")
applog = open(APPLOG, "w")
app = subprocess.Popen([APP, "--rpc-name", NAME, "--skip-autosave"], env=env,
                       stdout=applog, stderr=subprocess.STDOUT)
for _ in range(120):
    try:
        call("moleculeInfo", timeout=5)
        break
    except Exception:
        time.sleep(0.5)
else:
    sys.exit("app never answered")
print(f"app up (pid {app.pid}); OPI_ORCA={'set' if 'OPI_ORCA' in env else 'unset'}", flush=True)

try:
    load(CAFF)
    info = call("moleculeInfo")
    log("caffeine loaded with bonds", info["atomCount"] == 24 and info["bondCount"] == 25,
        f"{info['atomCount']} atoms, {info['bondCount']} bonds")

    ff, err, _ = tcall("listForceFields", wait=True, timeout=60)
    log("SURFF offered", ff is not None and "SURFF" in ff.get("names", []),
        err or f"recommended={ff.get('recommended')} current={ff.get('current')}")

    r, err, dt = tcall("energy", {"method": "SURFF"}, wait=True, timeout=90)
    ok = r is not None and abs(r["energy"] - E_REF) < 0.05
    log("Force Field energy (cold start)", ok,
        err or f"{r['energy']:.4f} kJ/mol vs ref {E_REF:.4f}, {dt:.2f} s")
    r, err, dt = tcall("energy", {"method": "SURFF"}, wait=True, timeout=90)
    log("Force Field energy (second call)", r is not None and abs(r["energy"] - E_REF) < 0.05,
        err or f"{r['energy']:.4f}, {dt:.2f} s")

    r, err, dt = tcall("forces", {"method": "SURFF"}, wait=True, timeout=90)
    log("forces", r is not None and math.isfinite(r.get("rmsForce", float("nan"))),
        err or f"rms {r['rmsForce']:.3f} max {r['maxForce']:.3f} {r['unit']}, {dt:.2f} s")

    r, err, dt = tcall("optimize", {"method": "SURFF"}, wait=True, timeout=300)
    e_opt = r["energy"] if r else None
    log("optimize lowers energy", r is not None and e_opt < E_REF,
        err or f"{e_opt:.4f} (dE {e_opt - E_REF:.3f}) steps={r['steps']} "
               f"converged={r['converged']} reason={r['reason']}, {dt:.1f} s")
    opt_xyz = coords(current()) if r else None

    # ---- AutoOpt from a stretched caffeine (bonds kept) ---------------------
    stretched = copy.deepcopy(CAFF)
    coords(stretched)[:] = [1.3 * x for x in coords(CAFF)]
    load(stretched)
    start_xyz = coords(current())
    py0, orca0 = procs()
    t0 = time.time()
    r, err, _ = tcall("startAutoOptimize", {"method": "SURFF"})
    log("startAutoOptimize accepted", err is None, err or json.dumps(r))
    trace = []
    peak = (0, 0)
    for _ in range(45):
        time.sleep(2)
        xyz = coords(current())
        moved = dist_rmsd(xyz, start_xyz)
        to_opt = dist_rmsd(xyz, opt_xyz) if opt_xyz else float("nan")
        p = procs()
        peak = (max(peak[0], p[0]), max(peak[1], p[1]))
        trace.append((round(time.time() - t0, 1), round(moved, 3), round(to_opt, 3)))
        if len(trace) > 4 and trace[-1][1:] == trace[-4][1:]:
            break
    print("  t(s), dRMSD from start, dRMSD to Force-Field optimum:", trace, flush=True)
    call("stopAutoOptimize")
    time.sleep(1.5)
    final = current()
    log("AutoOpt moved atoms", trace[-1][1] > 0.05, f"dRMSD from start {trace[-1][1]} A")
    if opt_xyz:
        log("AutoOpt returned to the caffeine minimum (topology kept)", trace[-1][2] < 0.05,
            f"dRMSD to optimum {trace[-1][2]} A")
    log("bonds unchanged after AutoOpt", len(final["bonds"]["order"]) == 25,
        f"{len(final['bonds']['order'])} bonds")
    r, err, _ = tcall("energy", {"method": "SURFF"}, wait=True, timeout=90)
    if r and e_opt:
        log("energy after AutoOpt near optimize()", abs(r["energy"] - e_opt) < 5.0,
            f"{r['energy']:.4f} vs {e_opt:.4f} (diff {r['energy'] - e_opt:.3f} kJ/mol)")
    else:
        log("energy after AutoOpt", False, err)
    log("process peak during AutoOpt", None,
        f"surff python {peak[0]} (before {py0}), orca {peak[1]} (before {orca0})")
    time.sleep(3)
    log("no stray processes 3 s after stop", None, "surff python %d, orca %d" % procs())

    _, err, _ = tcall("undo")
    after_undo = coords(current())
    log("one undo restores the AutoOpt start", err is None and dist_rmsd(after_undo, start_xyz) < 1e-3,
        err or f"dRMSD to start {dist_rmsd(after_undo, start_xyz):.4f}")

    # ---- cation ---------------------------------------------------------------
    cation = copy.deepcopy(CAFF)
    cation.setdefault("properties", {})["totalCharge"] = 1
    load(cation)
    info = call("moleculeInfo")
    r, err, _ = tcall("energy", {"method": "SURFF"}, wait=True, timeout=90)
    log("cation (+1) energy", r is not None and abs(r["energy"] - E_REF_P1) < 0.05,
        err or f"charge {info['totalCharge']}: {r['energy']:.4f} vs {E_REF_P1:.4f}")
finally:
    app.terminate()
    try:
        app.wait(20)
    except subprocess.TimeoutExpired:
        app.kill()
    time.sleep(3)
    log("processes after app quit", None, "surff python %d, orca %d" % procs())
    leaked = [d for d in tmpdirs() if d not in tmp_before]
    log("temp dirs left behind", None, f"{len(leaked)} {leaked[:3]}")
    applog.close()
    fails = [w for w, ok in results if ok is False]
    print(f"\n{LABEL}: {sum(1 for _, ok in results if ok)} pass, {len(fails)} fail: {fails}")
    print(f"Avogadro's output: {APPLOG}")
    sys.exit(1 if fails else 0)
