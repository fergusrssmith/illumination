#!/usr/bin/env python3
"""
illumination_app.py - local web app for ray-traced seismic illumination.

Run:   python illumination_app.py          (then your browser opens http://127.0.0.1:8765)

Needs quick_illumination.py (the engine) in the same folder; it may also be named illumination.py.
Everything runs on this computer: files you add are copied into a working folder under your home
directory (or read in place if you give a path), and nothing is sent anywhere else.

Inputs
  1. Navigation   - P1/90 source navigation: many .nav files, or one .zip of them
  2. Velocity     - interval-velocity SEG-Y (TWT or depth). TWT cubes are tested RMS-vs-interval;
                    RMS cubes are converted with the Dix equation
  3. Horizon      - RokDoc-style ASCII (Inline Crossline Z; TWT or depth), or a flat depth
  optional        - seismic SEG-Y (coherence / RMS amplitude along the horizon), wells
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

_trapz = getattr(np, "trapezoid", None) or np.trapz

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = next((os.path.join(HERE, n) for n in ("quick_illumination.py", "illumination.py")
               if os.path.exists(os.path.join(HERE, n))), None)
if ENGINE is None:
    sys.exit("Put quick_illumination.py (the engine) in the same folder as illumination_app.py.")
_spec = importlib.util.spec_from_file_location("illum_engine", ENGINE)
E = importlib.util.module_from_spec(_spec)
sys.argv, _argv = [ENGINE], sys.argv
_spec.loader.exec_module(E)
sys.argv = _argv

WORK = os.path.join(os.path.expanduser("~"), "illumination_app_jobs")
JOBS = {}
QUALITY = {"quick": (150, 100), "standard": (75, 150), "fine": (37.5, 200)}
FIGS = [("why", "Why it is dark"), ("angle_stacks", "Angle stacks"), ("avo", "AVO"), ("qc", "Overview"),
        ("rays", "Ray paths"), ("veltype", "Velocity check")]


# ------------------------------------------------------------------ inspection (fast feedback before a run)
def _sig(path):
    if os.path.isdir(path):
        fs = sorted(os.listdir(path))
        return (path, len(fs), sum(os.path.getsize(os.path.join(path, f)) for f in fs))
    st = os.stat(path)
    return (path, st.st_size, st.st_mtime)


def inspect_nav(path):
    recs = E.read_p190_sources(path)
    if not recs:
        return dict(error="No P1/90 source (S) records found in these files.")
    lines = {}
    for ln, sid, sp, e, n in recs:
        lines.setdefault(ln, []).append((e, n))
    tracks = []
    for ln, pts in lines.items():
        a = np.array(pts); step = max(1, len(a) // 40)
        tracks.append(np.round(np.vstack([a[::step], a[-1:]]), 1).tolist())
    xy = np.array([(r[3], r[4]) for r in recs])
    nfiles = len(os.listdir(path)) if os.path.isdir(path) else 1
    return dict(files=nfiles, shots=len(recs), lines=len(lines), tracks=tracks,
                azimuth=E.nav_azimuth([np.array(p) for p in lines.values()]),
                enfield=E.is_enfield(set(lines)), sources=sorted({r[1] for r in recs}),
                bbox=[xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()],
                names=sorted(lines)[:6])


def inspect_vel(path, il_byte, xl_byte):
    vol, dx, dy, dz, z0, il, xl, world = E.load_segy(path, il_byte, xl_byte)
    out = dict(name=os.path.basename(path), shape=list(vol.shape), inline=[float(il[0]), float(il[-1])],
               xline=[float(xl[0]), float(xl[-1])], dx=dx, dy=dy, sample=dz, first=z0,
               vmin=float(vol[vol > 0].min()) if (vol > 0).any() else 0.0, vmax=float(vol.max()),
               nulls=float((vol <= 0).mean() * 100), has_world=world is not None)
    try:
        out["text"] = E.segy_text_header(path)[:1600]
    except Exception:
        out["text"] = ""
    if world is not None:
        cX, cY = world
        out["corners"] = [[float(cX[0] + cX[1] * a + cX[2] * b), float(cY[0] + cY[1] * a + cY[2] * b)]
                          for a, b in ((il[0], xl[0]), (il[-1], xl[0]), (il[-1], xl[-1]), (il[0], xl[-1]))]
    chk = E.velocity_type_check(vol, z0, dz, out["name"] + " " + out["text"])
    out["check"] = chk
    priv = dict(il=il, xl=xl, world=world, z0=z0, dz=dz)
    return out, priv


def inspect_hor(path, vel, priv, surface_v):
    pts = E.read_point_horizon(path)
    if pts is None:
        return dict(error="Not a 3-column horizon file (Inline, Crossline, Z).")
    il, xl, z, ztype = pts
    ok = np.isfinite(z)
    out = dict(points=int(ok.sum()), inline=[float(il.min()), float(il.max())], xline=[float(xl.min()), float(xl.max())],
               zmin=float(np.nanmin(z)), zmax=float(np.nanmax(z)), ztype=ztype)
    if priv is not None:
        inside = np.isin(il, priv["il"]) & np.isin(xl, priv["xl"]) & ok
        ncube = len(priv["il"]) * len(priv["xl"])
        out["coverage"] = float(inside.sum() / ncube * 100)
        out["used"] = float(inside.mean() * 100)
        if priv["world"] is not None:
            cX, cY = priv["world"]
            out["corners"] = [[float(cX[0] + cX[1] * a + cX[2] * b), float(cY[0] + cY[1] * a + cY[2] * b)]
                              for a, b in ((il.min(), xl.min()), (il.max(), xl.min()), (il.max(), xl.max()), (il.min(), xl.max()))]
        chk = vel["check"]
        if ztype == "twt" and chk.get("t_ms"):
            # depth of the mean horizon time under each reading of the velocity cube (mean trace)
            t = np.array(chk["t_ms"]); th = float(np.nanmean(z)); t0 = t[0]
            v = np.array(chk["v_mean"]); dix = np.array(chk["dix_mean"])
            tt = np.linspace(t0, max(th, t0), 200)
            v0 = v[0]; sv = surface_v if surface_v > 0 else v0
            over_int = (sv + v0) / 2 * t0 / 2000.0
            out["depth_if_interval"] = float(over_int + _trapz(np.interp(tt, t, v), tt) / 2000.0)
            out["depth_if_rms"] = float(v0 * t0 / 2000.0 + _trapz(np.interp(tt, t, dix), tt) / 2000.0)
            out["mean_twt"] = th
    return out


def inspect_las(path, ref):
    import glob
    files = sorted(glob.glob(os.path.join(path, "*"))) if os.path.isdir(path) else [path]
    wells = []
    for fp in files:
        try:
            w = E.read_las_header(fp)
        except Exception as ex:
            wells.append(dict(file=os.path.basename(fp), name=os.path.basename(fp), error=str(ex))); continue
        w["declared"] = E.crs_label(w.pop("crs")) if w.get("crs") else None
        w["crs_raw"] = E.read_las_header(fp)["crs"]
        if w["x"] is None or w["y"] is None:
            if w["lat"] is not None and w["lon"] is not None and ref and ref.get("a"):
                x, y = E.tm_forward(w["lat"], w["lon"], ref)
                w.update(x=float(x), y=float(y), projected=True)
            else:
                w["error"] = ("Only latitude/longitude in the header; add navigation first so it can be projected."
                              if w["lat"] is not None else "No X/Y or latitude/longitude in the LAS header.")
        elif w["lat"] is not None and w["lon"] is not None and ref and ref.get("a"):
            x, y = E.tm_forward(w["lat"], w["lon"], ref)
            w["resid"] = float(np.hypot(x - w["x"], y - w["y"]))
        wells.append(w)
    return wells


FAMILY = lambda c: E.DATUMS.get((c or {}).get("datum") or "", (None, None))[1]


def crs_compare(a, b, la, lb):
    """Compare two declared CRSs. Returns (status, text) or None when either says nothing useful."""
    if not a or not b:
        return None
    if a.get("zone") and b.get("zone") and a["zone"] != b["zone"]:
        return ("bad", f"{la} says UTM zone {a['zone']} but {lb} says zone {b['zone']}: these do not line up.")
    if a.get("zone") and b.get("zone") and a.get("south") is not None and b.get("south") is not None and a["south"] != b["south"]:
        return ("bad", f"{la} and {lb} are in different hemispheres of zone {a['zone']}.")
    fa, fb = FAMILY(a), FAMILY(b)
    if fa and fb and fa != fb:
        return ("bad", f"{la} is on {a['datum']} but {lb} is on {b['datum']}: expect a shift of tens to hundreds of metres.")
    if fa and fb:
        same = a["datum"] == b["datum"]
        return ("ok", f"Same datum as {lb} ({b['datum']})." if same else f"{a['datum']} and {b['datum']} agree to within a couple of metres.")
    if a.get("zone") and b.get("zone"):
        return ("ok", f"Same UTM zone as {lb}; one of them does not state a datum.")
    return None


def crs_report(out, navcrs, wells):
    """What each input says about its coordinate reference, and what can be checked numerically."""
    rows, ref, levels = [], None, []
    nav, vel = out.get("nav"), out.get("vel")
    def add(src, declared, checks):
        rows.append(dict(source=src, declared=declared, checks=[dict(s=c[0], t=c[1]) for c in checks if c]))
        levels.extend(c[0] for c in checks if c)
    if nav and not nav.get("error") and navcrs:
        crs, pts = navcrs
        checks = []
        if len(pts):
            cand = crs if crs and crs.get("a") else None
            inferred = False
            if cand is None:
                la, lo = np.median(pts[:, 0]), np.median(pts[:, 1])
                cand = E.make_utm(int((lo + 180) // 6) + 1, la < 0, (crs or {}).get("datum")); inferred = True
            e, n = E.tm_forward(pts[:, 0], pts[:, 1], cand)
            r = float(np.median(np.hypot(e - pts[:, 2], n - pts[:, 3])))
            if r < 3:
                ref = cand
                checks.append(("ok", f"Eastings and northings match the shots' latitude and longitude to {r:.1f} m"
                               + (f" assuming UTM zone {cand['zone']}{'S' if cand['south'] else 'N'} (not stated in the header)." if inferred else " with the stated projection.")))
            else:
                checks.append(("bad", f"Eastings and northings are {r:,.0f} m away from where the shots' latitude and longitude "
                               f"project with {E.crs_label(cand)}. The header and the coordinates disagree."))
        else:
            checks.append(("info", "No latitude and longitude in the shot records to test the projection against."))
            ref = crs if crs and crs.get("a") else None
        add("Navigation", E.crs_label(crs), checks)
    scrs = None
    if vel and not vel.get("error"):
        scrs = E.crs_from_text(vel.get("text", "") + " " + vel.get("name", ""))
        checks = []
        if vel.get("corners"):
            c = np.array(vel["corners"]); ctr = c.mean(0)
            if ref:
                la, lo = E.tm_inverse(ctr[0], ctr[1], ref)
                checks.append(("info", f"With the navigation's projection, the cube centre is at {abs(la):.3f}°{'S' if la < 0 else 'N'}, "
                               f"{abs(lo):.3f}°{'W' if lo < 0 else 'E'}. Check that this is where the survey is."))
            if nav and nav.get("bbox"):
                b = nav["bbox"]
                inside = b[0] <= ctr[0] <= b[2] and b[1] <= ctr[1] <= b[3]
                checks.append(("ok", "The cube sits under the shot lines.") if inside else
                              ("bad", "The cube centre lies outside the area covered by the shot lines."))
                az = [np.degrees(np.arctan2(*(c[k] - c[0]))) % 180 for k in (1, 3)]
                d = min(min(abs(a - nav["azimuth"]) % 90, 90 - abs(a - nav["azimuth"]) % 90) for a in az)
                checks.append(("ok", f"Its inline/crossline axes are parallel to the sail lines to within {d:.1f}°.") if d < 3 else
                              ("warn", f"Its axes are rotated {d:.1f}° from the sail lines. Common for reprocessed grids, "
                                       "but also what a wrong projection looks like."))
            checks.append(crs_compare(scrs, (navcrs or (None,))[0], "The SEG-Y text header", "the navigation"))
        else:
            checks.append(("warn", "No trace coordinates in the SEG-Y, so its position cannot be checked."))
        add("Velocity cube", E.crs_label(scrs) if scrs else "not stated in the text header", checks)
    for w in wells or []:
        if w.get("error"):
            add(f"Well {w['name']}", w.get("declared") or "not stated", [("warn", w["error"])]); continue
        checks = []
        if w.get("projected"):
            checks.append(("warn", "No X/Y in the header: position projected from its latitude and longitude with the navigation's projection."))
        if w.get("resid") is not None:
            checks.append(("ok", f"Its X/Y match its latitude and longitude to {w['resid']:.0f} m in the navigation's projection.") if w["resid"] < 30 else
                          ("bad", f"Its X/Y are {w['resid']:,.0f} m from where its latitude and longitude project. "
                                  "The well is probably in a different datum or zone."))
        if vel and vel.get("corners"):
            c = np.array(vel["corners"]); p = np.array([w["x"], w["y"]])
            u, v_ = c[1] - c[0], c[3] - c[0]
            a_, b_ = np.dot(p - c[0], u) / np.dot(u, u), np.dot(p - c[0], v_) / np.dot(v_, v_)
            if 0 <= a_ <= 1 and 0 <= b_ <= 1:
                checks.append(("ok", "Inside the velocity cube."))
            else:
                dist = np.hypot(*(p - c.mean(0)))
                checks.append(("warn" if dist < 30000 else "bad", f"Outside the velocity cube, {dist / 1000:,.1f} km from its centre."))
        checks.append(crs_compare(w.get("crs_raw"), (navcrs or (None,))[0] or scrs, "The LAS header", "the navigation"))
        add(f"Well {w['name']}", w.get("declared") or "not stated", checks)
    if not rows:
        return None
    if "bad" in levels:
        verdict = ("bad", "Something does not line up. Resolve the items marked below before trusting the maps.")
    elif "warn" in levels:
        verdict = ("warn", "Nothing contradicts, but some items could not be confirmed.")
    elif "ok" in levels:
        verdict = ("ok", "Everything that can be checked is consistent.")
    else:
        verdict = ("info", "Not enough information to check yet.")
    note = ("These checks catch a wrong zone, hemisphere, ellipsoid or a stated datum conflict. They cannot prove that two files "
            "share a datum when neither says so: a shift of up to a few hundred metres between unlabelled files would pass.")
    return dict(rows=rows, verdict=dict(s=verdict[0], t=verdict[1]), note=note, reference=E.crs_label(ref) if ref else None)


def inspect(job):
    f, cache, out, msgs = job["files"], job["cache"], {}, []
    def cached(kind, sig, fn):
        if cache.get(kind, (None,))[0] != sig:
            cache[kind] = (sig, fn())
        return cache[kind][1]
    if f.get("nav"):
        try:
            out["nav"] = cached("nav", _sig(f["nav"]), lambda: inspect_nav(f["nav"]))
        except Exception as ex:
            out["nav"] = dict(error=f"Could not read the navigation: {ex}")
    priv = None
    if f.get("vel"):
        try:
            v, priv = cached("vel", _sig(f["vel"]) + (job["il_byte"], job["xl_byte"]),
                             lambda: inspect_vel(f["vel"], job["il_byte"], job["xl_byte"]))
            out["vel"] = v
            if not v["has_world"]:
                msgs.append("The velocity SEG-Y has no usable trace coordinates, so the navigation cannot be placed on it. "
                            "Check the CDP X/Y headers (bytes 181/185).")
        except Exception as ex:
            out["vel"] = dict(error=f"Could not read the SEG-Y: {ex}")
    if f.get("hor"):
        try:
            out["hor"] = cached("hor", _sig(f["hor"]) + (cache.get("vel", (None,))[0], job["surface_v"]),
                                lambda: inspect_hor(f["hor"], out.get("vel"), priv, job["surface_v"]))
            if out["hor"].get("coverage") == 0:
                msgs.append("No horizon points match the cube's inline/crossline numbers. Is this horizon from the same "
                            "survey, and are the inline/crossline header bytes right?")
        except Exception as ex:
            out["hor"] = dict(error=f"Could not read the horizon: {ex}")
    if out.get("nav", {}).get("bbox") and out.get("vel", {}).get("corners"):
        c = np.array(out["vel"]["corners"]); b = out["nav"]["bbox"]
        if b[2] < c[:, 0].min() or b[0] > c[:, 0].max() or b[3] < c[:, 1].min() or b[1] > c[:, 1].max():
            msgs.append("The navigation does not overlap the velocity cube. Check both are in the same coordinate system.")
    navcrs = None
    if f.get("nav") and not out.get("nav", {}).get("error"):
        try:
            navcrs = cached("navcrs", _sig(f["nav"]), lambda: E.p190_crs(f["nav"]))
        except Exception:
            navcrs = None
    ref = navcrs[0] if navcrs and navcrs[0] and navcrs[0].get("a") else None
    wells = []
    if f.get("las"):
        try:
            wells = cached("las", _sig(f["las"]) + (E.crs_label(ref),), lambda: inspect_las(f["las"], ref))
        except Exception as ex:
            msgs.append(f"Could not read the LAS files: {ex}")
    out["las"] = [{k: v for k, v in w.items() if k != "crs_raw"} for w in wells]
    try:
        out["crs"] = crs_report(out, navcrs, wells)
    except Exception as ex:
        out["crs"] = None; msgs.append(f"Coordinate check failed: {ex}")
    out["messages"] = msgs
    out["have"] = {k: bool(f.get(k)) for k in ("nav", "vel", "hor", "seis", "las")}
    return E._jsonable(out)


# ------------------------------------------------------------------ saved runs
# Every run gets its own folder under <WORK>/runs with the figures, the maps (.npz), the summary, the log
# and run.json (name, date, settings, which input files). The list survives restarts of the app.
RUNS = os.path.join(WORK, "runs")


def _write_meta(folder, meta):
    with open(os.path.join(folder, "run.json"), "w") as fh:
        json.dump(meta, fh, indent=1)


def scan_runs():
    """id -> (folder, meta) for every finished run on disk, including results from earlier app versions."""
    found = {}
    if os.path.isdir(RUNS):
        for rid in os.listdir(RUNS):
            d = os.path.join(RUNS, rid); mp = os.path.join(d, "run.json")
            if os.path.exists(mp) and os.path.exists(os.path.join(d, "result_summary.json")):
                try:
                    with open(mp) as fh:
                        meta = json.load(fh)
                    if meta.get("state") == "done":
                        found[rid] = (d, meta)
                except (ValueError, OSError):
                    pass
    if os.path.isdir(WORK):                               # results saved before runs had their own folder
        for name in os.listdir(WORK):
            d = os.path.join(WORK, name, "out")
            if name != "runs" and os.path.exists(os.path.join(d, "result_summary.json")):
                mp = os.path.join(d, "run.json")
                meta = None
                if os.path.exists(mp):
                    try:
                        with open(mp) as fh:
                            meta = json.load(fh)
                    except (ValueError, OSError):
                        meta = None
                if meta is None:
                    ts = os.path.getmtime(os.path.join(d, "result_summary.json"))
                    meta = dict(id="old_" + name, name="Earlier run", created=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)),
                                state="done", params={}, inputs={}, paths={})
                found[meta["id"]] = (d, meta)
    return found


def run_payload(folder, meta):
    out = dict(state="done", run=meta["id"], name=meta.get("name", ""), created=meta.get("created", ""),
               inputs=meta.get("inputs", {}), params=meta.get("params", {}), folder=folder)
    out["figures"] = [dict(key=k, title=t, file=f"result_{k}.png") for k, t in FIGS
                      if os.path.exists(os.path.join(folder, f"result_{k}.png"))]
    with open(os.path.join(folder, "result_summary.json")) as fh:
        out["summary"] = json.load(fh)
    out["downloads"] = [n for n in sorted(os.listdir(folder)) if n not in ("run.json",)]
    lp = os.path.join(folder, "log.txt")
    out["log"] = open(lp, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(lp) else []
    return out


def list_runs():
    rows = []
    for rid, (folder, meta) in scan_runs().items():
        try:
            with open(os.path.join(folder, "result_summary.json")) as fh:
                sm = json.load(fh)
        except (ValueError, OSError):
            continue
        rows.append(dict(run=rid, name=meta.get("name", ""), created=meta.get("created", ""), inputs=meta.get("inputs", {}),
                         dead_pct=(sm.get("diagnosis") or {}).get("dead_pct"), shots=(sm.get("run") or {}).get("shots"),
                         seconds=(sm.get("run") or {}).get("seconds"), quality=(meta.get("params") or {}).get("quality"),
                         acquisition=(sm.get("run") or {}).get("acquisition")))
    rows.sort(key=lambda r: r["created"], reverse=True)
    return rows


# ------------------------------------------------------------------ running the engine
def start_run(job, p):
    f = job["files"]
    rid = time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    out_dir = os.path.join(RUNS, rid)
    os.makedirs(out_dir)
    base = lambda x: os.path.basename(str(x).rstrip("/\\")) if x else None
    hor_name = (f"Flat {p.get('flat_depth')} m" if p.get("horizon_mode") == "flat"
                else os.path.splitext(base(f.get("hor")) or "horizon")[0])
    meta = dict(id=rid, name=(p.get("name") or "").strip() or f"{hor_name}, {p.get('quality', 'standard')} detail",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"), state="running", params=p,
                inputs=dict(navigation=base(f.get("nav")), velocity=base(f.get("vel")), horizon=hor_name,
                            seismic=base(f.get("seis")), wells=len(p.get("wells", []))),
                paths={k: f.get(k) for k in ("nav", "vel", "hor", "seis", "las") if f.get(k)},
                header_bytes=[job["il_byte"], job["xl_byte"]])
    _write_meta(out_dir, meta)
    job["run"], job["meta"] = rid, meta
    step, nrays = QUALITY.get(p.get("quality", "standard"), QUALITY["standard"])
    wells = os.path.join(job["dir"], "wells.csv")
    with open(wells, "w") as fh:
        for w in p.get("wells", []):
            try:
                fh.write(f"{str(w['name']).replace(',', ' ')},{float(w['x'])},{float(w['y'])}\n")
            except (KeyError, ValueError, TypeError):
                pass
    cmd = [sys.executable, "-u", ENGINE, f["vel"], "--mode", "horizon", "--acquisition", "streamer", "--p190", f["nav"],
           "--shot-step", str(step), "--nrays", str(nrays), "--angle-bins", p.get("angle_bins", "8,19,30,41,52"),
           "--style", p.get("style", "clean"), "--no-show", "--out", os.path.join(out_dir, "result"),
           "--wells", wells, "--vel-type", p.get("vel_type", "auto"), "--line-filters", p.get("line_filters", "auto"),
           "--receivers", p.get("receivers", "ahead"), "--surface-velocity", str(p.get("surface_v", 1500)),
           "--iline-byte", str(job["il_byte"]), "--xline-byte", str(job["xl_byte"])]
    if p.get("horizon_mode") == "flat":
        cmd += ["--horizon-depth", str(p["flat_depth"])]
    else:
        cmd += ["--horizon", f["hor"]]
    if p.get("domain") == "time":
        cmd.append("--time-domain")
    if f.get("seis"):
        cmd += ["--seismic", f["seis"]]
    for key, flag in (("streamers", "--streamers"), ("streamer_sep", "--streamer-sep"), ("streamer_len", "--streamer-len"),
                      ("near_offset", "--near-offset"), ("offset_min", "--offset-min"), ("offset_max", "--offset-max"),
                      ("source_sep", "--source-sep")):
        if p.get(key) not in (None, ""):
            cmd += [flag, str(p[key])]
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    job.update(state="running", log=[], pct=2, stage="Reading inputs", t0=time.time(), out=out_dir)
    job["proc"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                   encoding="utf-8", errors="replace")

    def pump():
        for line in job["proc"].stdout:
            line = line.rstrip()
            if not line or "findfont" in line:
                continue
            if line.lstrip().startswith("shots ") and "/" in line:
                try:
                    a, b = line.split()[1].split("/")
                    job["pct"] = 15 + 65 * int(a) / int(b); job["stage"] = f"Tracing rays, shot {a} of {b}"
                except ValueError:
                    pass
                continue
            job["log"].append(line)
            for key, (pc, st) in {"velocity type check": (6, "Checking the velocity cube"),
                                  "time->depth": (10, "Converting time to depth"),
                                  "acquisition:": (14, "Placing the shots"),
                                  "_rays.png": (84, "Drawing figures"), "_avo.png": (92, "Diagnosing dead spots"),
                                  "_summary.json": (100, "Done")}.items():
                if key in line:
                    job["pct"], job["stage"] = pc, st
        rc = job["proc"].wait()
        if job["state"] == "cancelled":
            return
        job["state"] = "done" if rc == 0 and os.path.exists(os.path.join(out_dir, "result_summary.json")) else "failed"
        with open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(job["log"]))
        meta["state"] = job["state"]; _write_meta(out_dir, meta)
        if job["state"] == "done":
            job["pct"], job["stage"] = 100, "Done"
    threading.Thread(target=pump, daemon=True).start()


def status(job):
    out = dict(state=job.get("state", "idle"), pct=job.get("pct", 0), stage=job.get("stage", ""),
               log=job.get("log", [])[-400:], elapsed=time.time() - job["t0"] if job.get("t0") else 0)
    od = job.get("out")
    if od and job.get("state") == "done":
        out.update(run_payload(od, job["meta"]))
        out["log"] = job.get("log", [])[-400:]
    return out


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _job(self, q):
        return JOBS.get(q.get("job", [""])[0])

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/":
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/api/defaults":
            return self._send(200, E._jsonable(dict(acq={k: E.ACQ[k] for k in ("n_streamers", "streamer_sep", "streamer_len",
                              "near_offset", "offset_range", "source_sep")}, work=WORK)))
        job = self._job(q)
        if u.path.startswith("/files/"):
            _, _, rid, name = u.path.split("/", 3)
            hit = scan_runs().get(rid); name = os.path.basename(unquote(name))
            path = os.path.join(hit[0], name) if hit else None
            if not path or not os.path.exists(path):
                return self._send(404, dict(error="not found"))
            ctype = {"png": "image/png", "json": "application/json"}.get(name.rsplit(".", 1)[-1], "application/octet-stream")
            with open(path, "rb") as fh:
                return self._send(200, fh.read(), ctype)
        if u.path == "/api/runs":
            return self._send(200, dict(runs=list_runs(), folder=RUNS))
        if u.path == "/api/run_result":
            hit = scan_runs().get(q.get("run", [""])[0])
            if not hit:
                return self._send(404, dict(error="That saved run is no longer on disk."))
            return self._send(200, run_payload(*hit))
        if job is None:
            return self._send(404, dict(error="This session has expired. Reload the page."))
        if u.path == "/api/inspect":
            with job["lock"]:
                return self._send(200, inspect(job))
        if u.path == "/api/status":
            return self._send(200, status(job))
        self._send(404, dict(error="not found"))

    def do_POST(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        n = int(self.headers.get("Content-Length", 0))
        if u.path == "/api/new":
            jid = uuid.uuid4().hex[:10]
            d = os.path.join(WORK, time.strftime("%Y%m%d_%H%M%S_") + jid)
            os.makedirs(d)
            JOBS[jid] = dict(dir=d, files={}, cache={}, updir={}, il_byte=189, xl_byte=193, surface_v=1500.0, lock=threading.Lock())
            return self._send(200, dict(job=jid, dir=d))
        if u.path in ("/api/rename", "/api/delete"):
            hit = scan_runs().get(q.get("run", [""])[0])
            if not hit:
                return self._send(404, dict(error="That saved run is no longer on disk."))
            folder, meta = hit
            if u.path == "/api/rename":
                body = json.loads(self.rfile.read(n) or b"{}")
                meta["name"] = str(body.get("name", "")).strip()[:120] or meta.get("name", "Run")
                _write_meta(folder, meta)
                return self._send(200, dict(ok=True, name=meta["name"]))
            if any(j.get("out") == folder and j.get("state") == "running" for j in JOBS.values()):
                return self._send(409, dict(error="That run is still in progress."))
            shutil.rmtree(folder, ignore_errors=True)
            return self._send(200, dict(ok=True))
        job = self._job(q)
        if job is None:
            return self._send(404, dict(error="This session has expired. Reload the page."))
        kind = q.get("kind", [""])[0]
        if u.path == "/api/upload" and kind in ("nav", "vel", "hor", "seis", "las"):
            name = os.path.basename(unquote(q.get("name", ["file"])[0])) or "file"
            # each new selection gets a fresh folder, so files used by a saved run are never overwritten
            if kind not in ("nav", "las") or q.get("first", ["0"])[0] == "1" or kind not in job["updir"]:
                job["updir"][kind] = os.path.join(job["dir"], kind, uuid.uuid4().hex[:6])
            folder = job["updir"][kind]; os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, name)
            with open(path, "wb") as fh:
                left = n
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    fh.write(chunk); left -= len(chunk)
            if kind == "nav":
                if name.lower().endswith(".zip"):
                    with zipfile.ZipFile(path) as z:
                        for m in z.namelist():
                            if m.endswith("/") or m.lower().endswith((".pdf", ".zip")):
                                continue
                            with open(os.path.join(folder, os.path.basename(m)), "wb") as fo:
                                fo.write(z.read(m))
                    os.remove(path)
                job["files"]["nav"] = folder
            elif kind == "las":
                job["files"]["las"] = folder
            else:
                job["files"][kind] = path
            return self._send(200, dict(ok=True, name=name))
        body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        if u.path == "/api/path" and kind in ("nav", "vel", "hor", "seis", "las"):
            path = os.path.expanduser(str(body.get("path", "")).strip().strip('"'))
            if not os.path.exists(path):
                return self._send(400, dict(error=f"Nothing found at {path}"))
            job["files"][kind] = path
            return self._send(200, dict(ok=True, name=os.path.basename(path.rstrip("/\\"))))
        if u.path == "/api/clear":
            job["files"].pop(kind, None); job["cache"].pop(kind, None)
            return self._send(200, dict(ok=True))
        if u.path == "/api/settings":
            for k in ("il_byte", "xl_byte"):
                if k in body:
                    job[k] = int(body[k])
            if "surface_v" in body:
                job["surface_v"] = float(body["surface_v"])
            return self._send(200, dict(ok=True))
        if u.path == "/api/run":
            if job.get("state") == "running":
                return self._send(409, dict(error="A run is already in progress."))
            miss = [lab for k, lab in (("nav", "navigation"), ("vel", "velocity cube")) if not job["files"].get(k)]
            if body.get("horizon_mode") != "flat" and not job["files"].get("hor"):
                miss.append("horizon")
            if miss:
                return self._send(400, dict(error="Still needed: " + ", ".join(miss) + "."))
            start_run(job, body)
            return self._send(200, dict(ok=True))
        if u.path == "/api/reuse":                     # attach a saved run's input files to this session again
            hit = scan_runs().get(q.get("run", [""])[0])
            if not hit:
                return self._send(404, dict(error="That saved run is no longer on disk."))
            meta = hit[1]; back, gone = {}, []
            for k, pth in (meta.get("paths") or {}).items():
                if pth and os.path.exists(pth):
                    job["files"][k] = pth; back[k] = os.path.basename(pth.rstrip("/\\"))
                else:
                    gone.append(k)
            hb = meta.get("header_bytes")
            if hb:
                job["il_byte"], job["xl_byte"] = int(hb[0]), int(hb[1])
            job["cache"].clear()
            return self._send(200, dict(restored=back, missing=gone, params=meta.get("params", {})))
        if u.path == "/api/cancel":
            if job.get("state") == "running":
                job["state"] = "cancelled"; job["stage"] = "Cancelled"
                job["proc"].terminate()
            return self._send(200, dict(ok=True))
        self._send(404, dict(error="not found"))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Illumination</title>
<style>
:root{--bg:#f5f5f3;--panel:#ffffff;--ink:#1d1d1f;--ink2:#6e6e73;--line:#e3e3df;--blue:#2a78d6;--blue2:#e7f0fc;
--orange:#eb6834;--green:#1b9b6c;--amber:#b97800;--red:#d03b3b;--r:12px}
*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font:14px/1.45 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Inter,"Helvetica Neue",Arial,sans-serif;-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}
.app{display:grid;grid-template-columns:minmax(360px,430px) 1fr;height:100vh}
.side{overflow:auto;padding:28px 24px 32px;border-right:1px solid var(--line);background:var(--panel)}
.main{overflow:auto;padding:28px 32px 40px}
h1{font-size:26px;font-weight:650;letter-spacing:-.02em;margin:0 0 4px}
.lede{color:var(--ink2);margin:0 0 26px;max-width:46ch}
.step{padding:18px 0;border-top:1px solid var(--line)}
.step h2{font-size:15px;font-weight:600;margin:0 0 2px;display:flex;gap:10px;align-items:baseline}
.num{flex:none;width:22px;height:22px;border-radius:50%;background:var(--ink);color:#fff;font-size:12px;font-weight:600;display:inline-grid;place-items:center;transform:translateY(-1px)}
.num.ok{background:var(--green)}
.hint{color:var(--ink2);font-size:13px;margin:0 0 10px 32px}
.drop{margin-left:32px;border:1.5px dashed #cfcfca;border-radius:var(--r);padding:14px 16px;cursor:pointer;transition:border-color .15s,background .15s;background:#fafaf8}
.drop:hover,.drop.over{border-color:var(--blue);background:var(--blue2)}
.drop:focus-visible{outline:2px solid var(--blue);outline-offset:2px}
.drop b{font-weight:600}.drop span{color:var(--ink2);font-size:13px;display:block}
.drop.has{border-style:solid;border-color:var(--line);background:#fff;cursor:default}
.bar{height:4px;border-radius:2px;background:var(--line);margin-top:8px;overflow:hidden}.bar i{display:block;height:100%;width:0;background:var(--blue);transition:width .2s}
.link{background:none;border:0;padding:0;color:var(--blue);cursor:pointer;font-size:13px}
.link:hover{text-decoration:underline}
.row{margin:8px 0 0 32px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input[type=text],input[type=number],select{border:1px solid #d2d2cd;border-radius:8px;padding:6px 9px;background:#fff;min-width:0}
input:focus-visible,select:focus-visible,button:focus-visible{outline:2px solid var(--blue);outline-offset:1px}
.facts{margin:10px 0 0 32px;font-size:13px;color:var(--ink2)}
.facts strong{color:var(--ink);font-weight:600}
.note{margin:10px 0 0 32px;padding:10px 12px;border-radius:10px;font-size:13px;background:#f4f4f1}
.note.warn{background:#fff6e0;color:#6b4a00}.note.bad{background:#fdecec;color:#8a1f1f}.note.good{background:#e8f6f0;color:#0e5c40}
.note ul{margin:6px 0 0;padding-left:18px}.note li{margin:2px 0}
.seg{display:inline-flex;border:1px solid #d2d2cd;border-radius:9px;overflow:hidden;background:#fff}
.seg label{padding:5px 11px;font-size:13px;cursor:pointer;border-left:1px solid #d2d2cd}
.seg label:first-child{border-left:0}.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label:has(input:checked){background:var(--ink);color:#fff}
.seg label:has(input:focus-visible){outline:2px solid var(--blue);outline-offset:-2px}
details{border-top:1px solid var(--line);padding:14px 0}
summary{cursor:pointer;font-weight:600;font-size:15px;list-style:none;display:flex;justify-content:space-between}
summary::after{content:"+";color:var(--ink2);font-weight:400}details[open] summary::after{content:"–"}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 14px;margin-top:12px}
.grid label{font-size:12.5px;color:var(--ink2);display:flex;flex-direction:column;gap:4px}
.grid .wide{grid-column:1/-1}
.run{position:sticky;bottom:-32px;background:linear-gradient(transparent,var(--panel) 28%);padding:26px 0 0;margin-top:8px}
.go{width:100%;border:0;border-radius:12px;background:var(--blue);color:#fff;font-weight:600;font-size:15px;padding:12px;cursor:pointer}
.go:disabled{background:#c7c7c2;cursor:not-allowed}.go.stop{background:#fff;color:var(--red);border:1px solid #e6c4c4}
.prog{margin-top:10px;font-size:13px;color:var(--ink2)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px 22px}
.maphead{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px}
.maphead h3{font-size:15px;font-weight:600;margin:0}.legend{display:flex;gap:16px;font-size:12.5px;color:var(--ink2);flex-wrap:wrap}
.legend i{display:inline-block;width:14px;height:0;border-top:2px solid;vertical-align:middle;margin-right:5px}
svg.map{width:100%;height:min(62vh,640px);display:block}
.empty{display:grid;place-items:center;height:min(62vh,640px);color:var(--ink2);text-align:center}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--line);margin:0 0 18px;flex-wrap:wrap}
.tabs button{border:0;background:none;padding:9px 13px;cursor:pointer;color:var(--ink2);border-bottom:2px solid transparent;margin-bottom:-1px}
.tabs button[aria-selected=true]{color:var(--ink);border-color:var(--ink);font-weight:600}
.figure img{width:100%;border-radius:10px;border:1px solid var(--line);cursor:zoom-in;background:#fff}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:0;border:1px solid var(--line);border-radius:14px;overflow:hidden;margin-bottom:22px}
.stats div{padding:14px 16px;border-left:1px solid var(--line)}.stats div:first-child{border-left:0}
.stats b{display:block;font-size:22px;font-weight:650;letter-spacing:-.01em;font-variant-numeric:tabular-nums}.stats span{font-size:12.5px;color:var(--ink2)}
h4{font-size:15px;margin:22px 0 8px;font-weight:600}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line)}
th{font-weight:500;color:var(--ink2);font-size:12.5px}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr.key td{font-weight:600}
.split{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:8px 0 6px;background:var(--line)}
.split i{display:block}
.keyline{font-size:12.5px;color:var(--ink2);display:flex;gap:16px;flex-wrap:wrap}.keyline i{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px}
pre{background:#f4f4f1;border-radius:10px;padding:12px;font-size:12px;overflow:auto;max-height:300px;white-space:pre-wrap}
.wells input{width:100%}.wells td{padding:3px 6px 3px 0;border:0}
.rhead{display:flex;justify-content:space-between;align-items:baseline;gap:16px;flex-wrap:wrap;margin-bottom:14px}
.rhead h3{font-size:17px;font-weight:650;margin:0;letter-spacing:-.01em}.rhead span{color:var(--ink2);font-size:13px}
#saved td{vertical-align:middle}#saved input.nm{border-color:transparent;background:transparent;width:100%;font-weight:600;padding:4px 6px;margin-left:-6px}
#saved input.nm:hover{border-color:#d2d2cd}#saved input.nm:focus{background:#fff;border-color:#d2d2cd}
#saved tr.cur td{background:#f3f7fd}#saved .acts{white-space:nowrap;text-align:right}#saved .acts button{margin-left:14px}
.link.danger{color:var(--red)}
.chip{display:inline-block;border-radius:999px;padding:2px 10px;font-size:12.5px;font-weight:600}
.chip.ok{background:#e8f6f0;color:#0e5c40}.chip.warn{background:#fff6e0;color:#6b4a00}.chip.bad{background:#fdecec;color:#8a1f1f}.chip.info{background:#f0f0ed;color:var(--ink2)}
.crs td{vertical-align:top}.crs ul{margin:0;padding:0;list-style:none}.crs li{padding-left:18px;position:relative;margin:0 0 4px}
.crs li::before{content:"";position:absolute;left:2px;top:7px;width:8px;height:8px;border-radius:50%;background:#b9b9b4}
.crs li.ok::before{background:var(--green)}.crs li.warn::before{background:#e0a000}.crs li.bad::before{background:var(--red)}
#busy{margin-top:20px;padding:0;overflow:hidden;background:#0b1a2b;border-color:#0b1a2b;position:relative}
#busy canvas{display:block;width:100%;height:300px}
#busy .cap{position:absolute;left:20px;bottom:16px;right:20px;color:#dbe7f5;font-size:13.5px;display:flex;justify-content:space-between;gap:16px;pointer-events:none}
#busy .cap b{font-weight:600;color:#fff}
dialog{border:0;padding:0;background:none;max-width:96vw;max-height:96vh}dialog::backdrop{background:rgba(20,20,22,.72)}dialog img{max-width:96vw;max-height:94vh;border-radius:8px;cursor:zoom-out}
@media (max-width:900px){.app{grid-template-columns:1fr;height:auto}.side{border-right:0;border-bottom:1px solid var(--line)}.stats{grid-template-columns:1fr 1fr}.stats div:nth-child(3){border-left:0}}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}
</style></head><body>
<div class="app">
<aside class="side">
  <h1>Illumination</h1>
  <p class="lede">Ray-traces your actual survey through the velocity model and shows which parts of a target horizon each angle stack really sees. <button class="link" id="savedlink" hidden></button></p>

  <section class="step" id="s-nav"><h2><span class="num">1</span>Navigation</h2>
    <p class="hint">P1/90 source navigation. Add all the .nav files, or one zip of them.</p>
    <div class="drop" tabindex="0" data-kind="nav" data-multi="1"><b>Choose navigation files</b><span>or drop them here</span></div>
    <div class="row"><button class="link" data-path="nav">Use a folder path on this computer instead</button></div>
    <div class="facts" id="f-nav"></div></section>

  <section class="step" id="s-vel"><h2><span class="num">2</span>Velocity</h2>
    <p class="hint">A 3D velocity SEG-Y in two-way time or depth. Time cubes are tested to see whether they are interval or RMS.</p>
    <div class="drop" tabindex="0" data-kind="vel"><b>Choose a velocity SEG-Y</b><span>or drop it here. Large files are fine.</span></div>
    <div class="row"><button class="link" data-path="vel">Use a file path on this computer instead</button></div>
    <div class="facts" id="f-vel"></div>
    <div id="veltype" hidden>
      <div class="row"><span style="font-size:13px;color:var(--ink2)">Treat as</span>
        <span class="seg" id="vt"><label><input type="radio" name="vt" value="auto" checked>Auto</label><label><input type="radio" name="vt" value="interval">Interval</label><label><input type="radio" name="vt" value="rms">RMS, convert with Dix</label></span></div>
      <div class="note" id="n-vel"></div></div></section>

  <section class="step" id="s-hor"><h2><span class="num">3</span>Target horizon</h2>
    <p class="hint">Inline, crossline and time or depth, as exported from RokDoc. Its dip is used for the reflections.</p>
    <div class="row" style="margin-top:0;margin-bottom:10px"><span class="seg" id="hm"><label><input type="radio" name="hm" value="file" checked>Horizon file</label><label><input type="radio" name="hm" value="flat">Flat depth</label></span></div>
    <div id="hor-file"><div class="drop" tabindex="0" data-kind="hor"><b>Choose a horizon file</b><span>or drop it here</span></div>
      <div class="row"><button class="link" data-path="hor">Use a file path on this computer instead</button></div></div>
    <div id="hor-flat" class="row" hidden><input type="number" id="flat" value="2000" style="width:110px"> <span style="color:var(--ink2);font-size:13px">metres below datum</span></div>
    <div class="facts" id="f-hor"></div><div id="n-hor"></div></section>

  <details><summary>Streamer spread</summary>
    <p class="hint" style="margin:10px 0 0">Set these for your survey; they come from the acquisition and processing reports. The starting values are an 8-streamer push-reverse spread.</p>
    <div class="grid">
      <label>Streamers<input type="number" id="p-streamers"></label>
      <label>Streamer separation (m)<input type="number" id="p-streamer_sep"></label>
      <label>Streamer length (m)<input type="number" id="p-streamer_len"></label>
      <label>Source to nearest receiver (m)<input type="number" id="p-near_offset"></label>
      <label>Smallest offset kept (m)<input type="number" id="p-offset_min"></label>
      <label>Largest offset kept (m)<input type="number" id="p-offset_max"></label>
      <label>Source separation (m)<input type="number" id="p-source_sep"></label>
      <label>Streamers are<select id="p-receivers"><option value="ahead">ahead of the source (push-reverse)</option><option value="behind">behind the source (conventional)</option></select></label>
      <label class="wide">Line filters<select id="p-line_filters"><option value="auto">Automatic</option><option value="enfield">Enfield M5: valid shot ranges, processed lines, baseline east</option><option value="none">None: use every shot in the files</option></select></label>
    </div></details>
  <details><summary>Analysis</summary>
    <div class="grid">
      <label class="wide">Angle stack edges (degrees)<input type="text" id="p-angle_bins" value="8,19,30,41,52"></label>
      <label>Detail<select id="p-quality"><option value="quick">Quick, about a minute</option><option value="standard" selected>Standard, a few minutes</option><option value="fine">Fine, slower and smoother</option></select></label>
      <label>Figure style<select id="p-style"><option value="clean">Clean</option><option value="rokdoc">RokDoc</option><option value="hrs">Hampson-Russell</option></select></label>
      <label>Cube is in<select id="p-domain"><option value="auto">Automatic, from the horizon</option><option value="time">Two-way time</option><option value="depth">Depth</option></select></label>
      <label>Velocity at the surface (m/s)<input type="number" id="p-surface_v" value="1500"></label>
      <label>Inline header byte<input type="number" id="p-il" value="189"></label>
      <label>Crossline header byte<input type="number" id="p-xl" value="193"></label>
    </div></details>
  <details><summary>Wells and seismic</summary>
    <p class="hint" style="margin:10px 0 8px">Wells are marked on every map and get their own angle curves. Add LAS files and their surface X/Y is read from the header.</p>
    <div class="drop" tabindex="0" data-kind="las" data-multi="1" style="margin-left:0"><b>Choose LAS files</b><span>one or many</span></div>
    <div class="row" style="margin-left:0;margin-bottom:10px"><button class="link" data-path="las">Use a folder path on this computer instead</button></div>
    <table class="wells"><thead><tr><th>Name</th><th>Easting</th><th>Northing</th><th></th></tr></thead><tbody id="wells"></tbody></table>
    <div class="row" style="margin-left:0"><button class="link" id="addwell">Add a well by hand</button></div>
    <p class="hint" style="margin:16px 0 8px">A seismic SEG-Y in two-way time adds coherence and amplitude along the horizon to the diagnosis.</p>
    <div class="drop" tabindex="0" data-kind="seis" style="margin-left:0"><b>Choose a seismic SEG-Y</b><span>optional</span></div>
    <div class="row" style="margin-left:0"><button class="link" data-path="seis">Use a file path on this computer instead</button></div></details>

  <div class="run"><input type="text" id="runname" placeholder="Name this run (optional)" aria-label="Name for this run" style="width:100%;margin-bottom:8px"><button class="go" id="go" disabled>Run illumination</button><div class="prog" id="prog">Add the navigation, velocity and horizon to begin.</div></div>
</aside>

<main class="main">
  <div class="card" id="mapcard">
    <div class="maphead"><h3>Survey</h3><div class="legend"><span><i style="color:#2a78d6"></i>Shot lines</span><span><i style="color:#1d1d1f"></i>Velocity cube</span><span><i style="color:#eb6834;border-top-style:dashed"></i>Horizon</span><span>● Wells</span><span>North is up</span></div></div>
    <div id="map"><div class="empty"><div><b style="color:var(--ink);font-weight:600">Nothing to show yet</b><br>Add files on the left and the survey is drawn here,<br>so you can see that they line up before running.</div></div></div>
  </div>
  <div id="msgs"></div>
  <div class="card" id="crs" hidden style="margin-top:20px"></div>
  <div class="card" id="busy" hidden><canvas aria-hidden="true"></canvas><div class="cap"><span><b id="busy-t">Working</b> <span id="busy-s"></span></span><span id="busy-n"></span></div></div>
  <div class="card" id="results" hidden style="margin-top:20px"><div class="rhead" id="rhead"></div><div class="tabs" id="tabs" role="tablist"></div><div id="panel"></div></div>
  <div class="card" id="saved" hidden style="margin-top:20px"></div>
</main></div>
<dialog id="zoom"><img alt=""></dialog>
<script>
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let job=null, info={}, timer=null, defaults={}, wells=[], pending=0;
const fmt=(n,d=0)=>n==null?"–":Number(n).toLocaleString("en-US",{maximumFractionDigits:d,minimumFractionDigits:d});
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
async function api(path,opt){const r=await fetch(path,opt);const j=await r.json().catch(()=>({error:"Unexpected reply"}));if(!r.ok)throw new Error(j.error||r.statusText);return j}
function setDrop(kind,html,has){const d=$(`.drop[data-kind=${kind}]`);d.innerHTML=html;d.classList.toggle("has",!!has)}

function upload(kind,files){
  files=[...files]; if(!files.length)return;
  const total=files.reduce((a,f)=>a+f.size,0); let done=0;
  setDrop(kind,`<b>Adding ${files.length>1?files.length+" files":esc(files[0].name)}</b><span>${fmt(total/1e6,1)} MB</span><div class="bar"><i></i></div>`,true);
  const bar=$(`.drop[data-kind=${kind}] .bar i`);
  const one=(i)=>new Promise((res,rej)=>{const f=files[i],x=new XMLHttpRequest();
    x.open("POST",`/api/upload?job=${job}&kind=${kind}&first=${i==0?1:0}&name=${encodeURIComponent(f.name)}`);
    x.upload.onprogress=e=>{bar.style.width=(100*(done+e.loaded)/total)+"%"};
    x.onload=()=>{done+=f.size;x.status==200?res():rej(new Error("Upload failed"))};x.onerror=()=>rej(new Error("Upload failed"));x.send(f)});
  (async()=>{try{for(let i=0;i<files.length;i++)await one(i);
      setDrop(kind,`<b>${files.length>1?files.length+" files":esc(files[0].name)}</b><span>${fmt(total/1e6,1)} MB · <button class="link" data-clear="${kind}">Remove</button></span>`,true);
      refresh(kind)}catch(e){setDrop(kind,`<b>Could not add that</b><span>${esc(e.message)}. Choose again.</span>`,false)}})();
}
function pick(kind,multi){const i=document.createElement("input");i.type="file";if(multi)i.multiple=true;i.onchange=()=>upload(kind,i.files);i.click()}
$$(".drop").forEach(d=>{const k=d.dataset.kind,m=d.dataset.multi;
  d.addEventListener("click",e=>{if(e.target.dataset.clear){clearKind(k);return} if(!d.classList.contains("has"))pick(k,m)});
  d.addEventListener("keydown",e=>{if((e.key=="Enter"||e.key==" ")&&!d.classList.contains("has")){e.preventDefault();pick(k,m)}});
  d.addEventListener("dragover",e=>{e.preventDefault();d.classList.add("over")});d.addEventListener("dragleave",()=>d.classList.remove("over"));
  d.addEventListener("drop",e=>{e.preventDefault();d.classList.remove("over");upload(k,e.dataTransfer.files)})});
const LABEL={nav:["Choose navigation files","or drop them here"],vel:["Choose a velocity SEG-Y","or drop it here. Large files are fine."],hor:["Choose a horizon file","or drop it here"],seis:["Choose a seismic SEG-Y","optional"],las:["Choose LAS files","one or many"]};
async function clearKind(k){await api(`/api/clear?job=${job}&kind=${k}`,{method:"POST"});setDrop(k,`<b>${LABEL[k][0]}</b><span>${LABEL[k][1]}</span>`,false);refresh()}
$$("[data-path]").forEach(b=>b.onclick=()=>{const k=b.dataset.path;const row=b.parentElement;
  row.innerHTML=`<input type="text" placeholder="C:\\data\\..." style="flex:1"><button class="link">Use this path</button>`;
  const inp=row.querySelector("input");inp.focus();
  const go=async()=>{try{const r=await api(`/api/path?job=${job}&kind=${k}`,{method:"POST",body:JSON.stringify({path:inp.value})});
     setDrop(k,`<b>${esc(r.name)}</b><span>read in place · <button class="link" data-clear="${k}">Remove</button></span>`,true);refresh(k)}
     catch(e){inp.style.borderColor="var(--red)";inp.title=e.message;row.querySelector("button").textContent=e.message}};
  row.querySelector("button").onclick=go;inp.onkeydown=e=>{if(e.key=="Enter")go()}});

async function refresh(kind){
  if(kind=="vel")$("#f-vel").innerHTML="Reading the cube and testing the velocities…";
  if(kind=="nav")$("#f-nav").innerHTML="Reading the navigation…";
  if(kind=="hor")$("#f-hor").innerHTML="Reading the horizon…";
  pending++;busy(true,"Reading your files",{nav:"the navigation",vel:"the velocity cube",hor:"the horizon",las:"the wells",seis:"the seismic"}[kind]||"");
  try{info=await api(`/api/inspect?job=${job}`)}catch(e){$("#msgs").innerHTML=`<div class="note bad" style="margin:16px 0 0">${esc(e.message)}</div>`;return}
  finally{pending--;if(!pending&&!running())busy(false)}
  const lasNames=new Set((info.las||[]).filter(w=>!w.error).map(w=>w.name));
  const manual=wells.filter(w=>!w.las&&!lasNames.has(w.name));
  wells=[...(info.las||[]).filter(w=>!w.error).map(w=>({name:w.name,x:Math.round(w.x*10)/10,y:Math.round(w.y*10)/10,las:w.file})),...manual];drawWells();
  render();
}
function render(){
  const n=info.nav,v=info.vel,h=info.hor;
  $("#f-nav").innerHTML=!n?"":n.error?`<span style="color:var(--red)">${esc(n.error)}</span>`:
    `<strong>${fmt(n.shots)}</strong> shots on <strong>${n.lines}</strong> lines, sailing at <strong>${fmt(n.azimuth,1)}°</strong> and back.`+(n.enfield?" Recognised as Enfield Monitor 5, so its line filters apply.":"");
  const C=info.crs;$("#crs").hidden=!C;
  if(C)$("#crs").innerHTML=`<div class="maphead"><h3>Coordinate reference</h3><span class="chip ${C.verdict.s}">${esc(C.verdict.t)}</span></div>
    <table class="crs"><thead><tr><th style="width:17%">Input</th><th style="width:25%">What it says</th><th>What was checked</th></tr></thead><tbody>`+
    C.rows.map(r=>`<tr><td>${esc(r.source)}</td><td>${esc(r.declared)}</td><td><ul>${r.checks.map(c=>`<li class="${c.s}">${esc(c.t)}</li>`).join("")||"<li>Nothing to check yet.</li>"}</ul></td></tr>`).join("")+
    `</tbody></table><p style="color:var(--ink2);font-size:12.5px;margin:12px 0 0;max-width:95ch">${esc(C.note)}</p>`;
  $("#f-vel").innerHTML=!v?"":v.error?`<span style="color:var(--red)">${esc(v.error)}</span>`:
    `<strong>${v.shape[0]} × ${v.shape[1]} × ${v.shape[2]}</strong> samples, inlines ${fmt(v.inline[0])}–${fmt(v.inline[1])}, crosslines ${fmt(v.xline[0])}–${fmt(v.xline[1])}. Bins ${fmt(v.dx,1)} × ${fmt(v.dy,1)} m, samples every ${fmt(v.sample,1)} from ${fmt(v.first)}. Velocities ${fmt(v.vmin)}–${fmt(v.vmax)} m/s`+(v.nulls>0.05?`, ${fmt(v.nulls,1)}% null`:"")+".";
  const timeCube=h&&!h.error?h.ztype=="twt":($("#p-domain").value=="time");
  const showVT=v&&!v.error&&v.check&&($("#p-domain").value!="depth")&&(timeCube||$("#p-domain").value=="time"||!h);
  $("#veltype").hidden=!showVT;
  if(showVT){const c=v.check,cls=c.type=="interval"?"good":c.type=="rms"?"warn":"warn";
    const head={interval:"This looks like interval velocity.",rms:"This looks like RMS velocity. It will be converted to interval with the Dix equation.",ambiguous:"This could be interval or RMS. It is treated as interval unless you say otherwise."}[c.type];
    let depth="";
    if(h&&h.depth_if_interval)depth=`<div style="margin-top:8px">At the horizon's mean time (${fmt(h.mean_twt)} ms) the target would be about <strong>${fmt(h.depth_if_interval)} m</strong> deep if this is interval velocity, or <strong>${fmt(h.depth_if_rms)} m</strong> if it is RMS. Compare with your well depths.</div>`;
    $("#n-vel").className="note "+cls;$("#n-vel").innerHTML=`<strong>${head}</strong><ul>${c.evidence.slice(1).map(e=>`<li>${esc(e)}</li>`).join("")}</ul>${depth}`}
  $("#f-hor").innerHTML=!h?"":h.error?`<span style="color:var(--red)">${esc(h.error)}</span>`:
    `<strong>${fmt(h.points)}</strong> points in ${h.ztype=="twt"?"two-way time":"depth"}, ${fmt(h.zmin)}–${fmt(h.zmax)} ${h.ztype=="twt"?"ms":"m"}.`+(h.coverage!=null?` Covers <strong>${fmt(h.coverage)}%</strong> of the cube.`:"");
  $("#msgs").innerHTML=(info.messages||[]).map(m=>`<div class="note warn" style="margin:16px 0 0">${esc(m)}</div>`).join("");
  const flat=$("input[name=hm]:checked").value=="flat";
  const ok={nav:n&&!n.error,vel:v&&!v.error,hor:flat||(h&&!h.error)};
  [["#s-nav","nav"],["#s-vel","vel"],["#s-hor","hor"]].forEach(([s,k])=>$(s+" .num").classList.toggle("ok",!!ok[k]));
  const ready=ok.nav&&ok.vel&&ok.hor;
  if(!running()){$("#go").disabled=!ready;$("#prog").textContent=ready?"Ready. A standard run takes a few minutes.":"Add the navigation, velocity and horizon to begin."}
  drawMap();
}
function drawMap(){
  const n=info.nav,v=info.vel,h=info.hor,pts=[];
  if(n&&n.tracks)n.tracks.forEach(t=>t.forEach(p=>pts.push(p)));
  if(v&&v.corners)v.corners.forEach(p=>pts.push(p));
  wells.forEach(w=>{if(isFinite(w.x)&&isFinite(w.y)&&w.x&&w.y)pts.push([+w.x,+w.y])});
  if(!pts.length){return}
  let x0=Math.min(...pts.map(p=>p[0])),x1=Math.max(...pts.map(p=>p[0])),y0=Math.min(...pts.map(p=>p[1])),y1=Math.max(...pts.map(p=>p[1]));
  if(v&&v.corners){const cx=v.corners.map(p=>p[0]),cy=v.corners.map(p=>p[1]);const m=3000;   // frame on the cube, with context
    x0=Math.max(x0,Math.min(...cx)-m);x1=Math.min(x1,Math.max(...cx)+m);y0=Math.max(y0,Math.min(...cy)-m);y1=Math.min(y1,Math.max(...cy)+m)}
  const pad=Math.max(x1-x0,y1-y0)*0.05||100;x0-=pad;x1+=pad;y0-=pad;y1+=pad;const W=x1-x0,H=y1-y0,px=Math.max(W,H)/700;
  const P=p=>`${(p[0]-x0).toFixed(1)},${(y1-p[1]).toFixed(1)}`;
  let s=`<svg class="map" viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Map of the shot lines, velocity cube and horizon">`;
  if(n&&n.tracks)s+=`<g fill="none" stroke="#2a78d6" stroke-width="${px*0.9}" opacity=".55">`+n.tracks.map(t=>`<polyline points="${t.map(P).join(" ")}"/>`).join("")+"</g>";
  if(h&&h.corners)s+=`<polygon points="${h.corners.map(P).join(" ")}" fill="#eb6834" fill-opacity=".07" stroke="#eb6834" stroke-width="${px*1.6}" stroke-dasharray="${px*7} ${px*5}"/>`;
  if(v&&v.corners)s+=`<polygon points="${v.corners.map(P).join(" ")}" fill="#1d1d1f" fill-opacity=".04" stroke="#1d1d1f" stroke-width="${px*1.8}"/>`;
  wells.forEach(w=>{if(w.x&&w.y){const p=[+w.x,+w.y];s+=`<circle cx="${p[0]-x0}" cy="${y1-p[1]}" r="${px*4.5}" fill="#1d1d1f" stroke="#fff" stroke-width="${px*1.5}"/><text x="${p[0]-x0+px*8}" y="${y1-p[1]+px*4}" font-size="${px*12}" fill="#1d1d1f" paint-order="stroke" stroke="#fff" stroke-width="${px*3}">${esc(w.name||"")}</text>`}});
  const nice=[100,200,500,1000,2000,5000,10000,20000].find(k=>k>W*0.12)||50000;
  s+=`<g transform="translate(${px*14},${H-px*16})"><line x2="${nice}" stroke="#6e6e73" stroke-width="${px*1.4}"/><text y="${-px*6}" font-size="${px*11.5}" fill="#6e6e73">${nice>=1000?nice/1000+" km":nice+" m"}</text></g>`;
  s+=`</svg>`;
  $("#map").innerHTML=s;
}
// wells
function drawWells(){$("#wells").innerHTML=wells.map((w,i)=>`<tr><td><input type="text" value="${esc(w.name||"")}" data-i="${i}" data-f="name" aria-label="Well name" title="${w.las?"from "+esc(w.las):"added by hand"}"></td><td><input type="number" value="${w.x||""}" data-i="${i}" data-f="x" aria-label="Easting"></td><td><input type="number" value="${w.y||""}" data-i="${i}" data-f="y" aria-label="Northing"></td><td><button class="link" data-del="${i}">Remove</button></td></tr>`).join("")}
$("#wells").addEventListener("input",e=>{const t=e.target;if(t.dataset.f){wells[+t.dataset.i][t.dataset.f]=t.value;drawMap()}});
$("#wells").addEventListener("click",e=>{if(e.target.dataset.del){wells.splice(+e.target.dataset.del,1);drawWells();drawMap()}});
$("#addwell").onclick=()=>{wells.push({name:"",x:"",y:""});drawWells()};
// options
$$("input[name=hm]").forEach(r=>r.onchange=()=>{const flat=$("input[name=hm]:checked").value=="flat";$("#hor-file").hidden=flat;$("#hor-flat").hidden=!flat;render()});
$("#p-domain").onchange=render;
["#p-il","#p-xl","#p-surface_v"].forEach(s=>$(s).onchange=async()=>{await api(`/api/settings?job=${job}`,{method:"POST",body:JSON.stringify({il_byte:$("#p-il").value,xl_byte:$("#p-xl").value,surface_v:$("#p-surface_v").value})});refresh("vel")});
// run
const running=()=>timer!==null;
$("#go").onclick=async()=>{
  if(running()){await api(`/api/cancel?job=${job}`,{method:"POST"});return}
  const p={quality:$("#p-quality").value,style:$("#p-style").value,angle_bins:$("#p-angle_bins").value.replace(/\s/g,""),domain:$("#p-domain").value,
    vel_type:$("input[name=vt]:checked").value,line_filters:$("#p-line_filters").value,receivers:$("#p-receivers").value,surface_v:$("#p-surface_v").value,
    horizon_mode:$("input[name=hm]:checked").value,flat_depth:$("#flat").value,wells:wells.filter(w=>w.name&&w.x&&w.y),name:$("#runname").value};
  ["streamers","streamer_sep","streamer_len","near_offset","offset_min","offset_max","source_sep"].forEach(k=>p[k]=$("#p-"+k).value);
  try{await api(`/api/run?job=${job}`,{method:"POST",body:JSON.stringify(p)})}catch(e){$("#prog").innerHTML=`<span style="color:var(--red)">${esc(e.message)}</span>`;return}
  $("#go").textContent="Stop the run";$("#go").classList.add("stop");$("#results").hidden=true;busy(true,"Starting","");
  timer=setInterval(poll,900);poll();
};
async function poll(){
  let s;try{s=await api(`/api/status?job=${job}`)}catch(e){return}
  if(s.state=="running"){$("#prog").innerHTML=`${esc(s.stage)} · ${fmt(s.elapsed)} s<div class="bar"><i style="width:${s.pct}%"></i></div>`;
    busy(true,s.stage,`${fmt(s.pct)}%`);return}
  clearInterval(timer);timer=null;busy(false);$("#go").textContent="Run illumination";$("#go").classList.remove("stop");
  if(s.state=="done"){$("#prog").textContent=`Finished in ${fmt(s.summary.run.seconds)} s and saved. Results are on the right.`;$("#runname").value="";showResults(s);loadSaved()}
  else if(s.state=="cancelled"){$("#prog").textContent="Run stopped."}
  else{$("#prog").innerHTML=`<span style="color:var(--red)">The run stopped with an error.</span> The last lines of the log are on the right.`;
    $("#results").hidden=false;$("#tabs").innerHTML="";$("#panel").innerHTML=`<h4 style="margin-top:0">What the engine reported</h4><pre>${esc(s.log.slice(-40).join("\n"))}</pre>`}
}
const when=iso=>{const d=new Date(iso);return isNaN(d)?"":d.toLocaleString(undefined,{day:"numeric",month:"short",year:"numeric",hour:"2-digit",minute:"2-digit"})};
let current=null;
function showResults(s){
  current=s.run;$$("#saved tr").forEach(r=>r.classList.toggle("cur",r.dataset.run==current));
  $("#rhead").innerHTML=`<div><h3>${esc(s.name||"Results")}</h3><span>Computed ${esc(when(s.created))}${s.inputs&&s.inputs.velocity?` from ${esc(s.inputs.velocity)}`:""}</span></div>`+
    (s.params&&Object.keys(s.params).length?`<button class="link" id="reuse">Load these inputs and settings</button>`:"");
  const rb=$("#reuse");if(rb)rb.onclick=()=>reuse(s.run);
  const R=$("#results");R.hidden=false;const tabs=[{key:"summary",title:"Summary"},...s.figures,{key:"log",title:"Log"}];
  $("#tabs").innerHTML=tabs.map((t,i)=>`<button role="tab" aria-selected="${i==0}" data-k="${t.key}">${esc(t.title)}</button>`).join("");
  const show=k=>{$$("#tabs button").forEach(b=>b.setAttribute("aria-selected",b.dataset.k==k));
    if(k=="summary")$("#panel").innerHTML=summaryHTML(s);
    else if(k=="log")$("#panel").innerHTML=`<pre style="max-height:60vh">${esc(s.log.join("\n"))}</pre>`;
    else{const f=s.figures.find(x=>x.key==k);$("#panel").innerHTML=`<div class="figure"><img src="/files/${s.run}/${f.file}?t=${Date.now()}" alt="${esc(f.title)}"></div>`}};
  $("#tabs").onclick=e=>{if(e.target.dataset.k)show(e.target.dataset.k)};show("summary");R.scrollIntoView({behavior:"smooth",block:"start"});
}
// ---- saved runs
async function loadSaved(){
  let d;try{d=await api("/api/runs")}catch(e){return}
  const L=d.runs,S=$("#saved"),K=$("#savedlink");
  K.hidden=!L.length;K.textContent=L.length?`Open a saved run (${L.length})`:"";S.hidden=!L.length;if(!L.length)return;
  S.innerHTML=`<div class="maphead"><h3>Saved runs</h3><span style="color:var(--ink2);font-size:12.5px">Kept in ${esc(d.folder)}</span></div>
   <table><thead><tr><th>Name</th><th>Computed</th><th>Inputs</th><th class="n">Poorly lit</th><th></th></tr></thead><tbody>`+
   L.map(r=>`<tr data-run="${esc(r.run)}" class="${r.run==current?"cur":""}"><td><input class="nm" type="text" value="${esc(r.name)}" aria-label="Run name"></td>
     <td>${esc(when(r.created))}</td><td style="color:var(--ink2)">${esc([r.inputs.horizon,r.inputs.velocity].filter(Boolean).join(", ")||"not recorded")}${r.acquisition=="ideal"?" (ideal geometry)":""}</td>
     <td class="n">${r.dead_pct==null?"–":fmt(r.dead_pct,1)+"%"}</td><td class="acts"><button class="link" data-a="open">Open</button><button class="link danger" data-a="del">Delete</button></td></tr>`).join("")+`</tbody></table>`;
}
$("#saved").addEventListener("click",async e=>{const a=e.target.dataset.a,tr=e.target.closest("tr");if(!a||!tr)return;const run=tr.dataset.run;
  if(a=="open"){try{showResults(await api(`/api/run_result?run=${run}`))}catch(err){e.target.textContent=err.message}}
  if(a=="del"){e.target.textContent="Delete for good?";e.target.dataset.a="del2";setTimeout(()=>{if(e.target.isConnected){e.target.textContent="Delete";e.target.dataset.a="del"}},4000)}
  if(a=="del2"){try{await api(`/api/delete?run=${run}`,{method:"POST"});if(current==run){$("#results").hidden=true;current=null}loadSaved()}catch(err){e.target.textContent=err.message}}});
$("#saved").addEventListener("change",async e=>{if(e.target.classList.contains("nm")){const run=e.target.closest("tr").dataset.run;
  const r=await api(`/api/rename?run=${run}`,{method:"POST",body:JSON.stringify({name:e.target.value})});e.target.value=r.name;if(current==run)$("#rhead h3").textContent=r.name}});
$("#savedlink").onclick=()=>$("#saved").scrollIntoView({behavior:"smooth",block:"start"});
async function reuse(run){
  let r;try{r=await api(`/api/reuse?job=${job}&run=${run}`,{method:"POST"})}catch(e){$("#reuse").textContent=e.message;return}
  const p=r.params||{},set=(id,v)=>{if(v!=null&&v!==""&&$(id))$(id).value=v};
  ["streamers","streamer_sep","streamer_len","near_offset","offset_min","offset_max","source_sep","receivers","line_filters","angle_bins","quality","style","domain","surface_v"].forEach(k=>set("#p-"+k,p[k]));
  if(p.vel_type){const x=$(`input[name=vt][value=${p.vel_type}]`);if(x)x.checked=true}
  if(p.horizon_mode){const x=$(`input[name=hm][value=${p.horizon_mode}]`);if(x){x.checked=true;x.onchange()}}
  set("#flat",p.flat_depth);
  Object.entries(r.restored).forEach(([k,name])=>{if(LABEL[k])setDrop(k,`<b>${esc(name)}</b><span>from the saved run · <button class="link" data-clear="${k}">Remove</button></span>`,true)});
  wells=(p.wells||[]).filter(w=>!w.las).map(w=>({name:w.name,x:w.x,y:w.y}));drawWells();
  const miss=r.missing.map(k=>({nav:"navigation",vel:"velocity cube",hor:"horizon",seis:"seismic",las:"LAS files"}[k]||k));
  $("#reuse").textContent=miss.length?`Settings loaded. No longer on disk: ${miss.join(", ")}`:"Inputs and settings loaded";
  await refresh();document.querySelector(".side").scrollTo({top:0,behavior:"smooth"});
}
const VT={rms:"RMS",interval:"interval",ambiguous:"ambiguous (interval or RMS)"};
function summaryHTML(s){
  const S=s.summary,d=S.diagnosis||{},a=S.acquisition||{},vc=S.velocity_check;
  let h=`<div class="stats"><div><b>${fmt(d.dead_pct,1)}%</b><span>of the horizon is poorly lit</span></div><div><b>${fmt(a.shots_used)}</b><span>shots traced, of ${fmt((a.shots||0)+(a.baseline_shots||0))} valid</span></div><div><b>${fmt(S.run.rays)}</b><span>rays</span></div><div><b>${fmt(S.run.seconds)} s</b><span>run time</span></div></div>`;
  if(d.factors&&d.factors.length){
    h+=`<h4 style="margin-top:0">Why the dark areas are dark</h4><div class="split"><i style="width:${d.shadow_pct}%;background:#2a78d6"></i><i style="width:${d.missed_pct}%;background:#eb6834"></i><i style="width:${d.lost_pct}%;background:#1baf7a"></i></div>
    <div class="keyline"><span><i style="background:#2a78d6"></i>Few rays reach the horizon, ${fmt(d.shadow_pct)}%</span><span><i style="background:#eb6834"></i>Reflected but missed the streamers or offsets, ${fmt(d.missed_pct)}%</span><span><i style="background:#1baf7a"></i>Reflected then left the model, ${fmt(d.lost_pct)}%</span></div>
    <table style="margin-top:14px"><thead><tr><th>What the dark areas have in common</th><th class="n">In dark area</th><th class="n">In lit area</th><th class="n">Times more common</th></tr></thead><tbody>`+
    d.factors.map(f=>`<tr class="${f.dead>=30&&f.lift>=2?"key":""}"><td>${esc(f.name)}</td><td class="n">${fmt(f.dead)}%</td><td class="n">${fmt(f.lit)}%</td><td class="n">${fmt(f.lift,1)}</td></tr>`).join("")+`</tbody></table>`}
  else h+=`<div class="note good" style="margin:0">No part of the horizon falls below ${d.threshold} of the well-lit level.</div>`;
  if(S.wells&&S.wells.length)h+=`<h4>At the wells</h4><table><thead><tr><th>Well</th><th class="n">Inline</th><th class="n">Crossline</th><th class="n">Horizon depth (m)</th><th class="n">Illumination</th><th class="n">Largest lit angle</th><th class="n">Far ÷ near</th></tr></thead><tbody>`+
    S.wells.map(w=>`<tr><td>${esc(w.name)}</td><td class="n">${fmt(w.inline)}</td><td class="n">${fmt(w.xline)}</td><td class="n">${fmt(w.depth)}</td><td class="n">${fmt(w.illumination,2)}</td><td class="n">${fmt(w.max_lit_angle)}°</td><td class="n">${fmt(w.far_near,2)}</td></tr>`).join("")+`</tbody></table>`;
  h+=`<h4>What was assumed</h4><table><tbody>`;
  if(vc)h+=`<tr><td>Velocity cube</td><td>Looked ${esc(VT[vc.type]||vc.type)}; used as ${esc(VT[vc.used]||vc.used)}${vc.forced?" (your choice)":""}${vc.used=="rms"?", converted with the Dix equation":""}</td></tr>`;
  if(a.spread)h+=`<tr><td>Streamer spread</td><td>${fmt(a.spread.n_streamers)} streamers of ${fmt(a.spread.streamer_len)} m, ${fmt(a.spread.streamer_sep)} m apart, ${a.spread.ahead?"ahead of":"behind"} the source; offsets ${fmt(a.spread.offset_range[0])}–${fmt(a.spread.offset_range[1])} m</td></tr>
     <tr><td>Navigation</td><td>${fmt(a.passes)} line passes sailing at ${fmt(a.sail_azimuth,1)}°${a.enfield_filters?"; Enfield M5 line filters applied":""}${a.baseline_shots?`; ${fmt(a.baseline_shots)} east-edge shots modelled from the pre-plot`:""}</td></tr>`;
  h+=`<tr><td>Angle stacks</td><td>${esc(S.run.angle_bins.split(",").join("°, "))}°</td></tr></tbody></table>`;
  h+=`<h4>Files</h4><p style="color:var(--ink2);font-size:13px;margin:0 0 8px">Saved in ${esc(s.folder)}</p><div class="keyline">`+s.downloads.map(n=>`<a class="link" href="/files/${s.run}/${encodeURIComponent(n)}" download>${esc(n)}</a>`).join("")+`</div>`;
  return h;
}
// ---- the waiting animation: a boat shoots rays that bend through layers and bounce off a salt dome, pockets and the walls
const RT=(()=>{
  const cv=$("#busy canvas"),cx=cv.getContext("2d");let W=0,H=0,raf=0,rays=[],boat=0,dir=1,hits=0,t=0,flash=[];
  const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
  const L=[{y:.34,a:.035,k:1.3,p:0,c:"#3f6a94"},{y:.56,a:.05,k:.9,p:1.7,c:"#55809f"},{y:.8,a:.03,k:1.9,p:.6,c:"#7c97a8"}];
  const f=(l,x)=>H*(l.y+l.a*Math.sin(l.k*x/W*6.283+l.p)+l.a*.4*Math.sin(3.1*x/W*6.283+l.p*2));
  const df=(l,x)=>{const e=1;return(f(l,x+e)-f(l,x-e))/(2*e)};
  // the obstacles are the logo image; its transparency is the collision shape, so rays bounce off the real outline
  let blobs=[],mask=null;const MW=96;let MH=96,ASP=1;const LOGO=new Image();
  LOGO.onload=()=>{ASP=LOGO.width/LOGO.height;MH=Math.round(MW/ASP);const o=document.createElement("canvas");o.width=MW;o.height=MH;
    const c=o.getContext("2d");c.drawImage(LOGO,0,0,MW,MH);const d=c.getImageData(0,0,MW,MH).data;let a=new Float32Array(MW*MH);
    for(let i=0;i<MW*MH;i++)a[i]=d[i*4+3];const raw=a.slice();
    for(let p=0;p<2;p++){const q=a.slice();for(let y=1;y<MH-1;y++)for(let x=1;x<MW-1;x++){let s=0;for(let j=-1;j<2;j++)for(let i=-1;i<2;i++)s+=q[(y+j)*MW+x+i];a[y*MW+x]=s/9}}
    const gx=new Float32Array(MW*MH),gy=new Float32Array(MW*MH);
    for(let y=1;y<MH-1;y++)for(let x=1;x<MW-1;x++){gx[y*MW+x]=a[y*MW+x+1]-a[y*MW+x-1];gy[y*MW+x]=a[(y+1)*MW+x]-a[(y-1)*MW+x]}
    mask={a:raw,gx,gy};if(W)place()};
  LOGO.src="data:image/png;base64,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";
  function place(){const mk=(x,y,h)=>({x:x-h*ASP/2,y:y-h/2,w:h*ASP,h});
    blobs=[mk(W*.62,H*.63,H*.46),mk(W*.19,H*.47,54),mk(W*.87,H*.43,46),mk(W*.4,H*.86,50)]}
  function solid(b,x,y){const u=(x-b.x)/b.w,v=(y-b.y)/b.h;if(!mask||u<0||u>=1||v<0||v>=1)return null;
    const k=Math.floor(v*MH)*MW+Math.floor(u*MW);return mask.a[k]>90?[mask.gx[k]/b.w,mask.gy[k]/b.h]:null}
  function size(){const r=cv.getBoundingClientRect(),d=devicePixelRatio||1;W=r.width;H=r.height;cv.width=W*d;cv.height=H*d;cx.setTransform(d,0,0,d,0,0);
    place();
    cx.fillStyle="#0b1a2b";cx.fillRect(0,0,W,H)}
  const SEA=30,COL=["#8fd3ff","#6fb6ff","#ffd27a","#ffac5e","#ff8a5c"];
  function shoot(){const n=9;for(let i=0;i<n;i++){const a=Math.PI/2+(i-(n-1)/2)*.17+(Math.random()-.5)*.08;
    rays.push({x:boat,y:SEA+2,dx:Math.cos(a),dy:Math.sin(a),b:0,life:900,px:boat,py:SEA+2})}}
  function reflect(r,nx,ny){const m=Math.hypot(nx,ny);nx/=m;ny/=m;const d=r.dx*nx+r.dy*ny;r.dx-=2*d*nx;r.dy-=2*d*ny;r.b++}
  function step(r){
    const ox=r.x,oy=r.y;r.x+=r.dx*3;r.y+=r.dy*3;r.life--;
    if(r.x<2||r.x>W-2){r.dx=-r.dx;r.x=Math.max(2,Math.min(W-2,r.x));r.b++}
    if(r.y>H-2){r.dy=-Math.abs(r.dy);r.y=H-2;r.b++}
    for(const l of L){const s0=oy-f(l,ox),s1=r.y-f(l,r.x);
      if(s0*s1<0){if(Math.random()<.42){reflect(r,-df(l,r.x),1);r.x=ox;r.y=oy}else{const bend=(s1>0?-1:1)*.1*Math.sign(r.dx||1);const c=Math.cos(bend),s=Math.sin(bend),dx=r.dx*c-r.dy*s;r.dy=r.dx*s+r.dy*c;r.dx=dx}break}}
    for(const b of blobs){const n=solid(b,r.x,r.y);if(n){if(Math.hypot(n[0],n[1])>1e-6)reflect(r,n[0],n[1]);else{r.dx=-r.dx;r.dy=-r.dy;r.b++}r.x=ox;r.y=oy;break}}
    if(r.y<=SEA){if(r.dy<0&&r.b>0){hits++;flash.push({x:r.x,t:18});return false}r.dy=Math.abs(r.dy);r.y=SEA+1}
    return r.life>0&&r.b<9}
  function scene(){
    cx.fillStyle="rgba(11,26,43,.03)";cx.fillRect(0,0,W,H);
    cx.lineWidth=1.2;for(const l of L){cx.strokeStyle=l.c;cx.globalAlpha=.12;cx.beginPath();for(let x=0;x<=W;x+=8){const y=f(l,x);x?cx.lineTo(x,y):cx.moveTo(x,y)}cx.stroke()}
    if(mask){cx.globalAlpha=.3;cx.shadowColor="rgba(150,205,255,.18)";cx.shadowBlur=9;for(const b of blobs)cx.drawImage(LOGO,b.x,b.y,b.w,b.h);cx.shadowBlur=0}cx.globalAlpha=1;
    cx.fillStyle="#0b1a2b";cx.fillRect(0,0,W,SEA-1);cx.strokeStyle="#4f86b8";cx.beginPath();for(let x=0;x<=W;x+=6){const y=SEA+Math.sin(x*.05+t*.05)*1.5;x?cx.lineTo(x,y):cx.moveTo(x,y)}cx.stroke();
    const sx=boat-dir*24;cx.strokeStyle="#7fb2df";cx.setLineDash([3,4]);cx.beginPath();cx.moveTo(sx,SEA-3);cx.lineTo(sx-dir*150,SEA-3);cx.stroke();cx.setLineDash([]);
    cx.fillStyle="#f4f7fb";cx.beginPath();cx.moveTo(boat-13*dir,SEA-12);cx.lineTo(boat+15*dir,SEA-12);cx.lineTo(boat+8*dir,SEA-3);cx.lineTo(boat-10*dir,SEA-3);cx.closePath();cx.fill();cx.fillRect(boat-3,SEA-19,6,7);
    flash=flash.filter(q=>q.t-->0);for(const q of flash){cx.fillStyle=`rgba(255,220,140,${q.t/18})`;cx.beginPath();cx.arc(q.x,SEA-3,2+ (18-q.t)*.5,0,6.283);cx.fill()}}
  function frame(){t++;boat+=dir*.9;if(boat>W-40||boat<40)dir=-dir;if(t%26==0)shoot();scene();
    cx.lineWidth=1.5;cx.lineCap="round";rays=rays.filter(r=>{r.px=r.x;r.py=r.y;const ok=step(r);cx.strokeStyle=COL[Math.min(r.b,COL.length-1)];cx.beginPath();cx.moveTo(r.px,r.py);cx.lineTo(r.x,r.y);cx.stroke();return ok});
    $("#busy-n").textContent=hits?`${hits.toLocaleString("en-US")} pretend rays recorded`:"";raf=requestAnimationFrame(frame)}
  return{start(){if(raf)return;size();boat=W*.2;rays=[];hits=0;if(still){for(let i=0;i<260;i++){if(i%30==0)shoot();frame0()}return}raf=requestAnimationFrame(frame)},
    stop(){cancelAnimationFrame(raf);raf=0}};
  function frame0(){t++;boat+=2;scene();rays=rays.filter(r=>{const ox=r.x,oy=r.y,ok=step(r);cx.strokeStyle=COL[Math.min(r.b,4)];cx.beginPath();cx.moveTo(ox,oy);cx.lineTo(r.x,r.y);cx.stroke();return ok})}
})();
function busy(on,title,sub){const b=$("#busy");if(on){b.hidden=false;$("#busy-t").textContent=title||"Working";$("#busy-s").textContent=sub||"";RT.start()}else{b.hidden=true;RT.stop()}}
addEventListener("resize",()=>{if(!$("#busy").hidden){RT.stop();RT.start()}});
document.addEventListener("click",e=>{if(e.target.matches(".figure img")){$("#zoom img").src=e.target.src;$("#zoom").showModal()}else if(e.target.closest("#zoom"))$("#zoom").close()});
(async()=>{defaults=await api("/api/defaults");const a=defaults.acq;
  $("#p-streamers").value=a.n_streamers;$("#p-streamer_sep").value=a.streamer_sep;$("#p-streamer_len").value=a.streamer_len;$("#p-near_offset").value=a.near_offset;
  $("#p-offset_min").value=a.offset_range[0];$("#p-offset_max").value=a.offset_range[1];$("#p-source_sep").value=a.source_sep;
  job=(await api("/api/new",{method:"POST"})).job;drawWells();loadSaved()})();
</script></body></html>
"""


def main():
    os.makedirs(RUNS, exist_ok=True)
    port = int(os.environ.get("ILLUMINATION_PORT", 8765))
    for p in range(port, port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", p), Handler)
            break
        except OSError:
            continue
    else:
        sys.exit("No free port found.")
    url = f"http://127.0.0.1:{p}"
    print(f"Illumination is running at {url}  (engine: {os.path.basename(ENGINE)})\nKeep this window open; press Ctrl+C to stop.")
    if not os.environ.get("ILLUMINATION_NO_BROWSER"):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
