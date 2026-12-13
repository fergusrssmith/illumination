#!/usr/bin/env python3
"""
quick_illumination.py  -  "quick and dirty" 3D ray-traced illumination from a velocity model.

Two modes
---------
oneway   Shoot a fan of rays from every shot on a surface grid and accumulate ray
         path length per voxel. With equal-solid-angle fans, ray-path density is a
         fair proxy for source-side energy (geometrical spreading + focusing /
         defocusing), ignoring transmission loss and attenuation.
         Output: a 3D illumination volume (same grid as the input model).

horizon  Two-way, target-oriented. Rays go down, reflect specularly off a target
         horizon (using its local dip), come back up, and are counted only if they
         emerge within --max-offset of their source (i.e. a receiver would have
         recorded them, assuming a full receiver patch around each shot).
         Outputs, for AVO screening (all relative: 1 = that quantity's well-lit level):
           - total illumination + azimuth-sector coverage
           - one illumination map per incidence-angle range (--angle-bins), i.e. what
             each angle stack "sees"
           - max usable angle: highest angle range lit contiguously from near
           - 90th-percentile incidence angle
           - far/near balance (log2 ratio)
           - angle histogram for the whole horizon; click any map to add a location
         Windows are interactive (one-way: depth/inline/xline sliders); PNGs are saved too.

Inputs
------
  SEG-Y   (needs `segyio`)   regular 3D cube, depth domain, velocity in m/s or ft/s
  HDF5    (needs `h5py`)     e.g. a RokDoc export; give --h5-dataset (or it picks the
                             first 3D dataset) and --h5-order for the axis order
  .npy                       3D array (inline, crossline, depth), mainly for testing

All maths is in local grid coordinates: x = inline index * dx, y = xline index * dy,
z = sample index * dz (+ z0). Survey rotation is ignored (fine for illumination).

Example
-------
  python quick_illumination.py model.sgy --mode oneway  --shot-spacing 200 --nrays 400
  python quick_illumination.py model.sgy --mode horizon --horizon-depth 3000 --max-offset 4000
  python quick_illumination.py model.h5  --h5-dataset /Vp --h5-order zxy --dx 25 --dy 25 --dz 10 ...

Caveats: high-frequency (ray) approximation; the model is smoothed before tracing;
no transmission loss, no Q, no multiples. Treat results as relative/qualitative.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter

# Hard-coded default input (used when no model path is given on the command line)
DEFAULT_MODEL = r"C:\path\to\Vint.sgy"            # interval-velocity cube (edit this, or pass a path on the command line)
DEFAULT_HORIZON = r"C:\path\to\horizon.txt"       # RokDoc ASCII (Inline Crossline Z)

# Optional: a seismic SEG-Y in TWT on the same survey (e.g. Full_Stack_8_41 exported from RokDoc). When set,
# coherence (semblance) and RMS amplitude are extracted along the horizon for the dead-spot diagnosis.
DEFAULT_SEISMIC = None   # e.g. r"C:\path\to\Full_Stack.sgy"

# Wells drawn on the maps: (name, Easting, Northing). Empty by default - pass --wells with a CSV of
# "name,x,y" lines, or LAS files (their header X/Y is used); the web app reads LAS files directly.
DEFAULT_WELLS = []

# ---------------------------------------------------------------- acquisition (Enfield Monitor 5)
# Source positions come from the source-vessel P1/90 files; the receiver spread is built around each shot
# from the parameters below. Sources: WesternGeco Final Operations Report (FFOR-9877) and the CGGVeritas
# Enfield M5 4D PreSDM Final Processing Report (2011).
DEFAULT_P190 = r"C:\path\to\p190.zip"             # zip of FILE_*.nav (UKOOA P1/90)
ACQ = dict(
    layout="push-reverse",      # source vessel behind the streamer tail buoys -> receivers AHEAD of the source
    ahead=True,
    n_streamers=8, streamer_sep=100.0, streamer_len=2800.0, group_interval=12.5, streamer_depth=7.0,
    source_sep=50.0, source_depth=5.0, shot_interval=18.75,   # flip-flop, 18.75 m per shot
    near_offset=580.0,          # minimum offset (processing report 1.1, SEG-Y header C12)
    offset_range=(587.0, 3213.0),   # offsets kept in processing (report 2.9, C27)
    sail_azimuth=22.029,        # grid azimuth of the sail lines (shot both ways: 22 / 202 deg)
    source_crossline={1: 25.0, 2: -25.0},   # P1/90 H0900/H0901: source 1 at +25 m (starboard), 2 at -25 m
)
# Lines in the Enfield M5 processing: all Enfield (EN) passes + 4 Cimatti sail lines (processing QC note
# "CMT sail lines included in Enfield", 20 Jan 2011). Shots that repeat an already-kept position (within
# --dedupe m across-line) count once, mimicking the 4D binning that kept one trace per bin and offset;
# infills shot beside a prime line are kept, because they add coverage.
PROCESSED_CMT = {"CMT1006P1", "CMT1030P1", "CMT1046P1", "CMT1134P1"}
# East edge: the processing report says it was supplemented with Baseline data; those lines (pre-plot,
# Final Operations Report Appendix A01) have no M5 navigation, so they are modelled on the pre-plot.
BASELINE_EAST = [  # line, SP1, E1, N1, SP2, E2, N2
    ("51222", 1227, 188329.4, 7618260.3, 1636, 191205.7, 7625369.2),
    ("51234", 1260, 188839.5, 7618721.4, 1636, 191483.8, 7625256.7),
    ("51246", 1292, 189342.7, 7619165.1, 1635, 191754.9, 7625126.8),
    ("51258", 1325, 189852.9, 7619626.1, 1635, 192033.0, 7625014.3),
]
OBS_VALID = {   # pass -> (valid shot-point ranges, mean SOL/EOL feather deg), from the observer logs
    "CMT0926P1": ([(1695, 1910)], -1.8),  "CMT0926P2": ([(966, 1704)], -1.6),
    "CMT0934P1": ([(1509, 1910)], 6.9),  "CMT0934P2": ([(966, 1518)], -5.7),
    "CMT0942P1": ([(966, 1910)], 4.3),  "CMT0950P1": ([(966, 1910)], 4.7),
    "CMT0958P1": ([(966, 1910)], 6.4),  "CMT0966P1": ([(966, 1910)], 4.0),
    "CMT0974P1": ([(966, 1909)], 4.2),  "CMT0982P1": ([(965, 1909)], 2.6),
    "CMT0990P1": ([(965, 1909)], 5.4),  "CMT0998P1": ([(965, 1909)], 6.9),
    "CMT1006P1": ([(866, 1810)], 4.8),  "CMT1014P1": ([(1431, 1909)], 2.7),
    "CMT1014P2": ([(965, 1440)], -1.2),  "CMT1030P1": ([(965, 1909)], -0.2),
    "CMT1046P1": ([(866, 1810)], -2.5),  "CMT1062P1": ([(866, 1810)], -1.1),
    "CMT1078P1": ([(866, 1810)], -3.7),  "CMT1094P1": ([(865, 1810)], -0.1),
    "CMT1110P1": ([(865, 1809)], -2.9),  "CMT1126P1": ([(865, 1809)], -5.8),
    "CMT1134P1": ([(864, 1809)], -0.6),  "EN51006P1": ([(867, 1117), (1224, 1813)], 2.2),
    "EN51018P1": ([(867, 1811)], -1.9),  "EN51030P1": ([(867, 1811)], -4.8),
    "EN51042I1": ([(867, 1811)], -5.0),  "EN51042P1": ([(867, 1811)], 3.9),
    "EN51054P1": ([(867, 1811)], 5.3),  "EN51066I1": ([(867, 1811)], -8.2),
    "EN51066P1": ([(866, 1810)], -6.4),  "EN51078I1": ([(866, 1811)], 1.2),
    "EN51078P1": ([(866, 1811)], 8.1),  "EN51090P1": ([(867, 1811)], -7.2),
    "EN51102J1": ([(867, 1811)], -1.8),  "EN51102P1": ([(867, 1811)], -3.4),
    "EN51114I1": ([(867, 1811)], -0.1),  "EN51114J1": ([(865, 1810)], -1.2),
    "EN51114P1": ([(866, 1116)], 0.3),  "EN51114P2": ([(1107, 1116), (1117, 1812)], -2.8),
    "EN51126P1": ([(1013, 1725)], 0.8),  "EN51138P1": ([(963, 1907)], 10.8),
    "EN51150P1": ([(963, 1907)], 2.3),  "EN51162I1": ([(1297, 1724)], -2.6),
    "EN51162I2": ([(1297, 1306), (1064, 1296)], 2.9),  "EN51162P1": ([(1064, 1725)], 2.2),
    "EN51174P1": ([(1097, 1724)], -1.5),  "EN51186P1": ([], -4.8),
    "EN51186P2": ([], 3.0),  "EN51186P3": ([(1129, 1724)], -3.9),
    "EN51198I1": ([(1168, 1723)], 4.1),  "EN51198P1": ([(1162, 1723)], 0.3),
    "EN51210P1": ([(1200, 1723)], 11.9),
}

# Arguments used when the script is run with none (e.g. the PyCharm Run button).
# Edit these instead of setting up a Run Configuration. Command-line args override them all.
DEFAULT_ARGS = [
    "--mode", "horizon",            # "horizon" = two-way / AVO angle maps, "oneway" = volume
    "--horizon", DEFAULT_HORIZON,   # TWT horizons switch on time->depth conversion automatically
    "--acquisition", "streamer",    # real Enfield M5 geometry (P1/90 + spread); "ideal" = old full-azimuth patch
    "--p190", DEFAULT_P190,
    "--shot-step", "75",            # use every ~75 m of the 18.75 m shots (speed); 37.5 = denser
    "--nrays", "150",
    "--angle-bins", "8,19,30,41,52",  # processing angle stacks: near, mid, far, ultra-far
    "--style", "clean",             # figure look: "clean" (Claude/Apple), "hrs" (Hampson-Russell) or "rokdoc"
    # "--time-domain",              # uncomment if the Vint cube is in TWT (ms)
]


SUMMARY = {}      # run facts collected along the way, written to <out>_summary.json (read by the web app)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# --------------------------------------------------------------------------- coordinate reference systems
ELLIPSOIDS = {   # name -> (semi-major axis, inverse flattening)
    "GRS80": (6378137.0, 298.257222101), "WGS84": (6378137.0, 298.257223563), "ANS": (6378160.0, 298.25),
    "INTL1924": (6378388.0, 297.0), "CLARKE1866": (6378206.4, 294.978698214), "AIRY": (6377563.396, 299.3249646),
    "BESSEL": (6377397.155, 299.1528128), "CLARKE1880": (6378249.145, 293.465)}
DATUMS = {       # datum -> (ellipsoid, family). Datums in one family agree to within a couple of metres.
    "GDA2020": ("GRS80", "wgs"), "GDA94": ("GRS80", "wgs"), "WGS84": ("WGS84", "wgs"), "ETRS89": ("GRS80", "wgs"),
    "NAD83": ("GRS80", "wgs"), "SIRGAS2000": ("GRS80", "wgs"), "AGD66": ("ANS", "agd"), "AGD84": ("ANS", "agd"),
    "ED50": ("INTL1924", "ed50"), "NAD27": ("CLARKE1866", "nad27"), "OSGB36": ("AIRY", "osgb"),
    "PSAD56": ("INTL1924", "psad56"), "MINNA": ("CLARKE1880", "minna")}


def _tm_consts(a, invf):
    f = 1.0 / invf; n = f / (2 - f)
    A = a / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64)
    al = (n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16 + 41 * n ** 4 / 180, 13 * n ** 2 / 48 - 3 * n ** 3 / 5 + 557 * n ** 4 / 1440,
          61 * n ** 3 / 240 - 103 * n ** 4 / 140, 49561 * n ** 4 / 161280)
    be = (n / 2 - 2 * n ** 2 / 3 + 37 * n ** 3 / 96 - n ** 4 / 360, n ** 2 / 48 + n ** 3 / 15 - 437 * n ** 4 / 1440,
          17 * n ** 3 / 480 - 37 * n ** 4 / 840, 4397 * n ** 4 / 161280)
    de = (2 * n - 2 * n ** 2 / 3 - 2 * n ** 3 + 116 * n ** 4 / 45, 7 * n ** 2 / 3 - 8 * n ** 3 / 5 - 227 * n ** 4 / 45,
          56 * n ** 3 / 15 - 136 * n ** 4 / 35, 4279 * n ** 4 / 630)
    return n, A, al, be, de


def tm_forward(lat, lon, crs):
    """Latitude/longitude (degrees) -> Easting/Northing with a transverse Mercator CRS dict (Kruger series)."""
    n, A, al, _, _ = _tm_consts(crs["a"], crs["invf"])
    ph, lam = np.radians(lat), np.radians(np.asarray(lon) - crs["cm"])
    c = 2 * np.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(ph)) - c * np.arctanh(c * np.sin(ph)))
    xi = np.arctan2(t, np.cos(lam)); eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t ** 2))
    X, Y = xi.copy() if hasattr(xi, "copy") else xi, eta
    for j, aj in enumerate(al, 1):
        X = X + aj * np.sin(2 * j * xi) * np.cosh(2 * j * eta); Y = Y + aj * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    return crs["fe"] + crs["k0"] * A * Y, crs["fn"] + crs["k0"] * A * X


def tm_inverse(E, N, crs):
    """Easting/Northing -> latitude/longitude (degrees)."""
    n, A, _, be, de = _tm_consts(crs["a"], crs["invf"])
    xi = (np.asarray(N, float) - crs["fn"]) / (crs["k0"] * A); eta = (np.asarray(E, float) - crs["fe"]) / (crs["k0"] * A)
    X, Y = xi, eta
    for j, bj in enumerate(be, 1):
        X = X - bj * np.sin(2 * j * xi) * np.cosh(2 * j * eta); Y = Y - bj * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(X) / np.cosh(Y)); ph = chi
    for j, dj in enumerate(de, 1):
        ph = ph + dj * np.sin(2 * j * chi)
    return np.degrees(ph), crs["cm"] + np.degrees(np.arctan2(np.sinh(Y), np.cos(X)))


def make_utm(zone, south, datum=None, a=None, invf=None):
    ell = DATUMS.get(datum or "", ("GRS80",))[0]
    a0, f0 = ELLIPSOIDS[ell]
    return dict(datum=datum, ellipsoid=ell, a=a or a0, invf=invf or f0, zone=int(zone), south=bool(south),
                cm=-183.0 + 6 * int(zone), k0=0.9996, fe=500000.0, fn=10000000.0 if south else 0.0, proj="UTM")


def crs_label(c):
    if not c:
        return "not stated"
    bits = [c.get("datum") or "datum not stated"]
    if c.get("zone"):
        bits.append(f"UTM zone {c['zone']}{'S' if c.get('south') else 'N' if c.get('south') is not None else ''}")
    elif c.get("cm") is not None:
        bits.append(f"transverse Mercator, central meridian {c['cm']:g}°")
    return " / ".join(bits)


def _dms(txt):
    """'117 0 0.000E', '212349.57S', '-21.397', '21 23 49.57 S' -> signed decimal degrees (or None)."""
    m = re.match(r"\s*([+-]?\d+(?:\.\d+)?)(?:[\s:°d]+(\d+(?:\.\d+)?))?(?:[\s:'m]+(\d+(?:\.\d+)?))?\s*\"?\s*([NSEWnsew])?", str(txt))
    if not m:
        return None
    d, mi, se, h = m.groups()
    if mi is None and se is None and len(d.split(".")[0].lstrip("+-")) >= 5:       # packed DDMMSS.ss
        w = d.split(".")[0].lstrip("+-"); frac = d[len(d.split(".")[0]):]
        se = float(w[-2:] + frac); mi = float(w[-4:-2]); d = ("-" if d.startswith("-") else "") + w[:-4]
    v = abs(float(d)) + float(mi or 0) / 60 + float(se or 0) / 3600
    if str(d).startswith("-") or (h and h.upper() in "SW"):
        v = -v
    return v


def crs_from_text(text):
    """Pick a datum / UTM zone / central meridian out of free text (SEG-Y text header, LAS header...)."""
    t = text.upper(); out = {}
    for pat, name in ((r"GDA\s*-?\s*2020", "GDA2020"), (r"GDA\s*-?\s*94", "GDA94"), (r"WGS\s*-?\s*84", "WGS84"),
                      (r"AGD\s*-?\s*66", "AGD66"), (r"AGD\s*-?\s*84", "AGD84"), (r"ED\s*-?\s*50", "ED50"),
                      (r"NAD\s*-?\s*27", "NAD27"), (r"NAD\s*-?\s*83", "NAD83"), (r"ETRS\s*-?\s*89", "ETRS89"),
                      (r"OSGB\s*-?\s*36", "OSGB36"), (r"SIRGAS", "SIRGAS2000"), (r"PSAD\s*-?\s*56", "PSAD56"), (r"MINNA", "MINNA")):
        if re.search(pat, t):
            out["datum"] = name; break
    m = re.search(r"EPSG\D{0,3}(\d{4,5})", t)
    if m:
        code = int(m.group(1)); out["epsg"] = code
        for lo, hi, dat, south in ((32601, 32660, "WGS84", False), (32701, 32760, "WGS84", True), (28348, 28358, "GDA94", True),
                                   (7846, 7859, "GDA2020", True), (20248, 20258, "AGD66", True), (20348, 20358, "AGD84", True),
                                   (23028, 23038, "ED50", False), (26703, 26722, "NAD27", False), (26903, 26923, "NAD83", False),
                                   (25828, 25838, "ETRS89", False)):
            if lo <= code <= hi:
                out.update(datum=dat, zone=code % 100, south=south)
    m = re.search(r"(?:UTM|MGA|AMG|ZONE)\D{0,14}?(\d{1,2})\s*([NS])?\b", t)
    if m and "zone" not in out and 1 <= int(m.group(1)) <= 60:
        out["zone"] = int(m.group(1))
        out["south"] = True if (m.group(2) == "S" or re.search(r"MGA|AMG|SOUTH", t)) else False if (m.group(2) == "N" or "NORTH" in t) else None
    m = re.search(r"(?:\bCM\b|CENTRAL MERIDIAN|LONGITUDE OF CM)\D{0,12}(\d{1,3}(?:\.\d+)?)\s*(?:DEG\w*)?\s*([EW])?", t)
    if m:
        out["cm"] = float(m.group(1)) * (-1 if m.group(2) == "W" else 1)
        if "zone" not in out:
            out["zone"] = int((out["cm"] + 183) // 6)
    if "zone" in out:
        full = make_utm(out["zone"], bool(out.get("south")), out.get("datum"))
        full["south"] = out.get("south"); full["epsg"] = out.get("epsg")
        return full
    return dict(datum=out["datum"]) if "datum" in out else None


def p190_crs(path):
    """CRS declared in the P1/90 header records, plus a sample of shots with lat/long and E/N."""
    import zipfile, glob
    if os.path.isdir(path):
        names = sorted(glob.glob(os.path.join(path, "*"))); get = lambda n: open(n, errors="replace").read()
    elif path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path); names = [n for n in sorted(z.namelist()) if not n.lower().endswith((".pdf", "/"))]
        get = lambda n: z.read(n).decode("ascii", "replace")
    else:
        names = [path]; get = lambda n: open(n, errors="replace").read()
    H, pts = {}, []
    for nm in names[:1] + names[len(names) // 2:len(names) // 2 + 1] + names[-1:]:
        parts = get(nm).replace("\r", "").split("\n")
        if max(len(x) for x in parts) > 81:
            flat = "".join(parts); parts = [flat[i:i + 80] for i in range(0, len(flat), 80)]
        srec = [ln for ln in parts if ln.startswith("S") and len(ln) >= 64]
        for ln in parts:
            if ln.startswith("H") and ln[1:5] not in H:
                H[ln[1:5]] = ln[32:].strip() if ln[1:5] != "2600" else ""
        for ln in srec[::max(1, len(srec) // 150)]:
            la, lo = _dms(ln[25:35]), _dms(ln[35:46])
            try:
                if la is not None and lo is not None:
                    pts.append((la, lo, float(ln[46:55]), float(ln[55:64])))
            except ValueError:
                pass
    crs = None
    try:
        d = H.get("1500") or H.get("1400") or ""
        m = re.match(r"(\S+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)", d)
        datum = (crs_from_text(d) or {}).get("datum") or (m.group(1) if m else None)
        cm = _dms(H.get("2200", "")); zone = re.search(r"(\d{1,2})\s*([NS])?", H.get("1900", ""))
        south = "SOUTH" in H.get("1800", "").upper() or (zone and zone.group(2) == "S")
        if zone or cm is not None:
            crs = make_utm(int(zone.group(1)) if zone else int((cm + 183) // 6), south, datum,
                           float(m.group(3)) if m else None, float(m.group(4)) if m else None)
            if cm is not None: crs["cm"] = cm
            k = re.search(r"[\d.]+", H.get("2401", "")); o = re.findall(r"([\d.]+)\s*[EN]", H.get("2302", ""))
            if k and 0.9 < float(k.group()) < 1.1: crs["k0"] = float(k.group())
            if len(o) == 2: crs["fe"], crs["fn"] = float(o[0]), float(o[1])
            crs["ellipsoid"] = m.group(2) if m else crs["ellipsoid"]
        elif datum:
            crs = dict(datum=datum)
    except Exception:
        pass
    return crs, np.array(pts)


def read_las_header(path):
    """Well name, surface X/Y (and lat/long, CRS hints) from a LAS file's ~Well / ~Parameter sections."""
    out = dict(file=os.path.basename(path), name=os.path.splitext(os.path.basename(path))[0], x=None, y=None,
               lat=None, lon=None, crs=None)
    sec, hint = "", []
    with open(path, "r", errors="replace") as f:
        for ln in f:
            if ln.startswith("~"):
                sec = ln[1:2].upper()
                if sec in "AC" and sec:        # curve / data sections: header is over
                    if sec == "A": break
                continue
            if sec not in ("W", "P") or ln.lstrip().startswith("#"):
                continue
            m = re.match(r"\s*([^.\s]+)\s*\.(\S*)\s*(.*?)\s*:\s*(.*)$", ln)
            if not m:
                continue
            mn, unit, val, desc = m.group(1).upper(), m.group(2), m.group(3).strip(), m.group(4).strip()
            num = lambda s_: float(s_.replace(",", "")) if re.fullmatch(r"[+-]?\d[\d,]*(\.\d+)?([eE][+-]?\d+)?", s_) else None
            v = val if val else desc
            if mn == "WELL" and v:
                out["name"] = v
            elif mn in ("XCOORD", "X", "XWELL", "EASTING", "EAST", "UTMX", "X-COORD", "XCOOR", "SURFX", "EASTINGS"):
                out["x"] = num(val) if num(val) is not None else num(desc)
            elif mn in ("YCOORD", "Y", "YWELL", "NORTHING", "NORTH", "UTMY", "Y-COORD", "YCOOR", "SURFY", "NORTHINGS"):
                out["y"] = num(val) if num(val) is not None else num(desc)
            elif mn in ("LATI", "LAT", "LATITUDE", "SLAT"):
                out["lat"] = _dms(v)
            elif mn in ("LONG", "LON", "LONGITUDE", "SLON"):
                out["lon"] = _dms(v)
            if mn in ("GDAT", "HZCS", "GEODAT", "PROJ", "CRS", "EPSG", "ZONE", "UTMZONE", "DATUM", "MAPPROJ", "LOC", "COORDSYS") or \
               re.search(r"UTM|MGA|GDA|WGS|AGD|EPSG|ZONE|DATUM", (val + " " + desc).upper()):
                hint.append(f"{mn} {val} {desc}")
    out["crs"] = crs_from_text(" ".join(hint)) if hint else None
    return out


# --------------------------------------------------------------------------- I/O
def segy_text_header(path):
    """The 3200-byte textual header, decoded as EBCDIC or ASCII (whichever reads as text)."""
    with open(path, "rb") as f:
        raw = f.read(3200)
    best = ""
    for enc in ("cp500", "ascii"):
        try:
            txt = raw.decode(enc, "replace")
        except Exception:
            continue
        if sum(ch.isalnum() or ch == " " for ch in txt) > sum(ch.isalnum() or ch == " " for ch in best):
            best = txt
    return "\n".join(best[i:i + 80].rstrip() for i in range(0, len(best), 80)).strip()


class SegyNP:
    """Minimal numpy SEG-Y reader for regular 3D post-stack cubes (used when segyio is not installed).
    Big-endian, fixed trace length, sample formats 1 (IBM float), 2, 3, 5 (IEEE float), 8."""
    def __init__(self, path, il_byte=189, xl_byte=193):
        with open(path, "rb") as f:
            head = f.read(3600)
        bh = head[3200:]
        dt_us = int.from_bytes(bh[16:18], "big"); ns = int.from_bytes(bh[20:22], "big")
        self.fmt = int.from_bytes(bh[24:26], "big")
        kinds = {1: ">u4", 2: ">i4", 3: ">i2", 5: ">f4", 8: "i1"}
        if self.fmt not in kinds or ns <= 0:
            raise ValueError(f"unsupported SEG-Y (format code {self.fmt}, {ns} samples) - install segyio")
        dt = np.dtype([("h", "u1", 240), ("d", kinds[self.fmt], ns)])
        ntr = (os.path.getsize(path) - 3600) // dt.itemsize
        self.mm = np.memmap(path, dtype=dt, mode="r", offset=3600, shape=(ntr,))
        H = self.mm["h"]
        i4 = lambda b: np.ascontiguousarray(H[:, b - 1:b + 3]).view(">i4").ravel().astype(float)
        i2 = lambda b: np.ascontiguousarray(H[:, b - 1:b + 1]).view(">i2").ravel().astype(float)
        self.il, self.xl = i4(il_byte), i4(xl_byte)
        self.ilines, self.xlines = np.unique(self.il), np.unique(self.xl)
        self.ii = np.searchsorted(self.ilines, self.il); self.jj = np.searchsorted(self.xlines, self.xl)
        self.samples = i2(109)[0] + np.arange(ns) * dt_us / 1000.0
        sc = i2(71); sc = np.where(sc < 0, 1.0 / np.abs(np.where(sc == 0, 1, sc)), np.where(sc == 0, 1.0, sc))
        self.world = None
        for bx, by in ((181, 185), (73, 77)):
            X, Y = i4(bx) * sc, i4(by) * sc
            if np.ptp(X) > 0 and np.ptp(Y) > 0:
                G = np.column_stack([np.ones_like(X), self.il, self.xl])
                self.world = (np.linalg.lstsq(G, X, rcond=None)[0], np.linalg.lstsq(G, Y, rcond=None)[0])
                break

    def _conv(self, raw):
        if self.fmt != 1:
            return raw.astype(np.float32)
        u = raw.astype(np.uint32)                                   # IBM hexadecimal float
        sign = np.where(u >> 31, -1.0, 1.0); ex = ((u >> 24) & 0x7F).astype(np.int32) - 64
        return (sign * (u & 0xFFFFFF) / 16777216.0 * np.power(16.0, ex)).astype(np.float32)

    def cube(self):
        out = np.zeros((len(self.ilines), len(self.xlines), len(self.samples)), np.float32)
        for a0 in range(0, len(self.mm), 20000):
            sl = slice(a0, a0 + 20000)
            out[self.ii[sl], self.jj[sl]] = self._conv(self.mm["d"][sl])
        return out

    def inline(self, il):
        idx = np.where(self.il == il)[0]
        out = np.zeros((len(self.xlines), len(self.samples)), np.float32)
        out[self.jj[idx]] = self._conv(self.mm["d"][idx])
        return out

    def spacing(self):
        if self.world is None:
            return None, None
        cX, cY = self.world
        dil = self.ilines[1] - self.ilines[0] if len(self.ilines) > 1 else 1
        dxl = self.xlines[1] - self.xlines[0] if len(self.xlines) > 1 else 1
        return float(np.hypot(cX[1], cY[1]) * dil), float(np.hypot(cX[2], cY[2]) * dxl)


def load_segy(path, iline_byte, xline_byte):
    try:
        import segyio
    except ImportError:
        s_ = SegyNP(path, iline_byte, xline_byte)
        dx, dy = s_.spacing()
        smp = s_.samples
        return s_.cube(), dx, dy, float(smp[1] - smp[0]), float(smp[0]), s_.ilines, s_.xlines, s_.world
    with segyio.open(path, "r", iline=iline_byte, xline=xline_byte) as f:
        vol = segyio.tools.cube(f).astype(np.float32)          # (il, xl, samples)
        ilines, xlines = np.asarray(f.ilines, float), np.asarray(f.xlines, float)
        samples = np.asarray(f.samples, dtype=float)
        dz = float(samples[1] - samples[0])
        z0 = float(samples[0])
        dx = dy = None
        try:  # bin spacing from CDP coordinates
            h = f.header
            sc = h[0][segyio.TraceField.SourceGroupScalar] or 1
            sc = (1.0 / abs(sc)) if sc < 0 else float(sc)
            def xy(i):
                return np.array([h[i][segyio.TraceField.CDP_X], h[i][segyio.TraceField.CDP_Y]]) * sc
            nxl = len(f.xlines)
            dy = float(np.linalg.norm(xy(1) - xy(0)))           # next xline
            dx = float(np.linalg.norm(xy(nxl) - xy(0)))         # next inline
            if dx == 0 or dy == 0:
                dx = dy = None
        except Exception:
            pass
        world = None
        try:  # affine (inline, xline) -> (X, Y) fitted to every trace's CDP coordinates
            A = lambda fld: np.asarray(f.attributes(fld)[:], float)
            sc = A(segyio.TraceField.SourceGroupScalar)
            sc = np.where(sc < 0, 1.0 / np.abs(np.where(sc == 0, 1, sc)), np.where(sc == 0, 1.0, sc))
            for fx, fy in ((segyio.TraceField.CDP_X, segyio.TraceField.CDP_Y),
                           (segyio.TraceField.SourceX, segyio.TraceField.SourceY)):
                X, Y = A(fx) * sc, A(fy) * sc
                if np.ptp(X) > 0 and np.ptp(Y) > 0:
                    G = np.column_stack([np.ones_like(X), A(iline_byte), A(xline_byte)])
                    cX = np.linalg.lstsq(G, X, rcond=None)[0]; cY = np.linalg.lstsq(G, Y, rcond=None)[0]
                    world = (cX, cY)
                    break
        except Exception as e:
            print("could not read trace coordinates (maps will use local metres):", e)
    return vol, dx, dy, dz, z0, ilines, xlines, world


def load_h5(path, dataset, order):
    try:
        import h5py
    except ImportError:
        sys.exit("h5py is needed for HDF5 input:  pip install h5py")
    with h5py.File(path, "r") as f:
        if dataset is None:
            found = []
            f.visititems(lambda n, o: found.append(n)
                         if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
            if not found:
                sys.exit("No 3D dataset found in the HDF5 file; pass --h5-dataset.")
            print("3D datasets in file:", found, "-> using", found[0])
            dataset = found[0]
        vol = f[dataset][...].astype(np.float32)
    # reorder to (x=inline, y=xline, z=depth)
    perm = [order.index(a) for a in "xyz"]
    return np.transpose(vol, perm)


def read_point_horizon(path):
    """Read a RokDoc-style ASCII horizon (header, then 'Inline Crossline Attribute' columns).
    Returns (il, xl, z, ztype) or None if the file is not a 3-column point file."""
    header, nskip = [], 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            tok = line.split()
            try:
                [float(x) for x in tok]
                if tok:
                    break
            except ValueError:
                pass
            header.append(line); nskip += 1
    hdr = " ".join(header).lower()
    data = np.loadtxt(path, skiprows=nskip, ndmin=2)
    if data.shape[1] != 3:
        return None
    il, xl, z = data[:, 0], data[:, 1], data[:, 2].astype(float)
    z[(z <= -999) | ~np.isfinite(z)] = np.nan
    ztype = "twt" if ("twt" in hdr or "time" in hdr) else "depth"
    if ztype == "twt" and "units  : s" in hdr.replace("units :", "units  :"):
        z = z * 1000.0
    print(f"horizon: {len(z):,} points, inline {il.min():.0f}-{il.max():.0f}, xline {xl.min():.0f}-{xl.max():.0f}, "
          f"{ztype.upper()} {np.nanmin(z):.0f}-{np.nanmax(z):.0f}")
    return il, xl, z, ztype


def grid_points(il, xl, z, ilines, xlines):
    """Place (inline, xline, z) points onto the cube's line numbering; NaN where missing."""
    def lookup(vals, lines):
        o = np.argsort(lines); sl = lines[o]
        pos = np.clip(np.searchsorted(sl, vals), 0, len(sl) - 1)
        return o[pos], np.isclose(sl[pos], vals)
    ii, ok1 = lookup(il, ilines); jj, ok2 = lookup(xl, xlines)
    ok = ok1 & ok2
    g = np.full((len(ilines), len(xlines)), np.nan)
    g[ii[ok], jj[ok]] = z[ok]
    cov = np.isfinite(g).mean() * 100
    print(f"horizon matched to cube: {ok.mean() * 100:.0f}% of points used, covers {cov:.0f}% of the cube's traces")
    if cov == 0:
        sys.exit("No horizon points matched the cube's inline/xline numbers - check the header bytes "
                 "(--iline-byte/--xline-byte) or that the horizon belongs to this survey.")
    return g


def time_to_depth(vol, dt_ms, t0_ms, dz_out=None, surface_v=0.0, h_time=None):
    """Convert an interval-velocity cube sampled in two-way time (ms) to depth, z(t) = sum(Vint*dt/2).
    Above the first sample, velocity ramps linearly (in time) from surface_v to the first sample
    (or is held constant if surface_v = 0). Converts a TWT horizon grid with the same function."""
    dt = dt_ms / 1000.0
    v = np.where(np.isfinite(vol) & (vol > 0), vol, np.nan).astype(np.float32)
    if np.isnan(v).any():
        lay = np.nanmedian(v.reshape(-1, v.shape[2]), axis=0)
        lay = np.where(np.isnan(lay), np.nanmedian(v), lay)
        v = np.where(np.isnan(v), lay[None, None, :], v)
    if surface_v > 0 and t0_ms > dt_ms:
        npad = int(round(t0_ms / dt_ms))
        frac = (np.arange(npad, dtype=np.float32) / npad)[None, None, :]
        v = np.concatenate([(surface_v + (v[..., :1] - surface_v) * frac).astype(np.float32), v], axis=2)
        t0_ms -= npad * dt_ms
        print(f"overburden 0-{npad * dt_ms:.0f} ms: velocity ramps from {surface_v:.0f} to the top of the cube")
    z = t0_ms / 1000.0 * v[..., :1] / 2 + np.cumsum(v * (dt / 2), axis=-1) - v[..., :1] * (dt / 2)
    nx, ny, nt = v.shape
    h_depth = None
    if h_time is not None:
        k = (h_time - t0_ms) / dt_ms
        fin = np.isfinite(k)
        kc = np.clip(np.nan_to_num(k), 0, nt - 1.001)
        ki = kc.astype(int); f = kc - ki
        z0_ = np.take_along_axis(z, ki[..., None], 2)[..., 0]
        z1_ = np.take_along_axis(z, ki[..., None] + 1, 2)[..., 0]
        h_depth = np.where(fin, z0_ + f * (z1_ - z0_), np.nan)
        print(f"horizon TWT -> depth: {np.nanmin(h_depth):.0f}-{np.nanmax(h_depth):.0f} m")
    if dz_out is None:
        dz_out = float(max(1.0, np.round(np.median(v) * dt / 2)))
    zmax = float(np.min(z[..., -1]))      # deepest depth covered by every trace
    zg = np.arange(0.0, zmax, dz_out)
    out = np.empty((nx, ny, len(zg)), np.float32)
    for i in range(nx):
        for j in range(ny):
            out[i, j] = np.interp(zg, z[i, j], v[i, j])
    print(f"time->depth: {nt} samples @ {dt_ms} ms  ->  {len(zg)} samples @ {dz_out} m (0-{zmax:.0f} m)")
    return out, dz_out, 0.0, h_depth


def velocity_type_check(vol, t0_ms, dt_ms, hint_text=""):
    """Is a TWT velocity cube interval or RMS? Tests that only an RMS field can pass:
      - t * Vrms^2 must never decrease with time (it is the running sum of Vint^2 * dt);
      - the interval velocities implied by Dix must be physically plausible (1300-7000 m/s).
    A cube that fails either cannot be RMS. A smooth, steadily increasing cube passes both whether it is
    RMS or interval, so then the file name / text header decides, else the result is 'ambiguous'."""
    from scipy.ndimage import gaussian_filter1d
    nx, ny, nt = vol.shape
    v = vol[::max(1, nx // 40), ::max(1, ny // 40)].reshape(-1, nt).astype(np.float64)
    v = v[(v > 0).all(1) & np.isfinite(v).all(1)]
    if len(v) == 0 or nt < 8:
        return dict(type="interval", confidence="low", evidence=["no valid traces to test"])
    t = np.maximum((t0_ms + np.arange(nt) * dt_ms) / 1000.0, 1e-3)
    frac_neg = float((np.diff(t * v ** 2, axis=1) < 0).mean())
    vs = gaussian_filter1d(v, 2.0, axis=1)
    d2 = np.diff(t * vs ** 2, axis=1) / np.diff(t)
    dix = np.sqrt(np.clip(d2, 0, None))
    dix_bad = float(((d2 <= 0) | (dix < 1300) | (dix > 7000)).mean())
    frac_dec = float((np.diff(v, axis=1) < 0).mean())
    h = hint_text.lower()
    says_rms = bool(re.search(r"v_?rms|\brms\b|stacking vel|stack(ing)?_?vel", h))
    says_int = bool(re.search(r"v_?int|interval", h))
    ev = [f"t·V² decreases with time in {frac_neg * 100:.1f}% of samples (an RMS field: 0%)",
          f"Dix-implied interval velocity outside 1300–7000 m/s in {dix_bad * 100:.1f}% of samples",
          f"velocity decreases with time in {frac_dec * 100:.1f}% of samples"]
    if says_rms: ev.append("file name / text header mentions RMS or stacking velocity")
    if says_int: ev.append("file name / text header mentions interval velocity")
    if frac_neg > 0.005 or dix_bad > 0.03:
        kind, conf = "interval", "high"
        ev.insert(0, "Cannot be RMS: treating it as RMS would require impossible interval velocities.")
    elif says_rms and not says_int:
        kind, conf = "rms", "medium"
        ev.insert(0, "Consistent with RMS, and the name/header says RMS.")
    elif says_int and not says_rms:
        kind, conf = "interval", "medium"
        ev.insert(0, "Passes the RMS tests, but the name/header says interval.")
    else:
        kind, conf = "ambiguous", "low"
        ev.insert(0, "Smooth and steadily increasing: consistent with either RMS or interval. Please confirm.")
    step = max(1, nt // 120)
    return dict(type=kind, confidence=conf, evidence=ev, frac_neg=frac_neg, dix_bad=dix_bad, frac_dec=frac_dec,
                t_ms=(t[::step] * 1000).tolist(), v_mean=v.mean(0)[::step].tolist(),
                dix_mean=np.concatenate([[vs[:, 0].mean()], np.sqrt(np.clip(np.median(d2, 0), 0, None))])[::step].tolist())


def dix_to_interval(vol, t0_ms, dt_ms):
    """RMS (TWT) -> interval velocity with the Dix equation, on a lightly smoothed field, clipped to
    1300-7000 m/s. The first sample keeps Vrms(t0): the average down to the top of the cube."""
    from scipy.ndimage import gaussian_filter1d
    t = np.maximum((t0_ms + np.arange(vol.shape[2]) * dt_ms) / 1000.0, 1e-3).astype(np.float32)
    vs = gaussian_filter1d(vol.astype(np.float32), 2.0, axis=2)
    d2 = np.diff(t * vs ** 2, axis=2) / np.diff(t)
    vint = np.sqrt(np.clip(d2, 1300.0 ** 2, 7000.0 ** 2))
    return np.concatenate([vs[..., :1], vint], axis=2).astype(np.float32)


def load_model(a, hpts=None):
    """Returns vol, dx, dy, dz, z0, ilines, xlines, horizon_depth_grid (or None)."""
    dx = dy = dz = None
    z0 = 0.0
    ext = os.path.splitext(a.model)[1].lower()
    if ext in (".sgy", ".segy"):
        vol, dx, dy, dz, z0, ilines, xlines, a.world = load_segy(a.model, a.iline_byte, a.xline_byte)
    else:
        if ext in (".h5", ".hdf5", ".hdf"):
            vol = load_h5(a.model, a.h5_dataset, a.h5_order)
        elif ext == ".npy":
            vol = np.load(a.model).astype(np.float32)
        else:
            sys.exit(f"Unknown model format: {ext}")
        ilines = a.first_iline + np.arange(vol.shape[0], dtype=float)
        xlines = a.first_xline + np.arange(vol.shape[1], dtype=float)
        a.world = None
        if a.world_affine:   # "X0,Y0,dX/dIL,dY/dIL,dX/dXL,dY/dXL" at the first inline/xline
            X0, Y0, xi, yi, xx, yx = [float(t) for t in a.world_affine.split(",")]
            a.world = (np.array([X0 - xi * a.first_iline - xx * a.first_xline, xi, xx]),
                       np.array([Y0 - yi * a.first_iline - yx * a.first_xline, yi, yx]))
    dx = a.dx or dx
    dy = a.dy or dy
    dz = a.dz or dz
    if a.z0 is not None:
        z0 = a.z0
    hgrid = None
    a.horizon_twt = None
    if hpts is not None:
        hgrid = grid_points(hpts[0], hpts[1], hpts[2], ilines, xlines)
        if hpts[3] == "twt":
            a.horizon_twt = hgrid.copy()
    SUMMARY["cube"] = dict(shape=list(vol.shape), inline=[float(ilines[0]), float(ilines[-1])],
                           xline=[float(xlines[0]), float(xlines[-1])], first_sample=z0, sample_interval=dz,
                           domain="time" if a.time_domain else "depth")
    if a.time_domain:
        hint = os.path.basename(a.model)
        if ext in (".sgy", ".segy"):
            try: hint += " " + segy_text_header(a.model)
            except Exception: pass
        chk = velocity_type_check(vol, z0, dz, hint)
        use = a.vel_type if a.vel_type != "auto" else ("rms" if chk["type"] == "rms" else "interval")
        chk["used"] = use; chk["forced"] = a.vel_type != "auto"
        SUMMARY["velocity_check"] = chk
        print(f"velocity type check: looks {chk['type']} (confidence {chk['confidence']}) -> using it as {use}"
              + (" (set by user)" if chk["forced"] else ""))
        for e in chk["evidence"]:
            print("   -", e)
        if use == "rms":
            vol = dix_to_interval(vol, z0, dz)
            a.surface_velocity = 0.0     # overburden: held at Vrms(t0), the measured average down to the cube top
            print(f"Dix conversion RMS -> interval done; interval range {vol.min():.0f}-{vol.max():.0f} m/s")
        vol, dz, z0, hd = time_to_depth(vol, dz, z0, a.dz_out, a.surface_velocity,
                                        hgrid if (hpts is not None and hpts[3] == "twt") else None)
        if hd is not None:
            hgrid = hd
    if not all((dx, dy, dz)):
        sys.exit("Grid spacing unknown - pass --dx --dy --dz (metres).")
    return vol, float(dx), float(dy), float(dz), float(z0), ilines, xlines, hgrid


def save_volume(a, vol, out_base):
    np.save(out_base + ".npy", vol.astype(np.float32))
    print("wrote", out_base + ".npy")
    ext = os.path.splitext(a.model)[1].lower()
    if ext in (".sgy", ".segy") and getattr(a, "time_domain", False):
        print("SEG-Y write skipped: output is on the converted depth grid, not the input time grid "
              "(use the .npy, inline x xline x depth).")
    elif ext in (".sgy", ".segy"):
        try:
            import segyio
            import shutil
            shutil.copyfile(a.model, out_base + ".sgy")   # inherit all headers
            with segyio.open(out_base + ".sgy", "r+", iline=a.iline_byte,
                             xline=a.xline_byte) as f:
                for i, il in enumerate(f.ilines):
                    f.iline[il] = vol[i].astype(np.float32)
            print("wrote", out_base + ".sgy")
        except Exception as e:
            print("SEG-Y write skipped:", e)
    if ext in (".h5", ".hdf5", ".hdf"):
        try:
            import h5py
            with h5py.File(out_base + ".h5", "w") as f:
                f["illumination"] = vol.astype(np.float32)   # (inline, xline, depth)
            print("wrote", out_base + ".h5")
        except Exception as e:
            print("HDF5 write skipped:", e)


# --------------------------------------------------------------- interpolation
def interp3(F, gx, gy, gz):
    """Trilinear interpolation of F (nx,ny,nz,C) at fractional grid indices."""
    nx, ny, nz = F.shape[:3]
    gx = np.clip(gx, 0, nx - 1.0001); gy = np.clip(gy, 0, ny - 1.0001); gz = np.clip(gz, 0, nz - 1.0001)
    i = gx.astype(np.int64); j = gy.astype(np.int64); k = gz.astype(np.int64)
    fx = (gx - i)[:, None]; fy = (gy - j)[:, None]; fz = (gz - k)[:, None]
    c00 = F[i, j, k] * (1 - fx) + F[i + 1, j, k] * fx
    c10 = F[i, j + 1, k] * (1 - fx) + F[i + 1, j + 1, k] * fx
    c01 = F[i, j, k + 1] * (1 - fx) + F[i + 1, j, k + 1] * fx
    c11 = F[i, j + 1, k + 1] * (1 - fx) + F[i + 1, j + 1, k + 1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


def interp2(H, gx, gy):
    """Bilinear interpolation of H (nx,ny,C) at fractional grid indices."""
    nx, ny = H.shape[:2]
    gx = np.clip(gx, 0, nx - 1.0001); gy = np.clip(gy, 0, ny - 1.0001)
    i = gx.astype(np.int64); j = gy.astype(np.int64)
    fx = (gx - i)[:, None]; fy = (gy - j)[:, None]
    return ((H[i, j] * (1 - fx) + H[i + 1, j] * fx) * (1 - fy)
            + (H[i, j + 1] * (1 - fx) + H[i + 1, j + 1] * fx) * fy)


# ------------------------------------------------------------------- ray kit
class Model:
    def __init__(self, v, dx, dy, dz, z0, smooth_m, surface_v=0.0, coarse_z=False):
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan).astype(np.float32)
        nulls = np.isnan(v)
        self.null_frac = nulls.mean(axis=2)                 # per-trace fraction of null samples
        if nulls.any():                                     # fill nulls with that depth's median
            lay = np.nanmedian(v.reshape(-1, v.shape[2]), axis=0)
            lay = np.where(np.isnan(lay), np.nanmedian(v), lay)
            v = np.where(nulls, lay[None, None, :], v)
            print(f"filled {nulls.mean() * 100:.1f}% null/zero samples with the median of their depth level")
        self.pad = 0
        if surface_v > 0 and z0 > dz:                       # extend model up to the surface (z = 0)
            npad = int(round(z0 / dz))
            frac = (np.arange(npad, dtype=np.float32) / npad)[None, None, :]
            top = surface_v + (v[..., :1] - surface_v) * frac
            v = np.concatenate([top.astype(np.float32), v], axis=2)
            self.pad, z0 = npad, z0 - npad * dz
            print(f"padded {npad * dz:.0f} m of overburden: {surface_v:.0f} at surface ramping to the top of the cube")
        if coarse_z:                                        # model is smoothed anyway: thin depth samples
            f = max(1, int(smooth_m / 6 / dz))
            if f > 1:
                nz = (v.shape[2] // f) * f
                v = 1.0 / (1.0 / v[..., :nz]).reshape(v.shape[0], v.shape[1], -1, f).mean(-1)
                dz *= f
                self.pad = self.pad // f
        self.nx, self.ny, self.nz = v.shape
        self.d = np.array([dx, dy, dz])
        self.z0 = z0
        sig = [smooth_m / dx, smooth_m / dy, smooth_m / dz]
        s = gaussian_filter(1.0 / v, sig, mode="nearest")   # smooth slowness
        lnv = -np.log(s)
        self.vs = (1.0 / s).astype(np.float32)               # smoothed model (for QC)
        g = np.gradient(lnv, dx, dy, dz)                     # grad(ln v)
        self.G = np.stack(g, axis=-1).astype(np.float32)
        self.ext = np.array([(self.nx - 1) * dx, (self.ny - 1) * dy, (self.nz - 1) * dz])

    def grad(self, p):
        return interp3(self.G, p[:, 0] / self.d[0], p[:, 1] / self.d[1], p[:, 2] / self.d[2])

    pad_xy = 0.0   # rays may travel this far outside the cube laterally (velocity held at the edge values)

    def inside(self, p, top=True):
        q = self.pad_xy
        ok = (p[:, 0] >= -q) & (p[:, 0] <= self.ext[0] + q) & (p[:, 1] >= -q) & (p[:, 1] <= self.ext[1] + q) \
             & (p[:, 2] <= self.ext[2])
        return ok & (p[:, 2] >= 0) if top else ok


def rk2_step(m, p, t, ds):
    """Advance positions p and unit directions t by arc length ds.
    Ray equation for the unit tangent:  dt/ds = -(g - (g.t) t),  g = grad(ln v)."""
    def dt(pp, tt):
        g = m.grad(pp)
        return -(g - np.sum(g * tt, axis=1, keepdims=True) * tt)
    k1 = dt(p, t)
    pm = p + 0.5 * ds * t
    tm = t + 0.5 * ds * k1
    tm /= np.linalg.norm(tm, axis=1, keepdims=True)
    k2 = dt(pm, tm)
    p = p + ds * tm
    t = t + ds * k2
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return p, t


def ray_fan(n, max_angle_deg, rng, centre=None, half_width_deg=None):
    """n downgoing unit vectors. Take-off angles are spread evenly in ANGLE (not solid angle) so the
    near-vertical rays - the ones that make near-angle reflections - are well sampled. Each ray carries
    a weight proportional to sin(theta), which restores equal energy per solid angle on average."""
    th = (np.arange(n) + rng.uniform(size=n)) / n * np.radians(max_angle_deg)
    if centre is None:
        phi = np.arange(n) * np.pi * (3 - np.sqrt(5)) + rng.uniform(0, 2 * np.pi)
    else:   # azimuths restricted to +-half_width around 'centre' (radians), stratified
        fr = (np.arange(n) * 0.6180339887 + rng.uniform()) % 1.0
        phi = centre + (2 * fr - 1) * np.radians(half_width_deg)
    w = np.sin(th); w /= w.mean()
    st = np.sin(th)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(th)], axis=1), w


def ray_step(m, a):
    """Ray step (m). Default: an eighth of the smoothing length, but never below half a cell -
    the smoothed model carries no detail finer than that, so smaller steps only cost time."""
    if a.step_frac is not None:
        return a.step_frac * m.d.min()
    return max(0.5 * m.d.min(), a.smooth / 8.0)


def shot_grid(m, spacing, margin, jitter, rng):
    """Regular shot grid, each shot randomly moved by up to +-jitter/2 of the spacing, which
    breaks up the shot-grid imprint (it becomes random speckle that output smoothing removes)."""
    xs = np.arange(margin + spacing / 2, m.ext[0] - margin, spacing)
    ys = np.arange(margin + spacing / 2, m.ext[1] - margin, spacing)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    S = np.stack([X.ravel(), Y.ravel()], axis=1)
    S += rng.uniform(-0.5, 0.5, S.shape) * spacing * jitter
    return np.clip(S, [margin, margin], [m.ext[0] - margin, m.ext[1] - margin])


# ---------------------------------------------------------------- real acquisition
def read_p190_sources(path):
    """Source (S) records from UKOOA P1/90 files (a .zip of .nav files, a folder, or one file).
    Returns list of (pass, source_id, shot_point, easting, northing) in acquisition order."""
    import zipfile, glob
    def records(txt):
        parts = txt.replace("\r", "").split("\n")
        if max(len(x) for x in parts) > 81:          # fixed 80-character records without line breaks
            flat = "".join(parts)
            parts = [flat[i:i + 80] for i in range(0, len(flat), 80)]
        for ln in parts:
            if ln.startswith("S") and len(ln) >= 64:
                try:
                    yield (ln[1:13].strip(), int(ln[17]), int(ln[19:25]), float(ln[46:55]), float(ln[55:64]))
                except ValueError:
                    pass
    out = []
    if os.path.isdir(path):
        files = [(f, open(f, errors="replace").read()) for f in sorted(glob.glob(os.path.join(path, "*")))]
    elif path.lower().endswith(".zip"):
        z = zipfile.ZipFile(path)
        files = [(n, z.read(n).decode("ascii", "replace")) for n in sorted(z.namelist())
                 if not n.lower().endswith((".pdf", "/"))]
    else:
        files = [(path, open(path, errors="replace").read())]
    for name, txt in files:
        out.extend(records(txt))
    return out


def find_p190(path, model):
    """Locate the P1/90 navigation: the given path, else a p190 zip / folder / .nav files next to the
    model or in the user's Downloads. Stops with a clear message if nothing is found."""
    import glob
    if path and os.path.exists(path):
        return path
    here = os.path.dirname(os.path.abspath(model))
    cands = []
    for d in (os.path.dirname(path or ""), here, os.path.join(os.path.expanduser("~"), "Downloads")):
        if not d or not os.path.isdir(d):
            continue
        cands += glob.glob(os.path.join(d, "*p190*.zip")) + glob.glob(os.path.join(d, "*P190*.zip"))
        cands += [p for p in glob.glob(os.path.join(d, "*p190*")) + glob.glob(os.path.join(d, "*P190*"))
                  if os.path.isdir(p) and glob.glob(os.path.join(p, "*.nav"))]
        if glob.glob(os.path.join(d, "FILE_*.nav")):
            cands.append(d)
    if cands:
        print(f"P1/90 not at {path} - using {cands[0]}")
        return cands[0]
    sys.exit(f"P1/90 navigation not found at {path}\n"
             "Point DEFAULT_P190 (top of the script) or --p190 at the zip, at the unzipped folder of .nav "
             "files, or at a single .nav file - no need to unzip. To run without the real acquisition, "
             "use --acquisition ideal.")


def is_enfield(names):
    return any(re.match(r"(EN5|CMT)\d{4}[A-Z]\d", n) for n in names)


def nav_azimuth(tracks):
    """Dominant sail-line azimuth (0-180 deg from north) from the pass tracks, weighted by length."""
    sx = sy = 0.0
    for xy in tracks:
        if len(xy) < 2:
            continue
        d = xy[-1] - xy[0]; L = np.hypot(*d)
        th = np.arctan2(d[0], d[1])                       # azimuth of travel
        sx += L * np.cos(2 * th); sy += L * np.sin(2 * th)
    return float(np.degrees(0.5 * np.arctan2(sy, sx)) % 180.0)


def apply_acq_args(a):
    """Command-line / web-app overrides of the spread parameters in ACQ."""
    for key, val in (("n_streamers", a.streamers), ("streamer_sep", a.streamer_sep), ("streamer_len", a.streamer_len),
                     ("near_offset", a.near_offset), ("source_sep", a.source_sep), ("shot_interval", a.shot_interval)):
        if val is not None:
            ACQ[key] = val
    lo, hi = ACQ["offset_range"]
    ACQ["offset_range"] = (a.offset_min if a.offset_min is not None else lo, a.offset_max if a.offset_max is not None else hi)
    ACQ["source_crossline"] = {1: ACQ["source_sep"] / 2, 2: -ACQ["source_sep"] / 2}
    ACQ["ahead"] = a.receivers != "behind"


def load_acquisition(a, m, g, rng):
    """Actual shots (P1/90, filtered to the processed passes and valid observer-log ranges, one shot per
    line/shot-point) plus per-shot heading and source crossline offset, in local model metres."""
    recs = read_p190_sources(a.p190)
    if not recs:
        sys.exit(f"No P1/90 source records read from {a.p190}")
    enfield = is_enfield({r[0] for r in recs}) if a.line_filters == "auto" else a.line_filters == "enfield"
    by_pass = {}
    for ln, sid, sp, e, n in recs:
        p = ln[:-3] if enfield else ln                    # "EN51006P1EP1" -> "EN51006P1"
        if enfield and p.startswith("CMT") and p not in PROCESSED_CMT:
            continue
        by_pass.setdefault(p, []).append((sid, sp, e, n))
    if enfield:
        rank = {"P": 0, "R": 1, "E": 1, "I": 2, "J": 3}
        order = sorted(by_pass, key=lambda p: (rank.get(p[-2], 4), p))
        print("Enfield M5 line filters on: observer-log valid ranges, processed Cimatti lines"
              + (", baseline-east pre-plot" if a.baseline_east else ""))
    else:
        order = list(by_pass)
    ACQ["sail_azimuth"] = nav_azimuth([np.array([[r[2], r[3]] for r in by_pass[p]]) for p in order])
    print(f"sail-line azimuth from the navigation: {ACQ['sail_azimuth']:.1f}° (and the reverse)")
    az = np.radians(ACQ["sail_azimuth"])
    ua, uc = np.array([np.sin(az), np.cos(az)]), np.array([np.cos(az), -np.sin(az)])
    seen = set(); shots = []; tracks = []
    for p in order:
        rows = by_pass[p]
        valid, feather = OBS_VALID.get(p, (None, 0.0)) if enfield else (None, 0.0)
        if len(rows) < 2:
            continue
        xy = np.array([[r[2], r[3]] for r in rows])
        head = xy[-1] - xy[0]; head /= np.linalg.norm(head)          # direction of travel (file = time order)
        kept = []
        for sid, sp, e, n in rows:
            if valid is not None and not any(lo <= sp <= hi for lo, hi in valid):
                continue
            # one shot per position: passes repeating the same track (4D repeats) are dropped, but infills /
            # reshoots that sit beside the prime line (filling coverage holes) are kept
            key = (int(round((e * uc[0] + n * uc[1]) / a.dedupe)), int(round((e * ua[0] + n * ua[1]) / ACQ["shot_interval"])))
            if key in seen:
                continue
            seen.add(key); kept.append((sid, sp, e, n))
        if not kept:
            continue
        for sid, sp, e, n in kept:
            shots.append((e, n, head[0], head[1], ACQ["source_crossline"].get(sid, 0.0), feather))
        tracks.append((p, np.array([[k[2], k[3]] for k in kept]), False))
    n_real = len(shots)
    if a.baseline_east and enfield:
        az = np.radians(ACQ["sail_azimuth"])
        for i, (line, sp1, e1, n1, sp2, e2, n2) in enumerate(BASELINE_EAST):
            L = np.hypot(e2 - e1, n2 - n1); u = np.array([e2 - e1, n2 - n1]) / L
            run = 1700.0                                         # run-in/out beyond the full-fold pre-plot
            dists = np.arange(-run, L + run, ACQ["shot_interval"])
            head = u if i % 2 == 0 else -u
            pts = np.array([e1, n1]) + dists[:, None] * u
            for k, (e, n) in enumerate(pts):
                shots.append((e, n, head[0], head[1], 25.0 if k % 2 else -25.0, 0.0))
            tracks.append((f"Base {line}", pts, True))
    S = np.array(shots, float)
    # thin to ~shot_step along each line (keeps both sources), random phase
    keep_every = max(1, int(round(a.shot_step / ACQ["shot_interval"])))
    sel = (np.arange(len(S)) + rng.integers(keep_every)) % keep_every == 0
    S = S[sel]
    # world -> local model metres
    li, lj = g.to_ij(S[:, 0], S[:, 1])
    loc = np.column_stack([li * m.d[0], lj * m.d[1]])
    def vec(vx, vy):
        r = g.Minv @ np.vstack([vx, vy]); r = r.T * m.d[:2]
        return r / np.linalg.norm(r, axis=1, keepdims=True)
    head = vec(S[:, 2], S[:, 3])
    stbd = vec(S[:, 3], -S[:, 2])                                # starboard = heading turned 90 deg clockwise
    pad = a.lateral_pad
    inb = (loc[:, 0] > -pad) & (loc[:, 0] < m.ext[0] + pad) & (loc[:, 1] > -pad) & (loc[:, 1] < m.ext[1] + pad)
    acq = dict(S=loc[inb], head=head[inb], stbd=stbd[inb], soff=S[inb, 4], feather=np.radians(S[inb, 5]),
               tracks=tracks)
    n_base = sum(len(t[1]) for t in tracks if t[2])
    SUMMARY["acquisition"] = dict(passes=len(by_pass), shots=n_real, baseline_shots=n_base, shots_used=int(inb.sum()),
                                  sail_azimuth=ACQ["sail_azimuth"], enfield_filters=bool(enfield),
                                  spread={k: ACQ[k] for k in ("n_streamers", "streamer_sep", "streamer_len",
                                                              "near_offset", "offset_range", "source_sep", "ahead")})
    print(f"acquisition: {len(by_pass)} passes, {n_real:,} unique valid P1/90 shots"
          + (f" + {n_base:,} pre-plot baseline-east shots" if n_base else "")
          + f"; every {keep_every}th shot -> {inb.sum():,} shots within {pad:.0f} m of the cube")
    return acq


def recorded(acq, sid, S, R, a):
    """True where a ray leaving shot sid at S (local m) and emerging at R would be recorded by the spread."""
    h = R - S
    f = acq["feather"][sid]; cf, sf = np.cos(f), np.sin(f)
    hd, sb = acq["head"][sid], acq["stbd"][sid]
    es = hd * cf[:, None] + sb * sf[:, None]                      # streamer axis (feathered)
    ec = sb * cf[:, None] - hd * sf[:, None]
    u = np.sum(h * es, 1) * (1.0 if ACQ.get("ahead", True) else -1.0); v = np.sum(h * ec, 1)
    off = np.hypot(h[:, 0], h[:, 1])
    lo, hi = ACQ["offset_range"]
    rc = acq["soff"][sid] + v                                     # receiver crossline from vessel centreline
    half = ACQ["streamer_sep"] * ACQ["n_streamers"] / 2
    ok = (u >= ACQ["near_offset"]) & (u <= ACQ["near_offset"] + ACQ["streamer_len"]) \
        & (np.abs(rc) <= half) & (off >= lo) & (off <= hi)
    if a.discrete_streamers:
        pos = (np.arange(ACQ["n_streamers"]) - (ACQ["n_streamers"] - 1) / 2) * ACQ["streamer_sep"]
        ok &= np.min(np.abs(rc[:, None] - pos[None, :]), 1) <= a.streamer_tol
    # azimuth of the offset vector relative to the sail line (0 = inline, 90 = crossline)
    az = np.degrees(np.arctan2(np.abs(v), np.abs(u)))
    return ok, az


# ---------------------------------------------------------------- one-way mode
def run_oneway(m, shots, a, rng):
    nvox = m.nx * m.ny * m.nz
    acc = np.zeros(nvox, dtype=np.float64)
    ds = ray_step(m, a)
    nmax = int(3 * np.linalg.norm(m.ext) / ds)
    batch = max(1, a.batch_rays // a.nrays)
    t0 = time.time()
    for b in range(0, len(shots), batch):
        S = shots[b:b + batch]
        fans = [ray_fan(a.nrays, a.max_angle, rng) for _ in S]
        t = np.concatenate([f[0] for f in fans]); w = np.concatenate([f[1] for f in fans])
        p = np.repeat(np.column_stack([S, np.full(len(S), 1e-3)]), a.nrays, axis=0)
        idx_buf, w_buf = [], []
        for it in range(nmax):
            p, t = rk2_step(m, p, t, ds)
            ok = m.inside(p)
            p, t, w = p[ok], t[ok], w[ok]
            if len(p) == 0:
                break
            ii = np.rint(p / m.d).astype(np.int64)
            np.clip(ii, 0, [m.nx - 1, m.ny - 1, m.nz - 1], out=ii)
            idx_buf.append((ii[:, 0] * m.ny + ii[:, 1]) * m.nz + ii[:, 2]); w_buf.append(w * ds)
            if len(idx_buf) >= 50:
                acc += np.bincount(np.concatenate(idx_buf), np.concatenate(w_buf), minlength=nvox)
                idx_buf, w_buf = [], []
        if idx_buf:
            acc += np.bincount(np.concatenate(idx_buf), np.concatenate(w_buf), minlength=nvox)
        done = min(b + batch, len(shots))
        print(f"  shots {done}/{len(shots)}  ({time.time() - t0:.0f}s)", flush=True)
    vol = acc.reshape(m.nx, m.ny, m.nz)
    r = a.out_smooth if a.out_smooth is not None else 1.0
    if r > 0:                                  # tame Monte-Carlo speckle
        vol = gaussian_filter(vol, r)
    # normalise: rays-per-shot path length per voxel volume -> mean = 1 inside the lit region
    vol /= np.prod(m.d)
    lit = vol[vol > 0]
    if lit.size:
        vol /= np.median(lit)
    return vol


# ---------------------------------------------------------------- horizon mode
def load_horizon(a, m):
    if getattr(a, "horizon_grid", None) is not None:
        h = a.horizon_grid - m.z0
        mask = np.isfinite(h)
        if not mask.all():                      # fill holes with nearest value; outputs masked later
            from scipy.ndimage import distance_transform_edt
            idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
            h = h[tuple(idx)]
        m.hmask = mask
    elif a.horizon is not None:
        if a.horizon.endswith(".npy"):
            h = np.load(a.horizon).astype(float)
        else:
            h = np.loadtxt(a.horizon).astype(float)     # plain grid, nil rows x nxl cols
        if h.shape != (m.nx, m.ny):
            sys.exit(f"Horizon grid shape {h.shape} must match (inline, xline) = {(m.nx, m.ny)}")
        h = h - m.z0
    else:
        h = np.full((m.nx, m.ny), a.horizon_depth - m.z0)
    h = gaussian_filter(h, [a.smooth / m.d[0], a.smooth / m.d[1]], mode="nearest")
    hx, hy = np.gradient(h, m.d[0], m.d[1])
    return np.stack([h, hx, hy], axis=-1)


def run_horizon(m, shots, a, rng, acq=None):
    H = load_horizon(a, m)
    nfine = 45                                    # 2-degree incidence-angle bins, 0-90
    nazi = 6                                      # azimuth sectors: 15 deg from the sail line (streamer) / 30 deg (ideal)
    hist = np.zeros((m.nx, m.ny, nfine), np.float32)
    azh = np.zeros((m.nx, m.ny, nazi), np.float32)
    # loss bookkeeping per reflection bin: why rays that DID reflect here were not recorded
    loss = {k: np.zeros((m.nx, m.ny), np.float32) for k in ("offset", "spread", "lost")}
    lo_off, hi_off = ACQ["offset_range"] if acq is not None else (0.0, a.max_offset)

    def add_loss(key, xy, wt):
        ok = (xy[:, 0] >= 0) & (xy[:, 0] <= m.ext[0]) & (xy[:, 1] >= 0) & (xy[:, 1] <= m.ext[1])
        ix = np.clip(np.rint(xy[ok, 0] / m.d[0]).astype(int), 0, m.nx - 1)
        iy = np.clip(np.rint(xy[ok, 1] / m.d[1]).astype(int), 0, m.ny - 1)
        np.add.at(loss[key], (ix, iy), wt[ok])
    ds = ray_step(m, a)
    nmax = int(4 * np.linalg.norm(m.ext) / ds)
    batch = max(1, a.batch_rays // a.nrays)
    t0 = time.time()
    for b in range(0, len(shots), batch):
        S = shots[b:b + batch]
        n = len(S) * a.nrays
        if acq is None:
            fans = [ray_fan(a.nrays, a.max_angle, rng) for _ in S]
        else:   # aim rays toward the streamers (ahead of the source)
            ids = np.arange(b, b + len(S))
            flip = 0.0 if ACQ.get("ahead", True) else np.pi
            fans = [ray_fan(a.nrays, a.max_angle, rng, np.arctan2(acq["head"][k, 1], acq["head"][k, 0]) + flip, a.az_window)
                    for k in ids]
        t = np.concatenate([f[0] for f in fans]); w = np.concatenate([f[1] for f in fans])
        p = np.repeat(np.column_stack([S, np.full(len(S), 1e-3)]), a.nrays, axis=0)
        sid = np.repeat(np.arange(b, b + len(S)), a.nrays)
        src = p[:, :2].copy()
        refl = np.zeros(n, bool)
        rxy = np.zeros((n, 2)); rang = np.zeros(n)
        for it in range(nmax):
            p, t = rk2_step(m, p, t, ds)
            # --- reflection at horizon (downgoing, not yet reflected)
            hv = interp2(H, p[:, 0] / m.d[0], p[:, 1] / m.d[1])
            cross = (~refl) & (p[:, 2] >= hv[:, 0])
            if cross.any():
                nrm = np.column_stack([-hv[cross, 1], -hv[cross, 2], np.ones(cross.sum())])
                nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
                tc = t[cross]
                cosi = np.sum(tc * nrm, axis=1)
                t[cross] = tc - 2 * cosi[:, None] * nrm
                p[cross, 2] = hv[cross, 0] - 1e-3
                refl[cross] = True
                rxy[cross] = p[cross, :2]
                rang[cross] = np.degrees(np.arccos(np.clip(np.abs(cosi), 0, 1)))
            # --- recorded at surface?
            up = refl & (p[:, 2] <= 0)
            if up.any():
                ui = np.where(up)[0]
                in_cube = (rxy[ui, 0] >= 0) & (rxy[ui, 0] <= m.ext[0]) & (rxy[ui, 1] >= 0) & (rxy[ui, 1] <= m.ext[1])
                if acq is None:
                    off = np.linalg.norm(p[up, :2] - src[up], axis=1)
                    good = (off <= a.max_offset) & in_cube
                    dv = p[up, :2] - src[up]
                    az_all = np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180
                else:
                    good, az_all = recorded(acq, sid[ui], src[ui], p[ui, :2], a)
                    good &= in_cube
                gi = ui[good]
                bad = ui[~good]
                if len(bad):
                    offb = np.linalg.norm(p[bad, :2] - src[bad], axis=1)
                    oo = (offb < lo_off) | (offb > hi_off)
                    add_loss("offset", rxy[bad[oo]], w[bad[oo]])
                    add_loss("spread", rxy[bad[~oo]], w[bad[~oo]])
                ix = np.clip(np.rint(rxy[gi, 0] / m.d[0]).astype(int), 0, m.nx - 1)
                iy = np.clip(np.rint(rxy[gi, 1] / m.d[1]).astype(int), 0, m.ny - 1)
                ib = np.clip((rang[gi] / 2).astype(int), 0, nfine - 1)
                np.add.at(hist, (ix, iy, ib), w[gi])
                az = az_all[good]
                span = 180.0 if acq is None else 90.0
                ia = np.clip((az / (span / nazi)).astype(int), 0, nazi - 1)
                np.add.at(azh, (ix, iy, ia), w[gi])
            # --- drop finished / lost rays (out of model, recorded, or turned before target)
            keep = m.inside(p, top=True) & ~up
            gone = refl & ~keep & ~up                 # reflected, then left the model / dived below it
            if gone.any():
                add_loss("lost", rxy[gone], w[gone])
            p, t, w, src, refl, rxy, rang, sid = (p[keep], t[keep], w[keep], src[keep], refl[keep], rxy[keep],
                                                  rang[keep], sid[keep])
            if len(p) == 0:
                break
        if refl.any():                                # still travelling when the step budget ran out
            add_loss("lost", rxy[refl], w[refl])
        done = min(b + batch, len(shots))
        print(f"  shots {done}/{len(shots)}  ({time.time() - t0:.0f}s)", flush=True)
    r = a.out_smooth if a.out_smooth is not None else max(2.0, 100.0 / m.d[0])
    if r > 0:                                     # smooth laterally only, not across angle
        sg = [r, r * m.d[0] / m.d[1], 0]
        hist = gaussian_filter(hist, sg)
        azh = gaussian_filter(azh, sg)
        loss = {k: gaussian_filter(v, sg[:2]) for k, v in loss.items()}
    hz = H[..., 0] + m.z0
    if getattr(m, "hmask", None) is not None:
        hist[~m.hmask] = 0; azh[~m.hmask] = 0
        for v in loss.values(): v[~m.hmask] = 0
        hz = np.where(m.hmask, hz, np.nan)
    m.loss = loss
    return hist, azh, hz, H


# ---------------------------------------------------------------- seismic attributes along the horizon
def horizon_attributes(path, h_twt, ilines, xlines, a):
    """Along-horizon attributes from a TWT seismic SEG-Y, on the cube's inline/xline grid:
       coherence - 3x3-trace semblance in a +-window around the horizon (1 = continuous, low = faults,
                   channel edges, chaotic or steeply dipping reflectors; not dip-steered)
       rms       - RMS amplitude in the same window
    Reads one inline at a time, so memory stays small."""
    from scipy.ndimage import uniform_filter
    import contextlib
    nx, ny = h_twt.shape
    half = a.attr_window / 2.0
    try:
        import segyio
        opener = segyio.open(path, "r", iline=a.iline_byte, xline=a.xline_byte)
    except ImportError:
        class _F:                                    # same few attributes, from the numpy reader
            def __init__(s_):
                s_.r = SegyNP(path, a.iline_byte, a.xline_byte)
                s_.samples, s_.ilines, s_.xlines = s_.r.samples, s_.r.ilines, s_.r.xlines
                s_.iline = type("I", (), {"__getitem__": lambda _, il: s_.r.inline(il)})()
        opener = contextlib.nullcontext(_F())
    with opener as f:
        t = np.asarray(f.samples, float); dt = t[1] - t[0]
        nw = int(round(2 * half / dt)) + 1
        s_il = np.asarray(f.ilines, float); s_xl = np.asarray(f.xlines, float)
        W = np.full((nx, ny, nw), np.nan, np.float32)
        jx = np.searchsorted(s_xl, xlines); okx = (jx < len(s_xl)) & np.isclose(s_xl[np.clip(jx, 0, len(s_xl) - 1)], xlines)
        for i, il in enumerate(ilines):
            k = np.searchsorted(s_il, il)
            if k >= len(s_il) or not np.isclose(s_il[k], il):
                continue
            tr = f.iline[int(s_il[k])]                       # (n_xl, ns)
            for j in np.where(okx & np.isfinite(h_twt[i]))[0]:
                k0 = int(round((h_twt[i, j] - half - t[0]) / dt))
                if 0 <= k0 and k0 + nw <= tr.shape[1]:
                    W[i, j] = tr[jx[j], k0:k0 + nw]
    valid = np.isfinite(W).all(-1)
    Wz = np.nan_to_num(W)
    sumA = uniform_filter(Wz, size=(3, 3, 1)) * 9               # stack of 9 neighbours per sample
    sumB = uniform_filter(Wz ** 2, size=(3, 3, 1)) * 9
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = (sumA ** 2).sum(-1) / (9 * sumB.sum(-1))
        rms = np.sqrt((Wz ** 2).mean(-1))
    coh[~valid] = np.nan; rms[~valid] = np.nan
    print(f"seismic attributes: {valid.mean() * 100:.0f}% of horizon traces extracted (window ±{half:g} ms)")
    return dict(coherence=coh, rms=rms)


# ---------------------------------------------------------------- QC figures
# Two looks, picked with --style:
#   rokdoc - khaki panels, white map canvas, blue inline / red crossline grid, amplitude-style ramps
#   hrs    - Hampson-Russell: Windows-grey panels, bright-green grid, blue annotations, the
#            green-yellow-red-cyan-blue-magenta angle bar drawn as discrete steps with a boxed header
THEMES = {
    "rokdoc": dict(bg="#e7e9d0", outline="#7a2416", il="#2a3ad0", xl="#d42a1e", grid="#d8d8d8", grid_lw=0.5,
                   xtick="#000000", ytick="#000000", fonts=("Arial", "Tahoma", "Liberation Sans", "DejaVu Sans"),
                   discrete=0, well="#1b7a3a", label_box="#d9d9d9", hist="#c8c8c8", click="#2a3ad0",
                   well_cols=["#1b7a3a", "#d4800e", "#7b3fa0", "#b0302a", "#2a7ab0"], marker=None,
                   title_weight="bold", section_grid=False, contour="#00c8ff"),
    "hrs": dict(bg="#f0f0f0", outline="#000000", il="#9a9a9a", xl="#9a9a9a", grid="#00dd00", grid_lw=0.8,
                xtick="#1c1cd0", ytick="#000000", fonts=("Tahoma", "Verdana", "Segoe UI", "DejaVu Sans"),
                discrete=24, well="#e00000", label_box="#ffffff", hist="#9be29b", click="#1c1cd0",
                well_cols=["#e00000", "#006400", "#1c1cd0", "#c000c0", "#ff8c00"], marker="s",
                title_weight="normal", section_grid=True, contour="#000000"),
}
THEMES["clean"] = dict(bg="#fcfcfb", outline="#52514e", il="#e4e3df", xl="#e4e3df", grid="#ecebe7", grid_lw=0.5,
                       xtick="#52514e", ytick="#52514e",
                       fonts=("SF Pro Text", "Helvetica Neue", "Inter", "Segoe UI", "Arial", "DejaVu Sans"),
                       discrete=0, well="#0b0b0b", label_box=None, hist="#d6d5d0", click="#0b0b0b",
                       well_cols=["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"], marker=None,
                       title_weight="semibold", section_grid=False, contour="#d03b3b")
STYLE = dict(THEMES["rokdoc"], name="rokdoc")
RD_BG, RD_OUTLINE, RD_IL, RD_XL = STYLE["bg"], STYLE["outline"], STYLE["il"], STYLE["xl"]


def set_style(name):
    global RD_BG, RD_OUTLINE, RD_IL, RD_XL
    STYLE.clear(); STYLE.update(THEMES[name], name=name)
    RD_BG, RD_OUTLINE, RD_IL, RD_XL = STYLE["bg"], STYLE["outline"], STYLE["il"], STYLE["xl"]


def _rd_cmaps():
    """(illumination, diverging far/near, depth/velocity, angle) colour maps for the current style."""
    from matplotlib.colors import LinearSegmentedColormap as L
    if STYLE["name"] == "clean":
        # one-hue sequential ramps (light = low), blue <-> grey <-> red diverging, per the chart palette
        blue = ["#e7f0fc", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
        heat = L.from_list("clean_blue", blue)
        angle = L.from_list("clean_orange", ["#fdeee6", "#f9cdb7", "#f4a582", "#eb6834", "#c4501f", "#8f3510", "#5c2108"])
        amp = L.from_list("clean_div", ["#8f2424", "#e34948", "#f2a9a4", "#f0efec", "#9ec5f4", "#3987e5", "#184f95"])
        cool = L.from_list("clean_slate", ["#f0efec", "#c3c2b7", "#8d8c85", "#52514e", "#2a2a28"])
        out = []
        for c in (heat, amp, cool, angle):
            c.set_bad("#f4f3ef"); out.append(c)
        return tuple(out)
    if STYLE["name"] == "hrs":
        # HRS angle bar, 0 deg (green) -> 65 deg (magenta), as in the Angle Gather colour key
        angle = L.from_list("hrs_angle", [(0.00, "#00b050"), (0.12, "#3ccf3c"), (0.20, "#a6e22a"), (0.27, "#eef01e"),
                                          (0.32, "#ffe000"), (0.36, "#ffb000"), (0.39, "#ff7800"), (0.44, "#f02800"),
                                          (0.48, "#dc0000"), (0.54, "#a03c1e"), (0.57, "#8c8c32"), (0.60, "#40b08c"),
                                          (0.63, "#3cdcdc"), (0.69, "#4ab4f0"), (0.75, "#2a6ef0"), (0.82, "#1e28f0"),
                                          (0.88, "#5a1ee6"), (0.94, "#a01ee6"), (1.00, "#e61ee6")])
        heat = L.from_list("hrs_map", ["#7a00a0", "#2828f0", "#00b4ff", "#00c850", "#c8e600", "#ffd200",
                                       "#ff7800", "#e60000"])          # HRS map bar: purple (low) -> red (high)
        amp = L.from_list("hrs_div", ["#e60000", "#ff9a9a", "#ffffff", "#9a9aff", "#0000e6"])
        cool = heat
    else:
        heat = L.from_list("rokdoc_heat", ["#24120a", "#5c2410", "#a8200c", "#e0400e", "#f5901a", "#ffd02a", "#ffff9a"])
        amp = L.from_list("rokdoc_amp", [(0.0, "#ffff00"), (0.17, "#ff9a00"), (0.33, "#d41c00"), (0.45, "#4a2a12"),
                                         (0.5, "#b8b8b8"), (0.56, "#14146e"), (0.72, "#2030e0"), (1.0, "#a6f6f6")])
        cool = L.from_list("rokdoc_cool", ["#f4f4ef", "#c4c8d4", "#7d8ccc", "#2c3cb4", "#10145a"])
        angle = heat
    out = []
    for c in (heat, amp, cool, angle):
        if STYLE["discrete"]:
            c = c.resampled(STYLE["discrete"])
        c.set_bad("white")
        out.append(c)
    return tuple(out)


def _plt(show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    fam = next((f for f in STYLE["fonts"] if f in have), "sans-serif")
    plt.rcParams.update({"figure.facecolor": RD_BG, "savefig.facecolor": RD_BG, "axes.facecolor": "white",
                         "font.family": fam, "font.size": 9, "axes.titlesize": 10,
                         "axes.edgecolor": {"rokdoc": "#555555", "hrs": "#000000"}.get(STYLE["name"], "#d6d5d0"),
                         "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                         "xtick.labelcolor": STYLE["xtick"], "ytick.labelcolor": STYLE["ytick"],
                         "axes.titleweight": "normal"})
    return plt


class MapGeom:
    """Index grid <-> world X/Y (from SEG-Y CDP coordinates when available, else local metres)."""
    def __init__(self, m):
        self.nx, self.ny = m.nx, m.ny
        il, xl = m.ilines, m.xlines
        self.il, self.xl = il, xl
        w = getattr(m, "world", None)
        if w is not None:
            cX, cY = w
            dil = il[1] - il[0] if len(il) > 1 else 1; dxl = xl[1] - xl[0] if len(xl) > 1 else 1
            self.o = np.array([cX[0] + cX[1] * il[0] + cX[2] * xl[0], cY[0] + cY[1] * il[0] + cY[2] * xl[0]])
            self.M = np.array([[cX[1] * dil, cX[2] * dxl], [cY[1] * dil, cY[2] * dxl]])
            self.real = True
        else:
            self.o = np.zeros(2); self.M = np.diag([m.d[0], m.d[1]]); self.real = False
        I, J = np.meshgrid(np.arange(m.nx), np.arange(m.ny), indexing="ij")
        self.X, self.Y = self.to_xy(I, J)
        self.Minv = np.linalg.inv(self.M)

    def to_xy(self, i, j):
        return (self.o[0] + self.M[0, 0] * i + self.M[0, 1] * j, self.o[1] + self.M[1, 0] * i + self.M[1, 1] * j)

    def to_ij(self, x, y):
        r = self.Minv @ np.array([x - self.o[0], y - self.o[1]])
        return r[0], r[1]


def load_wells(a):
    if a.wells and a.wells.lower().endswith(".las"):
        w = read_las_header(a.wells)
        return [(w["name"], w["x"], w["y"])] if w.get("x") is not None else []
    if a.wells:
        out = []
        for ln in open(a.wells):
            t = [s.strip() for s in ln.replace("\t", ",").split(",")]
            try:
                out.append((t[0], float(t[1]), float(t[2])))
            except (ValueError, IndexError):
                pass
        return out
    return list(DEFAULT_WELLS)


def _nice(v):
    e = 10 ** np.floor(np.log10(v)); f = v / e
    return (1 if f < 1.5 else 2 if f < 3.5 else 5 if f < 7.5 else 10) * e


def rd_map(ax, g, data, cmap, vmin, vmax, title=None, wells=(), corners="lines", grid=True, norm=None):
    """Draw one map in RokDoc style; returns the mesh (for colourbars)."""
    kw = dict(norm=norm) if norm is not None else dict(vmin=vmin, vmax=vmax)
    pc = ax.pcolormesh(g.X, g.Y, np.asarray(data, float), shading="nearest", cmap=cmap, rasterized=True, **kw)
    clean = STYLE["name"] == "clean"
    if grid and not clean:
        for idx, col, n in ((0, RD_IL, g.nx), (1, RD_XL, g.ny)):
            lines = g.il if idx == 0 else g.xl
            step = max(1, int(_nice(n / 5)))
            for k in range(0, n, step):
                xs, ys = (g.X[k, :], g.Y[k, :]) if idx == 0 else (g.X[:, k], g.Y[:, k])
                ax.plot(xs, ys, color=col, lw=0.6, alpha=0.75, zorder=3)
    cx, cy = g.to_xy(np.array([0, g.nx - 1, g.nx - 1, 0, 0]), np.array([0, 0, g.ny - 1, g.ny - 1, 0]))
    ax.plot(cx, cy, color=RD_OUTLINE, lw=0.8 if clean else 1.3, zorder=4)
    if corners and clean:
        for (ci, cj), x, y in zip(((0, 0), (g.nx - 1, g.ny - 1)), cx[[0, 2]], cy[[0, 2]]):
            ax.annotate(f"IL {g.il[ci]:.0f} · XL {g.xl[cj]:.0f}", (x, y), xytext=(0, -9 if ci == 0 else 5),
                        textcoords="offset points", ha="center", fontsize=6.5, color="#8d8c85", zorder=6)
    elif corners:
        ctr = np.array([cx[:4].mean(), cy[:4].mean()])
        for (ci, cj), x, y in zip(((0, 0), (g.nx - 1, 0), (g.nx - 1, g.ny - 1), (0, g.ny - 1)), cx[:4], cy[:4]):
            txt = f"[IL: {g.il[ci]:.0f} XL: {g.xl[cj]:.0f}]"
            if corners == "full" and g.real:
                txt += f"\n[X: {x:.0f} Y: {y:.0f}]"
            ha = "left" if x >= ctr[0] else "right"; va = "bottom" if y >= ctr[1] else "top"
            ax.annotate(txt, (x, y), xytext=(4 if ha == "left" else -4, 3 if va == "bottom" else -3),
                        textcoords="offset points", ha=ha, va=va, fontsize=6.5, color="#333333", zorder=6)
    for name, wx, wy in (wells if clean else ()):
        import matplotlib.patheffects as pe
        ax.plot(wx, wy, marker="o", ms=4.5, mfc="#0b0b0b", mec="white", mew=1.0, zorder=7)
        ax.annotate(name.replace("_", " ").title(), (wx, wy), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color="#0b0b0b", zorder=8, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    for name, wx, wy in (() if clean else wells):
        ax.plot(wx, wy, marker="o", ms=8, mfc="white", mec=STYLE["well"], mew=1.8, zorder=7)
        ax.plot(wx, wy, marker="+", ms=8, color=STYLE["well"], mew=1.4, zorder=8)
        ax.annotate(name, (wx, wy), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7.5,
                    zorder=8, bbox=dict(boxstyle="square,pad=0.15", fc=STYLE["label_box"], ec="#888888", lw=0.5))
    # frame: Easting on top, Northing rotated on the left, light tick grid, equal aspect
    px, py = np.ptp(cx) * 0.13, np.ptp(cy) * 0.09
    ax.set_xlim(cx.min() - px, cx.max() + px); ax.set_ylim(cy.min() - py, cy.max() + py)
    ax.set_aspect("equal")
    if not clean:
        ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
    else:
        for sp in ax.spines.values(): sp.set_visible(False)
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7 if clean else 7.5, length=0 if clean else 3)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90); lab.set_va("center")
    ax.tick_params(axis="y", labelrotation=90)
    ax.grid(color=STYLE["grid"], lw=STYLE["grid_lw"]); ax.set_axisbelow(True)
    if not g.real:
        ax.set_xlabel("x (m, local)", fontsize=8); ax.set_ylabel("y (m, local)", fontsize=8)
    # scale bar (bottom-left)
    L = _nice(np.ptp(cx) * 0.2)
    x0 = ax.get_xlim()[0] + 0.04 * np.diff(ax.get_xlim())[0]; y0 = ax.get_ylim()[0] + 0.035 * np.diff(ax.get_ylim())[0]
    tk = 0.012 * np.diff(ax.get_ylim())[0]
    sbc = "#52514e" if clean else "k"
    ax.plot([x0, x0 + L], [y0, y0], color=sbc, lw=1, zorder=9)
    for xx in (x0, x0 + L):
        ax.plot([xx, xx], [y0 - tk, y0 + tk], color=sbc, lw=1, zorder=9)
    ax.text(x0, y0 + 1.6 * tk, f"{L / 1000:g} km" if clean else f"{L:.0f}m", fontsize=7 if clean else 8,
            color=sbc, va="bottom", zorder=9)
    if title and clean:
        t1, _, t2 = title.partition("\n")
        ax.set_title(t1, loc="left", pad=16 if t2 else 8, fontsize=10.5, fontweight="semibold", color="#0b0b0b")
        if t2:
            ax.text(0, 1.012, t2, transform=ax.transAxes, fontsize=8, color="#52514e", va="bottom")
    elif title:
        ax.set_title(title, pad=22 if True else 6)
    return pc


def _suptitle_kw():
    if STYLE["name"] == "clean":
        return dict(fontweight="semibold", x=0.01, ha="left", color="#0b0b0b")
    return dict(fontweight=STYLE["title_weight"])


def rd_colorbar(fig, pc, ax, label, **kw):
    clean = STYLE["name"] == "clean"
    cb = fig.colorbar(pc, ax=ax, fraction=kw.pop("fraction", 0.03 if clean else 0.045),
                      pad=kw.pop("pad", 0.02 if clean else 0.03), aspect=kw.pop("aspect", 30 if clean else 20), **kw)
    cb.ax.tick_params(labelsize=8, labelcolor="#52514e" if clean else "#000000", length=0 if clean else 3.5)
    if clean:
        cb.set_label(label, fontsize=8, color="#52514e")
        cb.outline.set_visible(False)
    elif STYLE["name"] == "hrs":
        # HRS colour key: discrete boxes, one label per step, header text in a box above the bar
        n = STYLE["discrete"]; lo, hi = pc.norm.vmin, pc.norm.vmax
        if n and lo is not None and hi is not None and "ticks" not in kw:
            step = max(1, n // 12)
            cb.set_ticks(np.linspace(lo, hi, n + 1)[::step])
            cb.ax.yaxis.set_major_formatter(__import__("matplotlib").ticker.FormatStrFormatter(
                "%.0f" if hi - lo >= 10 else "%.2g"))
        cb.ax.set_title(label.replace(" (", "\n("), fontsize=8, pad=6,
                        bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="#000000", lw=0.6))
        cb.outline.set_edgecolor("#000000")
    else:
        cb.set_label(label, fontsize=9, fontweight="bold")
        cb.outline.set_edgecolor("#777777")
    return cb


def qc_oneway(vol, m, out, show):
    plt = _plt(show)
    from matplotlib.widgets import Slider
    z = m.z0 + np.arange(m.nz) * m.d[2]
    vmax = np.percentile(vol[vol > 0], 98) if (vol > 0).any() else 1
    kw = dict(cmap="Blues", vmin=0, vmax=vmax)
    st = {"ix": m.nx // 2, "iy": m.ny // 2, "k": m.nz // 2}

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(bottom=0.16, hspace=0.35, wspace=0.25)
    im_il = ax[0, 0].imshow(vol[st["ix"]].T, extent=[0, m.ext[1], z[-1], z[0]], aspect="auto", **kw)
    im_xl = ax[0, 1].imshow(vol[:, st["iy"]].T, extent=[0, m.ext[0], z[-1], z[0]], aspect="auto", **kw)
    im_z = ax[1, 0].imshow(vol[:, :, st["k"]].T, origin="lower", extent=[0, m.ext[0], 0, m.ext[1]], **kw)
    im_v = ax[1, 1].imshow(m.vs[st["ix"]].T, extent=[0, m.ext[1], z[-1], z[0]], aspect="auto", cmap="Greys")
    fig.colorbar(im_z, ax=ax[:, 0], shrink=0.6, label="relative illumination (median lit voxel = 1)")
    fig.colorbar(im_v, ax=ax[1, 1], label="smoothed velocity")
    ax[0, 0].set_xlabel("y (m)"); ax[0, 0].set_ylabel("depth (m)")
    ax[0, 1].set_xlabel("x (m)"); ax[1, 1].set_xlabel("y (m)"); ax[1, 1].set_ylabel("depth (m)")
    ax[1, 0].set_xlabel("x (m)"); ax[1, 0].set_ylabel("y (m)")
    hl = ax[0, 0].axhline(z[st["k"]], color="0.4", lw=0.8, ls="--")
    hl2 = ax[0, 1].axhline(z[st["k"]], color="0.4", lw=0.8, ls="--")

    def titles():
        ax[0, 0].set_title(f"Inline {st['ix']} (x = {st['ix'] * m.d[0]:.0f} m)")
        ax[0, 1].set_title(f"Crossline {st['iy']} (y = {st['iy'] * m.d[1]:.0f} m)")
        ax[1, 0].set_title(f"Depth slice {z[st['k']]:.0f} m")
        ax[1, 1].set_title(f"Smoothed velocity, inline {st['ix']}")
    titles()
    fig.suptitle("One-way (source-side) ray illumination", fontsize=13)
    fig.savefig(out, dpi=110)
    print("wrote", out)
    if not show:
        plt.close(fig); return

    sz = Slider(fig.add_axes([0.12, 0.08, 0.76, 0.02]), "depth", 0, m.nz - 1, valinit=st["k"], valstep=1)
    sx = Slider(fig.add_axes([0.12, 0.05, 0.76, 0.02]), "inline", 0, m.nx - 1, valinit=st["ix"], valstep=1)
    sy = Slider(fig.add_axes([0.12, 0.02, 0.76, 0.02]), "xline", 0, m.ny - 1, valinit=st["iy"], valstep=1)

    def upd(_):
        st["k"], st["ix"], st["iy"] = int(sz.val), int(sx.val), int(sy.val)
        im_z.set_data(vol[:, :, st["k"]].T); im_il.set_data(vol[st["ix"]].T)
        im_xl.set_data(vol[:, st["iy"]].T); im_v.set_data(m.vs[st["ix"]].T)
        hl.set_ydata([z[st["k"]]] * 2); hl2.set_ydata([z[st["k"]]] * 2)
        titles(); fig.canvas.draw_idle()
    for sl in (sz, sx, sy):
        sl.on_changed(upd)
    fig._sliders = (sz, sx, sy)          # keep references alive


def _relative(x, mask):
    """Scale x so 1 = its 'well-lit' level (75th percentile inside the mask)."""
    v = x[mask & (x > 0)]
    return x / np.percentile(v, 75) if v.size else x * 0


def trace_example(m, a, H=None, n=21, azimuth_deg=0.0, x0=None, y0=None):
    """Trace a 2D-like fan of n rays from one shot in a vertical plane (azimuth from +x) and keep
    the full paths. With H (horizon), rays reflect specularly and come back up."""
    x0 = m.ext[0] / 2 if x0 is None else x0
    y0 = m.ext[1] / 2 if y0 is None else y0
    th = np.radians(np.linspace(-a.max_angle, a.max_angle, n))
    az = np.radians(azimuth_deg)
    t = np.stack([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)], 1)
    p = np.tile([x0, y0, 1e-3], (n, 1)).astype(float)
    ds = ray_step(m, a) / 2
    paths = [[q.copy()] for q in p]
    alive = np.ones(n, bool); refl = np.zeros(n, bool)
    ang = np.full(n, np.nan); rec = np.full((n, 2), np.nan); rpt = np.full((n, 3), np.nan)
    for _ in range(int(4 * np.linalg.norm(m.ext) / ds)):
        idx = np.where(alive)[0]
        if not len(idx): break
        pp, tt = rk2_step(m, p[idx], t[idx], ds)
        if H is not None:
            hv = interp2(H, pp[:, 0] / m.d[0], pp[:, 1] / m.d[1])
            cr = (~refl[idx]) & (pp[:, 2] >= hv[:, 0])
            if cr.any():
                nrm = np.column_stack([-hv[cr, 1], -hv[cr, 2], np.ones(cr.sum())])
                nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
                ci = np.sum(tt[cr] * nrm, 1)
                tt[cr] = tt[cr] - 2 * ci[:, None] * nrm
                pp[cr, 2] = hv[cr, 0] - 1e-3
                refl[idx[cr]] = True
                ang[idx[cr]] = np.degrees(np.arccos(np.clip(np.abs(ci), 0, 1)))
                rpt[idx[cr]] = pp[cr]
        p[idx], t[idx] = pp, tt
        for j, q in zip(idx, pp): paths[j].append(q.copy())
        up = refl[idx] & (pp[:, 2] <= 0)
        rec[idx[up]] = pp[up, :2]
        alive[idx] = m.inside(pp) & ~up
    return [np.array(pth) for pth in paths], ang, rec, rpt, np.array([x0, y0])


def qc_rays(m, a, out, show, H=None):
    """Example ray paths over a velocity section: what the illumination maps are made of."""
    plt = _plt(show)
    import matplotlib as mpl
    z = m.z0 + np.arange(m.nz) * m.d[2]
    # shot position: at the chosen well (if it is inside the survey), else the centre
    x0, y0, where = m.ext[0] / 2, m.ext[1] / 2, "the survey centre"
    if getattr(m, "world", None) is not None:
        g = MapGeom(m)
        wl = [w for w in load_wells(a) if (a.ray_well is None or w[0] == a.ray_well)]
        for name, wx, wy in wl:
            fi, fj = g.to_ij(wx, wy)
            if 0 <= fi <= m.nx - 1 and 0 <= fj <= m.ny - 1:
                x0, y0, where = fi * m.d[0], fj * m.d[1], name
                break
    ci, cj = int(round(x0 / m.d[0])), int(round(y0 / m.d[1]))
    sets = [(0.0, "x", cj, lambda q: q[:, 0], m.ext[0]),
            (90.0, "y", ci, lambda q: q[:, 1], m.ext[1])]
    acq = getattr(m, "acq", None)
    if acq is not None:   # one shot sailing along the sail line (+ direction), spread from ACQ
        g = MapGeom(m)
        az = np.radians(ACQ["sail_azimuth"])
        hv = g.Minv @ np.array([np.sin(az), np.cos(az)]); hv = hv * m.d[:2]; hv /= np.linalg.norm(hv)
        if hv[1] < 0: hv = -hv
        sv = g.Minv @ np.array([np.cos(az), -np.sin(az)]); sv = sv * m.d[:2]; sv /= np.linalg.norm(sv)
        if hv[1] < 0: sv = -sv
        one = dict(head=hv[None, :], stbd=sv[None, :], soff=np.zeros(1), feather=np.zeros(1))
    fig, ax = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    cmap = _rd_cmaps()[3] if STYLE["name"] == "hrs" else mpl.colormaps["plasma"]
    norm = mpl.colors.Normalize(0, a.max_angle)
    vlo, vhi = np.percentile(m.vs[:, :, ::4], [1, 99])
    for x, (azd, lbl, sl, hor, L) in zip(ax, sets):
        sec = m.vs[:, sl, :] if lbl == "x" else m.vs[sl, :, :]
        im = x.imshow(sec.T, extent=[0, L, z[-1], z[0]], aspect="auto", cmap="Greys", alpha=0.85 if
                      STYLE["name"] == "rokdoc" else 0.45, vmin=vlo, vmax=vhi)
        if STYLE["section_grid"]:   # HRS gather look: dotted depth lines, green grid
            for zz in np.arange(0, z[-1], 100.0):
                x.axhline(zz, color="#000000", lw=0.5 if zz % 500 == 0 else 0.3, ls="-" if zz % 500 == 0 else ":",
                          alpha=0.6, zorder=0.5)
            x.tick_params(axis="x", labelcolor=STYLE["xtick"])
        paths, ang, rec, rpt, src = trace_example(m, a, H, n=a.example_rays, azimuth_deg=azd, x0=x0, y0=y0)
        s0 = src[0] if lbl == "x" else src[1]
        if H is not None:
            hz = H[:, cj, 0] if lbl == "x" else H[ci, :, 0]
            xs = np.arange(len(hz)) * (m.d[0] if lbl == "x" else m.d[1])
            x.plot(xs, hz + m.z0, color="#1f9e89", lw=2, label="target horizon")
        for pth, an, rc in zip(paths, ang, rec):
            if not len(pth): continue
            off = abs((rc[0] if lbl == "x" else rc[1]) - s0) if np.isfinite(rc).all() else np.inf
            if acq is not None and np.isfinite(rc).all():
                ok1, _ = recorded(one, np.zeros(1, int), src[None, :], rc[None, :], a)
                off = 0.0 if ok1[0] else np.inf
            if H is None:
                x.plot(hor(pth), pth[:, 2] + m.z0, color="#2f6db5", lw=1)
            elif np.isnan(an):               # never reached target (turned, or left the model)
                x.plot(hor(pth), pth[:, 2] + m.z0, color="0.55", lw=0.8, ls=":")
            elif off <= (a.max_offset if acq is None else 1.0):   # recorded -> counts toward illumination
                x.plot(hor(pth), pth[:, 2] + m.z0, color=cmap(norm(an)), lw=1.4)
            else:                            # reflected but beyond max offset -> not recorded
                x.plot(hor(pth), pth[:, 2] + m.z0, color=cmap(norm(an)), lw=0.8, ls="--", alpha=0.6)
        if H is not None:
            ok = np.isfinite(rpt[:, 0])
            x.plot((rpt[ok, 0] if lbl == "x" else rpt[ok, 1]), rpt[ok, 2] + m.z0, "o", ms=4,
                   mfc="white", mec="k", mew=0.8, zorder=5, label="reflection points")
            if acq is None:
                x.axvspan(max(0, s0 - a.max_offset), min(L, s0 + a.max_offset), ymin=0.985, ymax=1,
                          color="#1f9e89", alpha=0.6, label=f"receivers (±{a.max_offset:.0f} m)")
            elif lbl == "y":
                n0, L0 = ACQ["near_offset"], ACQ["streamer_len"]
                sg_ = 1 if ACQ.get("ahead", True) else -1
                x.axvspan(min(s0 + sg_ * n0, s0 + sg_ * (n0 + L0)), max(s0 + sg_ * n0, s0 + sg_ * (n0 + L0)),
                          ymin=0.985, ymax=1, color="#1f9e89", alpha=0.7,
                          label=f"streamers ({n0:.0f}–{n0 + L0:.0f} m {'ahead' if sg_ > 0 else 'behind'})")
            else:
                hw = ACQ["streamer_sep"] * ACQ["n_streamers"] / 2
                x.axvspan(s0 - hw, s0 + hw, ymin=0.985, ymax=1, color="#1f9e89", alpha=0.7,
                          label=f"streamer spread width (±{hw:.0f} m)")
        x.plot(s0, z[0], marker="*", ms=16, color="#e8a33d", mec="k", zorder=6, label="shot")
        x.set_xlim(0, L); x.set_ylim(z[-1], z[0])
        x.set_xlabel("distance along section (m)"); x.set_ylabel("depth (m)")
        lines = m.ilines if lbl == "x" else m.xlines
        dd = m.d[0] if lbl == "x" else m.d[1]
        sec2 = x.secondary_xaxis("top", functions=(
            lambda d, L0=lines[0], st=(lines[1] - lines[0]), dd=dd: L0 + d / dd * st,
            lambda n, L0=lines[0], st=(lines[1] - lines[0]), dd=dd: (n - L0) / st * dd))
        sec2.set_xlabel("inline" if lbl == "x" else "crossline", fontsize=8); sec2.tick_params(labelsize=8)
        fixed = f"XL {m.xlines[cj]:.0f}" if lbl == "x" else f"IL {m.ilines[ci]:.0f}"
        x.set_title(f"{'Crossline' if lbl == 'x' else 'Inline'} section {fixed} - example rays from a shot at {where}",
                    fontweight=STYLE["title_weight"])
        x.legend(loc="lower right", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01, label="smoothed velocity")
    if H is not None:
        fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax, location="bottom", shrink=0.5, pad=0.01,
                     label="incidence angle at target (°)   —   solid = recorded,  dashed = not recorded "
                           + ("(outside the streamer spread or 587–3213 m offset range)" if acq is not None
                              else "(beyond max offset)") + ",  dotted grey = turned before reaching target")
    fig.suptitle("Ray paths through the (smoothed) velocity model"
                 + ("  —  one shot sailing NNE (22°); lines shot SSW record the mirror image" if acq is not None else ""),
                 fontsize=13)
    fig.savefig(out, dpi=110); print("wrote", out)
    if not show: plt.close(fig)


def avo_products(hist, azh, edges, min_rel, balance=(0, -1), az_span=180.0):
    """Derive AVO-oriented maps from the per-bin incidence-angle histogram (2-degree bins).
    Each angle stack is normalised to its own well-lit level, because near angles always
    collect fewer rays per bin than far ones; 'lit' means >= min_rel of that level."""
    fine_c = np.arange(hist.shape[2]) * 2 + 1.0              # bin centres
    total = hist.sum(-1)
    footprint = total > 0.02 * np.percentile(total[total > 0], 75) if (total > 0).any() else total > 0
    raw = np.stack([hist[..., (fine_c >= lo) & (fine_c < hi)].sum(-1)
                    for lo, hi in zip(edges[:-1], edges[1:])], -1)
    rel = np.stack([_relative(raw[..., k], footprint) for k in range(raw.shape[-1])], -1)
    total_rel = _relative(total, footprint)
    ok = rel >= min_rel
    hi = np.array(edges[1:])                                # highest angle range that is lit
    max_usable = np.where(ok.any(-1), hi[ok.shape[-1] - 1 - np.argmax(ok[..., ::-1], axis=-1)], 0.0)
    max_usable[~footprint] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        cdf = np.cumsum(hist, -1) / np.maximum(total[..., None], 1e-9)
        p90 = np.where(total_rel >= min_rel, fine_c[np.argmax(cdf >= 0.9, axis=-1)], np.nan)
        mean_ang = np.where(total_rel >= min_rel, (hist * fine_c).sum(-1) / np.maximum(total, 1e-9), np.nan)
        balance = np.log2(np.maximum(rel[..., balance[1]], 0.05) / np.maximum(rel[..., balance[0]], 0.05))
    balance[total_rel < min_rel] = np.nan
    az_rel = np.stack([_relative(azh[..., k], footprint) for k in range(azh.shape[-1])], -1)
    az_ok = az_rel >= min_rel
    tops = (np.arange(azh.shape[-1]) + 1) * az_span / azh.shape[-1]
    az_max = np.where(az_ok.any(-1), tops[azh.shape[-1] - 1 - np.argmax(az_ok[..., ::-1], axis=-1)], 0.0)
    az_max = np.where(footprint, az_max, np.nan)
    return dict(total=total_rel, raw=raw, stacks=rel, mean_ang=mean_ang, p90=p90, az_max=az_max,
                max_usable=max_usable, balance=balance, az_ok=az_ok.sum(-1), footprint=footprint)


def qc_horizon(hist, azh, hz, m, a, out, show):
    plt = _plt(show)
    heat, amp, cool, angle = _rd_cmaps()
    edges = [float(e) for e in a.angle_bins.split(",")]
    acq = getattr(m, "acq", None)
    bal = tuple(int(v) for v in a.balance.split(","))
    bal = tuple(b if b >= 0 else len(edges) - 1 + b for b in bal)
    P = avo_products(hist, azh, edges, a.min_rel, bal, 90.0 if acq is not None else 180.0)
    g = MapGeom(m)
    names = (["Near", "Mid", "Far", "Ultra-far"] if [round(e) for e in edges] == [8, 19, 30, 41, 52]
             else [""] * (len(edges) - 1))
    sname = lambda k: f"{names[k]} {edges[k]:g}–{edges[k + 1]:g}°".strip()
    wells = load_wells(a) if g.real else []
    figs = []
    hname = os.path.splitext(os.path.basename(a.horizon))[0] if a.horizon else f"{a.horizon_depth:g} m"

    # --- 1. overview
    f1, ax = plt.subplots(1, 4, figsize=(22, 6.4), constrained_layout=True)
    k = np.clip((np.nan_to_num(hz - m.z0) / m.d[2]).astype(int), 1, m.nz - 1)
    tt = np.cumsum(1.0 / m.vs, axis=2) * m.d[2]
    t_h = np.take_along_axis(tt, k[..., None], 2)[..., 0]
    vavg = np.where(np.isfinite(hz), (k * m.d[2]) / t_h, np.nan)
    pc = rd_map(ax[0], g, hz, cool, np.nanpercentile(hz, 1), np.nanpercentile(hz, 99),
                f"Horizon: {hname} (depth)", wells, corners="full")
    rd_colorbar(f1, pc, ax[0], "depth (m)")
    if acq is not None:   # shot tracks (thinned for display)
        for name, pts, base in acq["tracks"]:
            q = pts[::10]
            ax[0].plot(q[:, 0], q[:, 1], color="#222222", lw=0.5, alpha=0.55, ls="--" if base else "-", zorder=4)
        ax[0].set_xlim(ax[0].get_xlim()); ax[0].set_ylim(ax[0].get_ylim())
        ax[0].set_title(f"Horizon: {hname} (depth)\nlines: M5 source tracks (P1/90), dashed = baseline pre-plot", pad=22)
    offtxt = (f"offset {ACQ['offset_range'][0]:.0f}–{ACQ['offset_range'][1]:.0f} m, {ACQ['n_streamers']:.0f} × {ACQ['streamer_len']:.0f} m streamers"
              if acq is not None else f"offset ≤ {a.max_offset:.0f} m, full azimuth")
    pc = rd_map(ax[1], g, P["total"], heat, 0, 1.5, f"Total reflection illumination\n({offtxt})", wells)
    rd_colorbar(f1, pc, ax[1], "illumination (1 = well lit)")
    if acq is not None:
        pc = rd_map(ax[2], g, P["az_max"], angle, 0, 90,
                    "Widest source–receiver azimuth lit\n(from the sail line; 0° = inline)", wells)
        rd_colorbar(f1, pc, ax[2], "azimuth from sail line (°)")
    else:
        pc = rd_map(ax[2], g, np.where(P["footprint"], P["az_ok"], np.nan), heat, 0, azh.shape[2],
                    "Azimuth coverage (30° sectors)", wells)
        rd_colorbar(f1, pc, ax[2], f"sectors lit (≥ {a.min_rel:g} × well lit)")
    pc = rd_map(ax[3], g, vavg, cool, np.nanpercentile(vavg, 1), np.nanpercentile(vavg, 99),
                "Average velocity above horizon", wells)
    if (m.null_frac > 0.5).any():
        ax[3].contour(g.X, g.Y, (m.null_frac > 0.5).astype(float), levels=[0.5], colors="#ff00ff", linewidths=1.0, zorder=5)
        ax[3].set_title("Average velocity above horizon\n(magenta: null traces in input)", pad=22)
    rd_colorbar(f1, pc, ax[3], "velocity (m/s)")
    f1.suptitle("Two-way, horizon-based ray illumination - overview", fontsize=13, **_suptitle_kw())
    figs.append((f1, "_qc.png", ax))

    # --- 2. angle-stack illumination maps (common colour scale)
    ns = P["stacks"].shape[-1]
    ncol = min(ns, 3); nrow = int(np.ceil(ns / ncol))
    f2, ax = plt.subplots(nrow, ncol, figsize=(5.8 * ncol + 1.5, 6.0 * nrow), constrained_layout=True, squeeze=False)
    for k in range(nrow * ncol):
        x = ax.flat[k]
        if k >= ns:
            x.axis("off"); continue
        pc = rd_map(x, g, P["stacks"][..., k], heat, 0, 1.5, f"{sname(k)} incidence", wells,
                    corners="full" if k == 0 else "lines")
        x.contour(g.X, g.Y, np.nan_to_num(P["stacks"][..., k]), levels=[a.min_rel], colors=STYLE["contour"],
                  linewidths=1.0, zorder=5)
    rd_colorbar(f2, pc, ax, f"illumination, relative to that stack's well-lit level\n"
                f"({'cyan' if STYLE['name'] == 'rokdoc' else 'black'} line = {a.min_rel:g})",
                fraction=0.02)
    f2.suptitle(f"Illumination by angle range on {hname}  (angle-stack equivalents)", fontsize=13, **_suptitle_kw())
    figs.append((f2, "_angle_stacks.png", ax.flat))

    # --- 3. AVO diagnostics (+ click for the angle distribution at a location)
    f3, ax = plt.subplots(2, 2, figsize=(15, 13), constrained_layout=True)
    amax = 65.0 if STYLE["name"] == "hrs" else max(edges)        # HRS angle key runs 0-65 deg
    maps = (ax[0, 0], ax[0, 1], ax[1, 0])
    pc = rd_map(ax[0, 0], g, P["max_usable"], angle, 0, amax,
                f"Max lit angle  (highest angle range ≥ {a.min_rel:g} × well lit)", wells, corners="full")
    rd_colorbar(f3, pc, ax[0, 0], "angle (°)")
    pc = rd_map(ax[0, 1], g, P["p90"], angle, 0, amax, "90th-percentile incidence angle", wells)
    rd_colorbar(f3, pc, ax[0, 1], "angle (°)")
    pc = rd_map(ax[1, 0], g, P["balance"], amp, -2, 2,
                f"Far/near balance  ({sname(bal[1])} vs {sname(bal[0])})\n"
                + ("warm = far under-lit,  cool = near under-lit,  grey = balanced" if STYLE["name"] == "rokdoc"
                   else "red = far under-lit,  blue = near under-lit,  white = balanced"), wells)
    cb = rd_colorbar(f3, pc, ax[1, 0], "far ÷ near illumination", ticks=[-2, -1, 0, 1, 2])
    cb.ax.set_yticklabels(["¼", "½", "1", "2", "4"])
    hx = ax[1, 1]
    hx.set_facecolor("white")
    fine_c = np.arange(hist.shape[2]) * 2 + 1.0
    glob = hist.sum((0, 1))
    hx.bar(fine_c, glob / max(glob.sum(), 1e-9) * 100, width=1.7, color=STYLE["hist"], label="whole horizon")
    if STYLE["name"] == "hrs":
        hx.grid(True, color=STYLE["grid"], lw=0.8); hx.set_axisbelow(True)
        hx.tick_params(axis="x", labelcolor=STYLE["xtick"])
    for e in edges: hx.axvline(e, color="#dddddd", lw=0.8, zorder=0)
    hx.set_xlim(0, max(a.max_angle, amax + 10)); hx.set_xlabel("incidence angle (°)"); hx.set_ylabel("% of hits")
    if STYLE["name"] == "clean":
        hx.set_title("Incidence-angle distribution", loc="left", fontsize=10.5, fontweight="semibold")
        hx.text(0, 1.012, "at each well; click any map to add a location", transform=hx.transAxes,
                fontsize=8, color="#52514e", va="bottom")
        for sp in ("top", "right"): hx.spines[sp].set_visible(False)
    else:
        hx.set_title("Incidence-angle distribution  (click a map, or see wells below)")
    hx.set_box_aspect(0.8)
    # wells: their angle distributions are drawn from the start
    rI = max(1, int(round(a.click_radius / m.d[0]))); rJ = max(1, int(round(a.click_radius / m.d[1])))
    def local_hist(i, j):
        return hist[max(0, i - rI):i + rI + 1, max(0, j - rJ):j + rJ + 1].sum((0, 1))
    well_cols = STYLE["well_cols"]
    for w, (name, wx, wy) in enumerate(wells):
        fi, fj = g.to_ij(wx, wy); i, j = int(round(fi)), int(round(fj))
        if 0 <= i < m.nx and 0 <= j < m.ny:
            h = local_hist(i, j)
            if STYLE["marker"]:   # HRS gradient-curve look: square points + a smooth fitted curve
                yv = h / max(h.sum(), 1e-9) * 100; okv = yv > 0
                hx.plot(fine_c[okv], yv[okv], ls="none", marker=STYLE["marker"], ms=5, mfc=well_cols[w % 5],
                        mec="#000000", mew=0.4, label=name)
                if okv.sum() > 4:
                    cf = np.polyfit(fine_c[okv], yv[okv], 2); xx = np.linspace(fine_c[okv].min(), fine_c[okv].max(), 60)
                    hx.plot(xx, np.polyval(cf, xx), color=well_cols[w % 5], lw=1.5)
            else:
                hx.step(fine_c, h / max(h.sum(), 1e-9) * 100, where="mid", color=well_cols[w % 5], lw=1.6, label=name)
            SUMMARY.setdefault("wells", []).append(dict(
                name=name, inline=m.ilines[i], xline=m.xlines[j], depth=hz[i, j], max_lit_angle=P["max_usable"][i, j],
                far_near=2 ** P["balance"][i, j], illumination=P["total"][i, j]))
            print(f"{name}: IL {m.ilines[i]:.0f} XL {m.xlines[j]:.0f}, depth {hz[i, j]:.0f} m, "
                  f"max lit angle {P['max_usable'][i, j]:g}°, far/near {2 ** P['balance'][i, j]:.2f}")
    sel_bar = [None]; marker = [[]]

    def onclick(ev):
        if ev.inaxes not in maps or ev.xdata is None:
            return
        fi, fj = g.to_ij(ev.xdata, ev.ydata)
        if not (0 <= fi <= m.nx - 1 and 0 <= fj <= m.ny - 1):
            return
        i, j = int(round(fi)), int(round(fj))
        h = local_hist(i, j)
        if sel_bar[0] is not None: sel_bar[0].remove()
        for mk in marker[0]: mk.remove()
        sel_bar[0] = hx.bar(fine_c, h / max(h.sum(), 1e-9) * 100, width=0.9, color=STYLE["click"], alpha=0.75,
                            label=f"IL {m.ilines[i]:.0f} XL {m.xlines[j]:.0f} (±{a.click_radius:g} m)")
        X, Y = g.X[i, j], g.Y[i, j]
        marker[0] = [x.plot(X, Y, marker="o", ms=10, mfc="none", mec="k", mew=1.6, zorder=10)[0] for x in maps]
        hx.legend(loc="upper left", fontsize=8)
        lit = (fine_c[h > 0.05 * h.max()] if h.max() > 0 else [])
        print(f"IL {m.ilines[i]:.0f} XL {m.xlines[j]:.0f} (X {X:.0f}, Y {Y:.0f}): {h.sum():.0f} hits, depth {hz[i, j]:.0f} m, "
              f"angles lit ≈ {min(lit, default=0):.0f}–{max(lit, default=0):.0f}°, max lit {P['max_usable'][i, j]:g}°")
        f3.canvas.draw_idle()
    hx.legend(loc="upper left", fontsize=8)
    f3.canvas.mpl_connect("button_press_event", onclick)
    f3.suptitle(f"AVO illumination diagnostics on {hname}", fontsize=13, **_suptitle_kw())
    figs.append((f3, "_avo.png", maps))

    for f, suf, _ in figs:
        f.savefig(out + suf, dpi=110); print("wrote", out + suf)
        if not show: plt.close(f)
    return P


def qc_veltype(chk, out, show):
    """Velocity-type check picture: the mean velocity trend as given, and what Dix would make of it."""
    plt = _plt(show)
    fig, ax = plt.subplots(figsize=(6.4, 6.2), constrained_layout=True)
    t = np.array(chk["t_ms"])
    ax.plot(chk["v_mean"], t, color="#2a78d6", lw=2, label="cube as supplied (mean trace)")
    ax.plot(chk["dix_mean"], t, color="#eb6834", lw=1.6, label="interval velocity if it were RMS (Dix)")
    ax.axvspan(1300, 7000, color="#f0efec", zorder=0, label="plausible interval velocities")
    ax.invert_yaxis(); ax.set_xlabel("velocity (m/s)"); ax.set_ylabel("two-way time (ms)")
    ax.set_xlim(1000, max(7500, np.nanmax(chk["v_mean"]) * 1.1))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(color="#ecebe7", lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"Velocity type check: looks {chk['type']}, used as {chk.get('used', '?')}", loc="left",
                 fontsize=10.5, fontweight="semibold")
    fig.savefig(out, dpi=110); print("wrote", out)
    if not show:
        plt.close(fig)


# ---------------------------------------------------------------- dead-spot diagnosis
def qc_why(hist, hz, H, m, a, P, out, show, attrs=None):
    """Why is the horizon dark here? Classifies each dead bin by what happened to the rays, and compares
    dead vs lit areas against candidate causes (dip, crossline dip, curvature, steps/faults in the
    horizon, overburden velocity anomalies, source-track gaps, seismic coherence)."""
    plt = _plt(show)
    import matplotlib as mpl
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    heat, amp, cool, angle = _rd_cmaps()
    g = MapGeom(m)
    wells = load_wells(a) if g.real else []
    fp = P["footprint"] & np.isfinite(hz)
    dead = fp & (P["total"] < a.min_rel)
    lit = fp & ~dead
    if not dead.any():
        print("no dead spots (total illumination >= min-rel everywhere) - skipping the diagnosis figure")
        SUMMARY["diagnosis"] = dict(dead_pct=0.0, threshold=a.min_rel, factors=[])
        return
    # ---- 1. what happened to the rays (per reflection bin)
    L = getattr(m, "loss", {})
    rec = hist.sum(-1)
    missed = L.get("offset", 0) + L.get("spread", 0)
    lost = L.get("lost", 0)
    reached = rec + missed + lost
    v = reached[fp & (reached > 0)]
    reached_rel = reached / (np.percentile(v, 75) if v.size else 1)
    cls = np.zeros(hz.shape, int)                        # 0 lit, 1 shadow, 2 missed spread, 3 lost
    cls[dead & (reached_rel < 0.5)] = 1
    rest = dead & (reached_rel >= 0.5)
    cls[rest & (missed >= lost)] = 2
    cls[rest & (missed < lost)] = 3
    cls_f = np.where(fp, cls, np.nan).astype(float)
    nd = dead.sum()
    share = {k: (cls == k).sum() / nd * 100 for k in (1, 2, 3)}
    off_sh = (L["offset"][rest].sum() / max(missed[rest].sum(), 1e-9) * 100) if "offset" in L else 0
    # ---- 2. candidate causes
    hx, hy = H[..., 1], H[..., 2]
    dip = np.degrees(np.arctan(np.hypot(hx, hy)))
    if g.real:
        az = np.radians(ACQ["sail_azimuth"])
        sv = g.Minv @ np.array([np.cos(az), -np.sin(az)]); sv = sv * m.d[:2]; sv /= np.linalg.norm(sv)
    else:
        sv = np.array([1.0, 0.0])
    xdip = np.degrees(np.arctan(np.abs(hx * sv[0] + hy * sv[1])))         # dip component across the sail line
    hxx = np.gradient(hx, m.d[0], axis=0); hyy = np.gradient(hy, m.d[1], axis=1)
    curv = 0.5 * (hxx + hyy) * 1000.0                                      # 1/km, + = syncline (bowl, depth)
    raw = getattr(a, "horizon_grid", None)
    if raw is not None:
        from scipy.ndimage import distance_transform_edt
        rm = np.isfinite(raw)
        rf = raw[tuple(distance_transform_edt(~rm, return_distances=False, return_indices=True))] if not rm.all() else raw
        gx, gy = np.gradient(rf, m.d[0], m.d[1])
        step = np.clip(np.degrees(np.arctan(np.hypot(gx, gy))) - dip, 0, None)   # local steepness beyond the trend
        step = gaussian_filter(step, 1.0)
    else:
        step = np.zeros_like(dip)
    k = np.clip((np.nan_to_num(hz - m.z0) / m.d[2]).astype(int), 1, m.nz - 1)
    t_h = np.take_along_axis(np.cumsum(1.0 / m.vs, axis=2) * m.d[2], k[..., None], 2)[..., 0]
    vavg = (k * m.d[2]) / t_h
    vres = vavg - gaussian_filter(vavg, [2000 / m.d[0], 2000 / m.d[1]], mode="nearest")
    acq = getattr(m, "acq", None)
    if acq is not None:
        from scipy.spatial import cKDTree
        I, J = np.meshgrid(np.arange(m.nx) * m.d[0], np.arange(m.ny) * m.d[1], indexing="ij")
        sdist = cKDTree(acq["S"]).query(np.column_stack([I.ravel(), J.ravel()]))[0].reshape(m.nx, m.ny)
    else:
        sdist = None
    q = lambda x, p: np.nanpercentile(x[fp], p)
    factors = [
        ("Steep dip (> 15°)", dip > 15),
        ("Dip across the sail line (> 8°)", xdip > 8),
        ("Strong curvature (top 5%)", np.abs(curv) > q(np.abs(curv), 95)),
        ("Step / fault in horizon (> 5° above trend)", step > 5),
        ("Overburden velocity anomaly (> " + f"{max(30.0, q(np.abs(vres), 95)):.0f} m/s)",
         np.abs(vres) > max(30.0, q(np.abs(vres), 95))),
    ]
    if sdist is not None:
        factors.append(("Gap between source tracks (> 200 m)", sdist > 200))
    if (m.null_frac > 0.5).any():
        factors.append(("Null traces in velocity input", m.null_frac > 0.5))
    if getattr(m, "hmask", None) is not None and (~m.hmask).any():
        factors.append(("No horizon pick (interpolated)", ~m.hmask))
    if attrs is not None:
        coh = attrs["coherence"]
        factors.append(("Low seismic coherence (bottom 10%)", np.nan_to_num(coh, nan=1) < q(coh, 10)))
    rows = []
    for name, flag in factors:
        dsh = (flag & dead).sum() / max(nd, 1) * 100
        lsh = (flag & lit).sum() / max(lit.sum(), 1) * 100
        rows.append((name, dsh, lsh, dsh / max(lsh, 0.5)))
    rows.sort(key=lambda r: -r[1] * min(r[3], 10))
    SUMMARY["diagnosis"] = dict(dead_pct=nd / fp.sum() * 100, threshold=a.min_rel,
                                shadow_pct=share[1], missed_pct=share[2], lost_pct=share[3], missed_offset_pct=off_sh,
                                factors=[dict(name=r[0], dead=r[1], lit=r[2], lift=r[3]) for r in rows])
    print("\nDEAD-SPOT DIAGNOSIS  ({:.0f}% of the mapped horizon is below {:g} x well lit)".format(
        nd / fp.sum() * 100, a.min_rel))
    print(f"  shadow - few rays reach the horizon:            {share[1]:5.1f}% of dead area")
    print(f"  rays reflect but miss the spread / offset range: {share[2]:5.1f}%  "
          f"(of these misses {off_sh:.0f}% offset range, {100 - off_sh:.0f}% outside the streamer spread)")
    print(f"  rays reflect but leave the model / turn:         {share[3]:5.1f}%")
    print(f"  {'factor':46s} {'in dead':>8s} {'in lit':>8s} {'x more':>7s}")
    for name, dsh, lsh, lift in rows:
        print(f"  {name:46s} {dsh:7.0f}% {lsh:7.0f}% {lift:7.1f}")

    # ---- figure
    panels = [("cls", None), ("table", None), ("total", None), ("dip", dip), ("xdip", xdip), ("curv", curv),
              ("step", step), ("vres", vres)]
    panels.append(("sdist", sdist) if sdist is not None else ("blank", None))
    if attrs is not None:
        panels += [("coh", attrs["coherence"]), ("rms", attrs["rms"]), ("blank", None)]
    nrow = len(panels) // 3
    fig, axs = plt.subplots(nrow, 3, figsize=(19, 6.3 * nrow), constrained_layout=True)
    ax = axs.ravel()
    red = "#d03b3b"
    def outline(x):
        x.contour(g.X, g.Y, np.where(fp, P["total"], 1.0), levels=[a.min_rel], colors=red, linewidths=0.9, zorder=5)
    pal = ["#f0efec", "#2a78d6", "#eb6834", "#1baf7a"]
    for i, (key, data) in enumerate(panels):
        x = ax[i]
        if key == "cls":
            rd_map(x, g, cls_f, ListedColormap(pal), -0.5, 3.5, "Why is it dark?\nwhat happened to rays at each dead spot", wells, corners="full")
            x.legend(handles=[Patch(fc=pal[1], label=f"Shadow - few rays reach the horizon ({share[1]:.0f}%)"),
                              Patch(fc=pal[2], label=f"Reflected, but missed the spread / offsets ({share[2]:.0f}%)"),
                              Patch(fc=pal[3], label=f"Reflected, then lost from the model ({share[3]:.0f}%)"),
                              Patch(fc=pal[0], label="Lit")], loc="upper left", fontsize=7.5, frameon=False,
                     bbox_to_anchor=(0, -0.02), ncol=1)
        elif key == "table":
            x.axis("off")
            x.set_title("What dead spots have in common", loc="left", fontsize=10.5, fontweight="semibold")
            y = 0.93
            x.text(0.0, y, "factor", fontsize=8, color="#52514e", transform=x.transAxes)
            for col, lab in ((0.70, "dead"), (0.83, "lit"), (0.97, "× more")):
                x.text(col, y, lab, fontsize=8, color="#52514e", ha="right", transform=x.transAxes)
            for name, dsh, lsh, lift in rows:
                y -= 0.075
                strong = dsh >= 30 and lift >= 2
                kw = dict(fontsize=8.5, transform=x.transAxes, color="#0b0b0b",
                          fontweight="semibold" if strong else "normal")
                x.text(0.0, y, name, **kw)
                x.text(0.70, y, f"{dsh:.0f}%", ha="right", **kw)
                x.text(0.83, y, f"{lsh:.0f}%", ha="right", **kw)
                x.text(0.97, y, f"{lift:.1f}", ha="right", **kw)
                x.plot([0, 0.97], [y - 0.02, y - 0.02], color="#ecebe7", lw=0.6, transform=x.transAxes)
            x.text(0.0, y - 0.1, "Share of dead / lit area where each factor is present.\n"
                   "Bold = present in ≥30% of dead area and ≥2× more common than in lit area.\n"
                   "Red outlines on every map = dead spots (total illumination < "
                   f"{a.min_rel:g} × well lit).", fontsize=7.5, color="#52514e", transform=x.transAxes, va="top")
        elif key == "total":
            pc = rd_map(x, g, P["total"], heat, 0, 1.5, "Total illumination", wells); outline(x)
            rd_colorbar(fig, pc, x, "relative (1 = well lit)")
        elif key == "blank":
            x.axis("off")
        else:
            spec = {"dip": (angle, 0, max(5, q(dip, 99)), "Horizon dip", "degrees"),
                    "xdip": (angle, 0, max(5, q(xdip, 99)), "Dip across the sail line\nnarrow-azimuth spreads lose these reflections sideways", "degrees"),
                    "curv": (amp, -q(np.abs(curv), 98), q(np.abs(curv), 98), "Horizon curvature\nfocusing (+) / defocusing (−)", "1/km"),
                    "step": (angle, 0, max(2, q(step, 99)), "Steps in the horizon\nlocal dip above the smooth trend: faults, channel edges", "degrees"),
                    "vres": (amp, -max(20, q(np.abs(vres), 98)), max(20, q(np.abs(vres), 98)),
                             "Overburden velocity anomaly\naverage velocity above target minus its 2 km trend", "m/s"),
                    "sdist": (heat, 0, 400, "Distance to nearest source track\nreal shots (P1/90), after duplicate removal", "metres"),
                    "coh": (cool, q(data, 2), 1, "Seismic coherence along horizon\nlow = faults, channels, chaotic or steep reflectors", "semblance"),
                    "rms": (heat, 0, q(data, 98), "Seismic RMS amplitude along horizon", "amplitude")}[key]
            cm, lo_, hi_, title, unit = spec
            if key == "coh":
                cm = cm.reversed()
            pc = rd_map(x, g, np.where(fp, data, np.nan), cm, lo_, hi_, title, wells); outline(x)
            rd_colorbar(fig, pc, x, unit)
    fig.suptitle(f"Dead-spot diagnosis on {os.path.splitext(os.path.basename(a.horizon or 'horizon'))[0]}",
                 fontsize=14, **_suptitle_kw())
    fig.savefig(out, dpi=110); print("wrote", out)
    if not show:
        plt.close(fig)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default=DEFAULT_MODEL,
                    help="velocity model: .sgy/.segy, .h5/.hdf5, or .npy (default: hard-coded DEFAULT_MODEL)")
    ap.add_argument("--mode", choices=["oneway", "horizon"], default="oneway")
    ap.add_argument("--out", default=None, help="output basename (default: <model>_illum)")
    g = ap.add_argument_group("grid")
    g.add_argument("--dx", type=float, help="inline spacing (m); read from SEG-Y if omitted")
    g.add_argument("--dy", type=float, help="crossline spacing (m)")
    g.add_argument("--dz", type=float, help="depth sample (m)")
    g.add_argument("--z0", type=float, help="depth (or time, ms, with --time-domain) of first sample")
    g.add_argument("--time-domain", action="store_true",
                   help="input is interval velocity in two-way time (ms): convert to depth before tracing")
    g.add_argument("--dz-out", type=float, default=None, help="depth step after time->depth (m)")
    g.add_argument("--iline-byte", type=int, default=189)
    g.add_argument("--xline-byte", type=int, default=193)
    g.add_argument("--h5-dataset", default=None)
    g.add_argument("--h5-order", default="xyz", help="axis order of the HDF5 array, e.g. zxy")
    g.add_argument("--world-affine", default=None,
                   help="npy/h5 input: 'X0,Y0,dX/dIL,dY/dIL,dX/dXL,dY/dXL' at the first inline/xline")
    g.add_argument("--first-iline", type=float, default=0, help="npy/h5 input: inline number of first index")
    g.add_argument("--first-xline", type=float, default=0, help="npy/h5 input: xline number of first index")
    g = ap.add_argument_group("acquisition / rays")
    g.add_argument("--shot-spacing", type=float, default=200.0, help="shot grid spacing (m)")
    g.add_argument("--margin", type=float, default=0.0, help="keep shots this far inside the model edge (m)")
    g.add_argument("--shot-jitter", type=float, default=1.0, help="random shot shift, fraction of spacing (0 = regular)")
    g.add_argument("--surface-velocity", type=float, default=1500.0,
                   help="if the cube starts below 0, pad overburden ramping from this velocity at the surface "
                        "(0 = rays start at the top of the cube)")
    g.add_argument("--example-rays", type=int, default=25, help="rays drawn in the ray-path figure")
    g.add_argument("--nrays", type=int, default=400, help="rays per shot")
    g.add_argument("--max-angle", type=float, default=60.0, help="max take-off angle from vertical (deg)")
    g.add_argument("--max-offset", type=float, default=4000.0, help="horizon mode: max recorded offset (m)")
    g.add_argument("--smooth", type=float, default=150.0, help="Gaussian smoothing length of slowness (m)")
    g.add_argument("--step-frac", type=float, default=None,
                   help="ray step as fraction of smallest cell (default: auto, ~smooth/8)")
    g.add_argument("--batch-rays", type=int, default=200000, help="rays traced together (memory)")
    g.add_argument("--out-smooth", type=float, default=None,
                   help="Gaussian smoothing of output in cells (default: 1 for oneway, ~100 m for horizon; 0 = off)")
    g.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("acquisition (horizon mode)")
    g.add_argument("--acquisition", choices=["streamer", "ideal"], default="ideal",
                   help="streamer = Enfield M5 P1/90 shots + spread (ACQ); ideal = full-azimuth patch of radius --max-offset")
    g.add_argument("--p190", default=DEFAULT_P190, help="P1/90 source navigation (.zip, folder or file)")
    g.add_argument("--shot-step", type=float, default=75.0, help="use one shot per this many metres along line")
    g.add_argument("--az-window", type=float, default=45.0, help="ray take-off azimuth window around the heading (deg)")
    g.add_argument("--lateral-pad", type=float, default=2500.0,
                   help="shots/rays allowed this far outside the cube (velocity extended from the edges)")
    g.add_argument("--no-baseline-east", dest="baseline_east", action="store_false",
                   help="leave out the pre-plot baseline lines at the east edge")
    g.add_argument("--dedupe", type=float, default=50.0,
                   help="shots closer than this across-line (same along-line position) count once (m)")
    g.add_argument("--discrete-streamers", action="store_true",
                   help="receivers only within --streamer-tol of the 8 streamers (else a continuous spread)")
    g.add_argument("--streamer-tol", type=float, default=25.0)
    g = ap.add_argument_group("target horizon (horizon mode)")
    g.add_argument("--horizon", default=None,
                   help="RokDoc-style ASCII (Inline Crossline Z, TWT or depth), or .npy depth grid (inline, xline)")
    g.add_argument("--horizon-depth", type=float, default=None, help="flat horizon at this depth (m)")
    g.add_argument("--angle-bins", default="0,10,20,30,40,50", help="incidence-angle stack edges (deg)")
    g.add_argument("--min-rel", type=float, default=0.3,
                   help="fraction of a stack's well-lit level counted as 'illuminated'")
    g.add_argument("--click-radius", type=float, default=250.0, help="radius pooled when clicking a map (m)")
    g.add_argument("--seismic", default=DEFAULT_SEISMIC,
                   help="TWT seismic SEG-Y for along-horizon coherence / RMS amplitude in the diagnosis")
    g.add_argument("--attr-window", type=float, default=24.0, help="attribute window around the horizon (ms)")
    g.add_argument("--balance", default="0,2", help="angle-stack indices (near,far) for the far/near map")
    g.add_argument("--wells", default=None, help="CSV of wells 'name,x,y' (default: DEFAULT_WELLS in the script)")
    g.add_argument("--ray-well", default=None, help="well to put the example-ray shot at (default: first inside survey)")
    ap.add_argument("--no-show", dest="show", action="store_false", help="save PNGs only, no windows")
    ap.add_argument("--style", choices=sorted(THEMES), default="clean", help="figure look: clean, rokdoc or hrs")
    g = ap.add_argument_group("spread overrides (defaults: ACQ at the top of the script) and velocity type")
    g.add_argument("--streamers", type=float, default=None, help="number of streamers")
    g.add_argument("--streamer-sep", type=float, default=None, help="streamer separation (m)")
    g.add_argument("--streamer-len", type=float, default=None, help="active streamer length (m)")
    g.add_argument("--near-offset", type=float, default=None, help="inline distance source -> nearest receiver (m)")
    g.add_argument("--offset-min", type=float, default=None, help="smallest offset kept in processing (m)")
    g.add_argument("--offset-max", type=float, default=None, help="largest offset kept in processing (m)")
    g.add_argument("--source-sep", type=float, default=None, help="crossline separation of the two sources (m)")
    g.add_argument("--shot-interval", type=float, default=None, help="shot interval along the line (m)")
    g.add_argument("--receivers", choices=["ahead", "behind"], default="ahead",
                   help="streamers ahead of the source (push-reverse / undershoot) or behind it (conventional tow)")
    g.add_argument("--line-filters", choices=["auto", "enfield", "none"], default="auto",
                   help="enfield = observer-log valid ranges + processed Cimatti lines + baseline east; "
                        "auto = on when the line names look like Enfield M5")
    g.add_argument("--vel-type", choices=["auto", "interval", "rms"], default="auto",
                   help="TWT velocity cube type; rms is converted with the Dix equation; auto = test it")
    a = ap.parse_args(sys.argv[1:] or DEFAULT_ARGS)
    set_style(a.style)
    apply_acq_args(a)
    t_start = time.time()

    if a.mode == "horizon" and a.horizon is None and a.horizon_depth is None:
        sys.exit("horizon mode needs --horizon or --horizon-depth")
    out = a.out or os.path.splitext(a.model)[0] + f"_illum_{a.mode}"
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)

    if not os.path.exists(a.model):
        sys.exit(f"Model file not found: {a.model}")
    hpts = None
    if a.mode == "horizon" and a.horizon is not None and not a.horizon.endswith(".npy"):
        if not os.path.exists(a.horizon):
            sys.exit(f"Horizon file not found: {a.horizon}")
        hpts = read_point_horizon(a.horizon)
        if hpts is not None and hpts[3] == "twt" and not a.time_domain:
            print("horizon is in TWT -> treating the velocity cube as TWT too (--time-domain switched on)")
            a.time_domain = True
    v, dx, dy, dz, z0, ilines, xlines, hgrid = load_model(a, hpts)
    a.horizon_grid = hgrid
    print(f"model {v.shape}  dx={dx} dy={dy} dz={dz} z0={z0}  v=[{np.nanmin(v):.0f}, {np.nanmax(v):.0f}]")
    m = Model(v, dx, dy, dz, z0, a.smooth, surface_v=a.surface_velocity, coarse_z=(a.mode == "horizon"))
    del v
    m.ilines, m.xlines = ilines, xlines
    m.world = a.world
    rng = np.random.default_rng(a.seed)
    acq = None
    if a.mode == "horizon" and a.acquisition == "streamer":
        if m.world is None:
            print("no world coordinates for the cube -> cannot place the P1/90 shots; using the ideal geometry")
        else:
            a.p190 = find_p190(a.p190, a.model)
            acq = load_acquisition(a, m, MapGeom(m), rng)
            m.pad_xy = a.lateral_pad
            m.acq = acq
    shots = acq["S"] if acq is not None else shot_grid(m, a.shot_spacing, a.margin, a.shot_jitter, rng)
    print(f"{len(shots):,} shots x {a.nrays} rays = {len(shots) * a.nrays:,} rays")

    if a.mode == "oneway":
        vol = run_oneway(m, shots, a, rng)
        save_volume(a, vol[..., m.pad:], out)
        qc_oneway(vol, m, out + "_qc.png", a.show)
        qc_rays(m, a, out + "_rays.png", a.show)
    else:
        hist, azh, hz, H = run_horizon(m, shots, a, rng, acq)
        qc_rays(m, a, out + "_rays.png", a.show, H)
        P = qc_horizon(hist, azh, hz, m, a, out, a.show)
        attrs = None
        seis = a.seismic
        if seis:
            if not os.path.exists(seis):
                print(f"seismic not found ({seis}) - skipping coherence/RMS")
            elif getattr(a, "horizon_twt", None) is None:
                print("seismic attributes need the horizon in TWT - skipping")
            else:
                attrs = horizon_attributes(seis, a.horizon_twt, m.ilines, m.xlines, a)
        qc_why(hist, hz, H, m, a, P, out + "_why.png", a.show, attrs)
        np.savez_compressed(out + ".npz", angle_hist_2deg=hist, azimuth_hist_30deg=azh, horizon_depth=hz,
                            angle_stacks=P["stacks"], angle_bins=np.array([float(e) for e in a.angle_bins.split(",")]),
                            angle_stacks_raw_hits=P["raw"], max_usable_angle=P["max_usable"], p90_angle=P["p90"], mean_angle=P["mean_ang"],
                            far_near_log2=P["balance"], dx=m.d[0], dy=m.d[1])
        print("wrote", out + ".npz  (all maps, shape inline x xline [x bin])")
    if "velocity_check" in SUMMARY and SUMMARY["velocity_check"].get("t_ms"):
        qc_veltype(SUMMARY["velocity_check"], out + "_veltype.png", a.show)
    SUMMARY["model"] = dict(shape=[m.nx, m.ny, m.nz], dx=m.d[0], dy=m.d[1], dz=m.d[2])
    SUMMARY["run"] = dict(mode=a.mode, shots=len(shots), rays=len(shots) * a.nrays, seconds=time.time() - t_start,
                          angle_bins=a.angle_bins, style=a.style, acquisition="streamer" if acq is not None else "ideal")
    with open(out + "_summary.json", "w") as f:
        json.dump(_jsonable(SUMMARY), f, indent=1)
    print("wrote", out + "_summary.json")
    if a.show:
        import matplotlib.pyplot as plt
        plt.show()


if __name__ == "__main__":
    main()
