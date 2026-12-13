#!/usr/bin/env python3
"""
make_demo_model.py - build a small synthetic survey so the workflow can be tried without any real data.

Writes three files into the output folder (default: ./demo_data):

  demo_vint.npy      interval-velocity cube in depth, axes (inline, crossline, depth), float32, m/s
  demo_horizon.npy   target horizon depth in metres on the same inline/crossline grid
  demo_wells.csv     three wells as "name,x,y" in the same (rotated) map coordinates the cube uses

The model is deliberately imperfect so the diagnostics have something to find:
  * a gentle regional dip plus a fold on the target horizon
  * a normal fault that steps the horizon by about 70 m
  * a fast lens above the target (acts like a carbonate / igneous body: bends and defocuses rays)
  * a slow sinuous channel in the overburden (refracts rays sideways)
  * smooth random velocity noise

Run it, then follow the command it prints.
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

NX = NY = 160            # inlines x crosslines
NZ = 240                 # depth samples
DX = DY = 25.0           # m
DZ = 10.0                # m
FIRST_IL, FIRST_XL = 1000, 2000
ORIGIN = (400000.0, 6800000.0)          # map X, Y of the first inline / crossline
ROT = np.deg2rad(22.0)                  # inlines are rotated 22 degrees from map north-east axes


def world(i, j):
    """Map X, Y for fractional grid indices (same rule the engine uses with --world-affine)."""
    c, s = np.cos(ROT), np.sin(ROT)
    return ORIGIN[0] + DX * c * i - DY * s * j, ORIGIN[1] + DX * s * i + DY * c * j


def affine_arg():
    c, s = np.cos(ROT), np.sin(ROT)
    return f"{ORIGIN[0]},{ORIGIN[1]},{DX * c:.5f},{DX * s:.5f},{-DY * s:.5f},{DY * c:.5f}"


def build(seed=7):
    rng = np.random.default_rng(seed)
    x = np.arange(NX) * DX
    y = np.arange(NY) * DY
    z = np.arange(NZ) * DZ
    X, Y = np.meshgrid(x, y, indexing="ij")
    L = NX * DX

    # --- target horizon: regional dip + fold + fault throw
    hz = 1700.0 + 120.0 * (X / L) - 60.0 * (Y / L)
    hz += 45.0 * np.exp(-(((X - 0.35 * L) / (0.22 * L)) ** 2 + ((Y - 0.65 * L) / (0.18 * L)) ** 2))
    fault = (X - 0.58 * L) + 0.35 * (Y - 0.5 * L)                 # signed distance to a NNE-trending fault
    hz += 70.0 * 0.5 * (1 + np.tanh(fault / 60.0))
    hz = gaussian_filter(hz, 1.0)

    # --- 1D background: velocity rises with depth, with two hard steps
    Z = z[None, None, :]
    v = 1600.0 + 0.85 * Z
    v += 250.0 * (Z > 600) + 300.0 * (Z > 1300)
    v = np.broadcast_to(v, (NX, NY, NZ)).copy()

    # --- fast lens above the target
    cx, cy = 0.38 * L, 0.55 * L
    r2 = ((X - cx) / 700.0) ** 2 + ((Y - cy) / 500.0) ** 2
    lens_xy = np.exp(-r2 ** 2)
    lens_z = np.exp(-(((z - 850.0) / 160.0) ** 2))
    v += 900.0 * lens_xy[:, :, None] * lens_z[None, None, :]

    # --- slow sinuous channel in the overburden
    chan_y = 0.3 * L + 0.18 * L * np.sin(2 * np.pi * x / (0.8 * L))
    d = (Y - chan_y[:, None])
    chan_xy = np.exp(-(d / 120.0) ** 2)
    chan_z = np.exp(-(((z - 480.0) / 60.0) ** 2))
    v -= 450.0 * chan_xy[:, :, None] * chan_z[None, None, :]

    # --- smooth random variation
    noise = gaussian_filter(rng.standard_normal(v.shape), (6, 6, 6))
    v += 45.0 * noise / noise.std()
    return v.astype(np.float32), hz.astype(np.float32)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_data"
    os.makedirs(out, exist_ok=True)
    v, hz = build()
    np.save(os.path.join(out, "demo_vint.npy"), v)
    np.save(os.path.join(out, "demo_horizon.npy"), hz)
    wells = {"WELL-A": (45, 70), "WELL-B": (100, 95), "WELL-C": (125, 40)}      # grid indices (inline, crossline)
    with open(os.path.join(out, "demo_wells.csv"), "w") as f:
        for name, (i, j) in wells.items():
            X, Y = world(i, j)
            f.write(f"{name},{X:.1f},{Y:.1f}\n")
    print(f"wrote {out}/demo_vint.npy {v.shape}  {out}/demo_horizon.npy {hz.shape}  {out}/demo_wells.csv")
    print(f"velocity {v.min():.0f}-{v.max():.0f} m/s, horizon {hz.min():.0f}-{hz.max():.0f} m")
    print("\nNow run:\n  python quick_illumination.py", os.path.join(out, "demo_vint.npy"), "\\\n"
          f"    --mode horizon --horizon {os.path.join(out, 'demo_horizon.npy')} --acquisition ideal \\\n"
          f"    --dx {DX} --dy {DY} --dz {DZ} --first-iline {FIRST_IL} --first-xline {FIRST_XL} \\\n"
          f"    --world-affine {affine_arg()} \\\n"
          f"    --wells {os.path.join(out, 'demo_wells.csv')} --style rokdoc --out results/demo_illumination")


if __name__ == "__main__":
    main()
