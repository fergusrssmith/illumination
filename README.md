# illumination

Quick ray-traced seismic illumination for AVO screening.

Given a velocity model and a target horizon, these tools trace rays through the model, bounce them off the horizon and count which incidence angles actually come back to the receivers. The result is a set of maps showing **how well each part of the horizon is lit at each angle**. It answers the practical AVO questions: *where are the near, mid and far stacks trustworthy, where does far-angle energy run out, and why are some areas dark?*

It is a screening tool, not a modelling or amplitude-correction tool (see [Limitations](#limitations)).

![AVO illumination diagnostics](docs/images/demo_illumination_avo.png)

> All figures in this README come from the synthetic demo in [`examples/`](examples/make_demo_model.py), rendered with the RokDoc-style theme (`--style rokdoc`). No real survey data is included in this repository.

## Contents

- [The workflow](#the-workflow)
- [Quick start](#quick-start)
- [Inputs](#inputs)
- [Reading the outputs](#reading-the-outputs)
- [Web app](#web-app)
- [Real acquisition geometry](#real-acquisition-geometry)
- [Method and assumptions](#method-and-assumptions)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)

## The workflow

```mermaid
flowchart TD
    A[Velocity cube<br/>SEG-Y, HDF5 or npy] --> B{Type check<br/>RMS or interval?}
    B -- RMS --> C[Dix equation<br/>RMS to interval]
    B -- interval --> D
    C --> D[Time to depth<br/>if the cube is in TWT]
    H[Target horizon<br/>RokDoc ASCII or flat depth] --> D
    N[Shot positions<br/>P1/90 navigation or ideal grid] --> E
    D --> E[Trace ray fans from every shot<br/>through smoothed slowness]
    E --> F[Specular reflection off the horizon<br/>using its local dip]
    F --> G[Keep rays that return inside<br/>the receiver spread and offset range]
    G --> I[Histogram per horizon cell<br/>incidence angle and azimuth]
    I --> J[Maps<br/>angle stacks, max lit angle,<br/>far/near balance, azimuth coverage]
    I --> K[Dead-spot diagnosis<br/>shadow, missed spread, lost rays<br/>plus dip, faults, anomalies]
    J --> L[PNG figures, .npz maps, summary.json]
    K --> L
```

In words:

1. **Check the velocity cube.** A time-domain cube is tested to see whether it holds interval or RMS velocity (t·V² trend, Dix-implied velocities, header hints). RMS cubes are converted with the Dix equation.
2. **Convert to depth.** Time cubes and TWT horizons are converted to depth with the interval velocities.
3. **Place the shots.** Either a regular grid with jitter (`--acquisition ideal`) or the actual source positions from P1/90 navigation files (`--acquisition streamer`).
4. **Trace rays.** Each shot sends a fan of rays down through the smoothed velocity model (curved rays, not straight lines).
5. **Reflect and record.** Rays reflect specularly off the horizon using its local dip. A ray counts only if it comes back to the surface inside the receiver spread and offset range.
6. **Accumulate.** Every horizon cell collects a histogram of incidence angles (2° bins) and azimuth sectors (30°).
7. **Map and diagnose.** The histograms become angle-stack illumination maps, the largest angle still lit from near, the far/near balance, and a breakdown of *why* dark areas are dark.

## Quick start

```bash
pip install numpy scipy matplotlib          # segyio / h5py only if you read SEG-Y or HDF5 with them
python examples/make_demo_model.py demo_data
```

The generator prints the matching command. It is:

```bash
python quick_illumination.py demo_data/demo_vint.npy \
    --mode horizon --horizon demo_data/demo_horizon.npy --acquisition ideal \
    --dx 25.0 --dy 25.0 --dz 10.0 --first-iline 1000 --first-xline 2000 \
    --world-affine 400000.0,6800000.0,23.17960,9.36516,-9.36516,23.17960 \
    --wells demo_data/demo_wells.csv --style rokdoc --out results/demo_illumination
```

On two CPU cores this takes about 30 seconds (400 shots × 400 rays). Add `--no-show` to skip the interactive matplotlib windows and write the files only.

For your own data, point the script at a SEG-Y cube and a horizon:

```bash
python quick_illumination.py Vint.sgy --mode horizon --horizon horizon.txt \
    --angle-bins 0,10,20,30,40,50 --style rokdoc
```

A TWT horizon switches on time-to-depth conversion automatically. Run `python quick_illumination.py --help` for every option. For PyCharm or double-click use, edit `DEFAULT_MODEL`, `DEFAULT_HORIZON`, `DEFAULT_P190` and `DEFAULT_ARGS` near the top of the script and press Run. They hold placeholder paths until you change them.

There is also a `oneway` mode that traces from every shot and accumulates ray path length per voxel, giving a 3D illumination volume on the model grid instead of horizon maps.

## Inputs

| Input | Formats | Notes |
|---|---|---|
| Velocity cube | SEG-Y, HDF5, `.npy` | Interval velocity, depth or TWT. SEG-Y uses `segyio` when installed, otherwise a built-in numpy reader for regular post-stack cubes. For `.npy` and HDF5 give `--dx --dy --dz`, and optionally `--world-affine` to place the cube on the map. |
| Target horizon | RokDoc ASCII (`Inline Crossline Z`), `.npy` depth grid, or `--horizon-depth` | TWT or depth. Its local dip sets the reflection angle. |
| Navigation | P1/90 `.nav` files or a `.zip` of them | Only for `--acquisition streamer`. Source positions only. |
| Wells (optional) | CSV `name,x,y`, or LAS files in the web app | Wells are marked on the maps and get their own angle histogram and a line in the run summary. |
| Seismic (optional) | TWT SEG-Y | Adds coherence and RMS amplitude along the horizon to the dead-spot diagnosis. |

Coordinate reference systems matter. The web app reads the CRS from P1/90, SEG-Y text headers and LAS headers and flags mismatches (zone, hemisphere, datum, wells outside the cube, cube not under the shot lines).

## Reading the outputs

Every run writes `<out>_*.png`, `<out>.npz` (all maps as arrays, inline × crossline) and `<out>_summary.json`. All illumination values are **relative**: 1 means "as well lit as the well-lit part of that stack", and 0.3 is the cut-off used for "illuminated".

### Overview: `_qc.png`

![Overview](docs/images/demo_illumination_qc.png)

Left to right: target horizon depth, total reflection illumination, azimuth coverage (how many of the 30° sectors are lit) and the average velocity above the horizon. The last map is a quick way to spot overburden anomalies. Here the fast lens shows up as the dark blue patch.

### Angle stacks: `_angle_stacks.png`

![Illumination by angle range](docs/images/demo_illumination_angle_stacks.png)

One map per incidence-angle range, which is what each angle stack in processing "sees". The cyan contour marks 0.3 × the stack's well-lit level. Expect the lit area to **shrink with angle**: the far stacks lose the edges first. A far stack that is dark where the near stack is lit is a warning that far-angle AVO there is unreliable.

### AVO diagnostics: `_avo.png`

![AVO diagnostics](docs/images/demo_illumination_avo.png)

- **Max lit angle**: the highest angle range that is lit contiguously from the near stack.
- **90th-percentile incidence angle**: where most of the energy sits.
- **Far/near balance**: log ratio of far to near illumination. Warm = far under-lit, cool = near under-lit, grey = balanced.
- **Incidence-angle distribution**: whole horizon (grey) against each well. Wells with very different histograms will tie to the seismic with different effective angle content. The far/near map compares two stacks (20–30° against 0–10° here); choose them with `--balance`.

### Why it is dark: `_why.png`

![Dead-spot diagnosis](docs/images/demo_illumination_why.png)

Every dead spot is classified by what happened to the rays that should have lit it:

- **Shadow**: few rays reach the horizon at all (velocity anomalies, strong refraction).
- **Reflected but missed the spread or offsets**: the reflection exists but lands outside the receivers.
- **Reflected, then lost**: rays leave the model or turn before reaching the surface.

The table beside it compares how common each suspect factor is in dead areas against lit areas (steep dip, dip across the sail line, curvature, steps and faults in the horizon, overburden velocity anomalies, gaps between source tracks, null traces). Bold rows are present in at least 30% of the dead area and at least twice as common as in lit areas.

### Ray paths: `_rays.png`

![Ray paths](docs/images/demo_illumination_rays.png)

Example rays from a shot at a well, in an inline and a crossline section. Solid rays were recorded, dashed rays fell beyond the maximum offset, and dotted grey rays turned before reaching the target. This is the intuition-builder: it shows what the maps are counting.

## Web app

```bash
python illumination_app.py
```

Opens `http://127.0.0.1:8765` in your browser. Everything runs locally; files you add are copied into `~/illumination_app_jobs`, or read in place if you give a path. It needs `quick_illumination.py` in the same folder.

It wraps the engine in three steps (navigation, velocity, horizon) and adds:

- a **survey map** of shot lines, velocity cube, horizon and wells
- the **RMS-versus-interval check** with a Dix conversion option, and the estimated target depth under each interpretation so you can compare with well tops
- **CRS verification** across navigation, cube and wells
- **LAS well import** (X/Y read from the header; several files at once)
- **saved runs** you can name, reopen, reuse the inputs of, or delete
- a small ray-bouncing animation while a run is in progress

Set `ILLUMINATION_PORT` to use a different port.

## Real acquisition geometry

`--acquisition streamer` replaces the ideal full-azimuth receiver patch with the actual source track and a modelled streamer spread. The spread is set in the `ACQ` table at the top of `quick_illumination.py` and can be overridden with flags: `--streamers`, `--streamer-sep`, `--streamer-len`, `--near-offset`, `--offset-min`, `--offset-max`, `--source-sep`, `--shot-interval` and `--receivers ahead|behind`.

The defaults describe the Enfield Monitor 5 4D survey (8 streamers of 2,800 m at 100 m separation, push-reverse undershoot, two sources), with line filters and observer-log valid ranges for that survey. For any other survey, set the spread with the flags above and use `--line-filters none`.

### Public data for the Enfield M5 example

Any UKOOA P1/90 source navigation will work; the Enfield M5 files below are the worked example. They are published on the NOPTA public portal, [NOPIMS Surveys](https://public.neats.nopta.gov.au/nopims/surveys) (search the Surveys tab for `Enfield`).

| | |
|---|---|
| **Survey ID** | `ENO0555871` |
| **Survey** | Enfield M5 4D and Cimatti 3D MSS |
| **Titleholder / contractor** | Woodside Energy Ltd / SeaBird Exploration |
| **Source vessel** | Aquila Explorer |
| **Acquired** | 28/12/2010 to 12/01/2011, permit WA-271-P, Northern Carnarvon Basin |

Items used (all under *Survey Data* and *Reports* for that survey):

| Item ID | Type | What it gave the tool |
|---|---|---|
| `P00688521` | Navigation: P1/90 ASCII 8000/80 (51 files, sequences 1-53), 19.81 MB | Source positions for every shot. Pass the zip as `--p190 P00688521.zip`. The headers state GDA94 / UTM zone 50S. |
| `P00688523` | Observer logs, 602 KB | Valid shot ranges per line and feather (the `OBS_VALID` table) |
| `P00688524` | Operations report: acquisition report, 44.6 MB | Streamer spread, offsets, shot interval and source separation (the `ACQ` table) |
| `P00688525` | Processing report: final processing report, 218.5 MB | Which lines were processed (all Enfield passes plus four Cimatti sail lines) |
| `P00688522` | Field tape listing, 31 KB | Line and tape inventory |
| `P00599650` | Interpretive report: 2011 Cimatti 3D and Enfield Monitor 5 (M5) Seismic Interpretation Report, 10.3 MB | Background only; not used in the calculations |

Only `P00688521` is needed to run the tool. The downloaded zip contains 51 `.nav` files plus `P00688521.idx`, `.log` and `.md5`, which hold no source records, so the tool passes over them. The others document where the spread and line filters came from.

**Repeating the workflow.** The shot navigation (`P00688521`) and the processed SEG-Y (`P00692129`) are public on NOPIMS, so the workflow can be repeated from them. The tool also needs an interval-velocity cube and a target horizon on the same coordinates (GDA94 / MGA zone 50S for these shots), which you supply; the example here uses a synthetic cube. The processed SEG-Y can feed the optional `--seismic` checks and a comparison against measured angle stacks, provided it is in the same domain as your horizon: `--seismic` expects a TWT volume.

The survey's *Survey Data* list has 53 items in total, and none of them is a receiver or streamer-vessel P1/90:

| Items | What they are |
|---|---|
| `P00688521` | The source-vessel P1/90 navigation used here |
| `P00688710` to `P00689030` (51 items) | SEG-D field tapes, one per line pass (28 Enfield `W10EN...` and 23 Cimatti `W10CMT...` lines), about 544 GB in total |
| `P00692129` | Processed seismic, 8.34 GB SEG-Y: PSDM full stack, final PSDM angle stacks (full, near, mid, far, ultra-far) and AVO products (intercept, gradient, goodness of fit) |

The field tapes are the only items that might carry real receiver geometry. They are large and were not opened here, so the receivers stay modelled. The processed item is the natural place to compare predicted illumination with measured far and near amplitude.

A P1/90 file holds positions for one vessel. A source vessel's file has `S` (source) records but no `R` (receiver) records, so the receivers are **modelled** around each shot, not read from navigation. A streamer vessel's P1/90 or the pre-stack trace headers would give real receiver positions.

## Method and assumptions

- **Rays.** Curved rays in a Gaussian-smoothed slowness field (default 150 m), integrated with a second-order scheme on the unit tangent. Take-off angles are spread evenly in angle and each ray is weighted by sin θ, which restores equal energy per solid angle. Shots are jittered to avoid a checkerboard footprint.
- **Reflection.** Specular, off the local dip of the target horizon. The rays go down, reflect, and are traced back up to the surface through the same model.
- **Counting.** A ray is counted when it returns inside the receiver spread and the offset range (`--max-offset`, default 4,000 m). Incidence angle is recorded at the horizon.
- **Time to depth.** Interval velocities are integrated from the surface, with an overburden ramp from `--surface-velocity` if the cube starts below zero.
- **Dix check.** For TWT cubes, an RMS field has t·V² non-decreasing and Dix-implied interval velocities inside a plausible band; an interval field does not. The check reports the evidence and lets you override it.

## Limitations

- **High-frequency approximation.** Ray theory fails near caustics, in thin beds and in strongly scattering overburden. Treat results as relative and qualitative.
- **No amplitudes.** There is no transmission loss, attenuation (Q), multiples or converted waves. Ray counts are not amplitudes, and processing has already compensated for geometrical spreading, so these maps should not be used to rescale seismic amplitudes. They tell you where angle information exists and where it does not.
- **Receivers are modelled** unless you supply receiver geometry (see above).
- **Local grid maths.** The cube is treated in its own inline/crossline grid; survey rotation does not affect the illumination itself.
- **HDF5 input** is less exercised than SEG-Y. If an export does not load, use `--h5-dataset` and `--h5-order`, or write the cube as SEG-Y.

## Repository layout

```
quick_illumination.py       the engine: ray tracing, maps, diagnosis (command line)
illumination_app.py         local web app wrapping the engine
examples/make_demo_model.py synthetic cube, horizon and wells for trying it out
docs/images/                figures used in this README
```
