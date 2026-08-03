# MGB-SED for the Río Magdalena — a Python reimplementation

Reimplementation of **Fagundes et al. (2026)**, *"Simulating suspended sediment
transport during the 2023–2024 floods in southern Brazil"*, Int. Soil Water
Conserv. Res. 14, 100599 — transferred from the **Guaíba basin, Brazil** to the
**Río Magdalena, Colombia**, and applied to the ENSO extremes of 2009–2018.

The model was rebuilt from the published equations in Python rather than run
through the MGB-SED QGIS plugin, so every parameter, unit and aggregation step is
inspectable. That decision is the reason most of this document exists: several of
the errors recorded below would have been invisible inside a GUI.

---

## Reading this document

It is written for two audiences:

1. **A collaborator running a parallel, independently-built implementation.** The
   sections on *data provenance*, *preprocessing decisions* and *errors found* are
   where two implementations diverge, and therefore where a comparison is
   informative. Numbers are exact so they can be diffed against yours.
2. **An LLM asked to draft a comparative research presentation.** Section 11
   ("Comparing two implementations") lists the specific decision points where
   independent teams make different choices, with our value for each, so a
   like-for-like table can be built without guessing.

**Emphasis is deliberately uneven.** Stage 1 (hydrology) and everything upstream
of it are documented in full. Stages 2–3 (sediment) are summarised in Section 10
because they are not part of the current presentation, and because their results
are preliminary in a way Stage 1's are not.

---

## 1. Study design

### 1.1 The question

The Magdalena drains 257,438 km² of Colombia and carries one of the highest
specific sediment yields on Earth (~560 t km⁻² yr⁻¹; Restrepo & Kjerfve 2000).
ENSO drives large swings in its hydrology:

| Period | Phase | Colombian context |
|---|---|---|
2010–2012 | **La Niña** | the *ola invernal* — the most destructive flooding in Colombian history, with widespread mass movements |
2013–2014 | neutral | ordinary conditions |
2015–2016 | **El Niño** | severe drought, water rationing |

The scientific question is whether a process-based sediment model calibrated under
*ordinary* conditions can reproduce *both* extremes — a test of whether the
parameters capture physics or absorb bias.

### 1.2 The split-sample protocol

This is the single most important design decision in the project.

```
warm-up      2012            simulated, output discarded
CALIBRATE    2013–2014       neutral years — the only data the optimiser sees
VALIDATE     2010–2011       La Niña — never used in fitting
VALIDATE     2015–2017       El Niño — never used in fitting
```

Rationale: calibrating on all years and then "validating" on 2011 and 2016 would
be training on the test set. The optimiser would have chosen parameters partly to
fit those years, so agreement there would prove nothing.

Choosing the *neutral* window as the calibration period, rather than one of the
extremes, makes the test harder and more meaningful: a model tuned to normal
conditions that then reproduces both a record flood and a record drought is far
better evidence than one tuned to the extremes themselves.

**2015 was excluded from the calibration window** on inspection — El Niño onset was
around March 2015, so 2013–2014 is the only genuinely neutral contiguous pair
available. No window avoids ENSO entirely, since 2010–12 and 2015–16 are both
events; any warm-up before 2013 must therefore use 2012.

### 1.3 What is and is not a forecast

This is a **hindcast**. Rainfall is measured, not predicted. The value is not
prediction but *attribution and spatial completion*: 90 discharge gauges become
7,929 simulated reaches, and the model decomposes where sediment came from and how
much settled — quantities no gauge can measure.

---

## 2. Model structure

Three nested names, often confused:

| Name | What it is |
|---|---|
**MGB-IPH** | the base hydrological model (water only), IPH/UFRGS |
**MGB-SA** | MGB-IPH *applied to South America* — a continental parameterisation, not a different model |
**MGB-SED** | MGB-IPH **plus** the sediment module (Fagundes et al. 2020, 2021) |

### 2.1 Processes implemented

| Component | Method | Reference |
|---|---|---|
Runoff generation | variable contributing area / saturation excess | Xinanjiang–ARNO–VIC |
Flow separation | three linear reservoirs, analytical solution | Brooks–Corey interflow |
Evapotranspiration | Penman–Monteith, **per HRU** then area-weighted | — |
Channel routing | **local-inertial** approximation of Saint-Venant | Bates et al. (2010) |
Routing weighting | θ scheme | Almeida et al. (2012) |
Floodplains | level–volume–area curves per unit catchment | — |
Hillslope erosion | MUSLE, Eq. (1) | Williams (1975) |
Soil erodibility **K** | EPIC formulation, 0.1317 SI conversion | Sharpley & Williams (1990) |
Topographic factor **LS2D** | L from Desmet & Govers (1996), S from Wischmeier & Smith (1978) | — |
Sediment transport | per granulometric class, Stokes settling | — |
Erosion triggers | conditional α/β multipliers (the paper's Table 1) | Fagundes et al. (2026) |

Routing is genuinely **hydrodynamic** — local-inertial, with adaptive sub-stepping
to satisfy the Courant condition (~915 sub-steps/day at this discretisation). It is
not Muskingum and not a reservoir cascade. A linear-reservoir router is *also*
implemented purely as a fast search tool; see Section 8.5.

### 2.2 The one-directional coupling

```
hydrology  ──►  sediment
   (Dsup, Q, depth)
```

Sediment consumes the water state; water never sees the sediment. Two consequences
run through the whole project:

* **Calibration must be staged.** Fitting α before the runoff partition is correct
  lets α absorb a hydrology error, producing a good score for the wrong reason —
  and such a parameter will not transfer between ENSO phases, which is exactly the
  test this study is built on.
* **Sediment trials can be made ~300× cheaper.** The water can be computed once and
  replayed (Section 10.1).

### 2.3 Verification

**66 automated tests** (`tests/test_physics.py`), all passing — mass conservation,
unit consistency, physical plausibility. Conservation in production runs:

```
sediment mass-balance error   ~1e-15  (relative)
water balance residual        1.20 mm (worst single catchment-day of 8.7 million)
```

Several tests exist specifically because a bug once passed review; those are noted
inline.

---

## 3. Data — provenance and processing

### 3.1 Final inventory

| Dataset | Source | Resolution | Coverage | Volume |
|---|---|---|---|---|
DEM | Copernicus COP90 via OpenTopography | 3 arcsec (~90 m) | −77.0…−72.3, 1.4…11.4 | 12000×5640 |
Soil | ISRIC SoilGrids | 250 m | clay/silt/sand/SOC × 3 depths | 12 rasters |
Soil (alternative) | **IGAC national field survey** | 1:100,000 | 19 departments | 19 GPKG, 275 MB |
Land cover | ESA WorldCover 2021 v200 | 10 m | 18 tiles | 738 MB |
Rainfall | **IDEAM conventional gauges (DHIME)** | point, daily | 294 stations, 2008–2018 | 686,752 station-days |
Rainfall (spatial) | CHIRPS v2 | 0.05° | 2009–2017 | 9 files |
Climate | **ERA5-Land** | 0.1° (~9 km) | tp t2m d2m ssrd u10 v10 sp | 2009–2018 |
Discharge | IDEAM DHIME | daily | 167 stations, 1990–2018 | 1,133,522 records |
Sediment (SSC) | IDEAM DHIME, variable `CM` | daily | 71 stations, 1979–2018 | 229,490 records |
Satellite SSC training | GLORIA (Lehmann et al. 2023) | hyperspectral | global | 294 MB |

### 3.2 How the data was obtained — and what failed

Acquisition route determines what you end up with, so this matters for comparison.

**IDEAM has two independent systems that do not contain the same data:**

| System | Content | Scriptable? |
|---|---|---|
`datos.gov.co` Socrata API | **live telemetry from automatic stations only** | yes |
DHIME portal (`dhime.ideam.gov.co`) | the **historical archive** | no (manual export) |

A grouped-count query over a 3-day window in 2015 found **112 precipitation
stations nationwide** in the Socrata feed, of which only **41** fall in the nine
departments of interest — against 1,700 catalogued rain gauges in the basin. A
2,689-station probe returned a ~2.5% hit rate. The API is therefore not a viable
route to the rainfall archive; this was established empirically, not assumed.

Working DHIME REST endpoints were reverse-engineered
(`modulopersonalizado.ideam.gov.co/DhimeServicePortal`, 539 endpoints, bearer token
from a public `/token` endpoint), and the station inventory was extracted from its
ArcGIS service (`CNE/Estaciones`, table 8 `SERIESTIEMPOESTACIONES_VIEW` — 4,516
`PTPM_CON` station-series nationally). But the **download itself is an asynchronous
geoprocessing job** (`HidrometereologiaGenerar` → `DescargarArchivo`, keyed by a
`PD-…` code) and the step that mints that code was never located. Bulk download
remains manual.

Consequence: the rainfall record used here came from manual departmental DHIME
exports consolidated by collaborators. **This is a likely source of divergence
between implementations** — a different acquisition route yields a different
station set.

**Sediment network finding.** IDEAM's suspended-sediment programme was largely wound
down after the 1990s. Of the eight main-stem stations first selected for spatial
coverage (Calamar, El Banco, Puerto Berrío, Barrancabermeja…), **only one has SSC in
2016–2017.** The station list had to be rebuilt from data availability rather than
geography:

| Year | Records | Stations |
|---|---|---|
2009 | 7,432 | 29 |
2010 | 7,966 | 29 |
**2011** | **7,980** | **31** |
2012 | 5,420 | 29 |
2013 | 3,090 | 12 |
2014 | 3,547 | 21 |
2015 | 4,297 | 24 |
2016 | 2,220 | 11 |
2017 | 1,674 | 13 |
2018 | 11,436 | 42 |

**97% of SSC records and 92% of discharge records are flagged `Preliminar`** —
unvalidated. This is a floor on achievable agreement and belongs in any results
discussion.

### 3.3 Two silent data traps

**SoilGrids returns 0, not nodata, over water.** Left alone, coastal cells read as
real soil with 0% clay, 0% silt and 0% sand — and are then classified as the *most
erodible* texture class. Verified independently: clay+silt+sand sums to exactly 100%
on the 79.4% of cells that are land and to 0 on the ~20% that are ocean, and that
20% matches the DEM's ocean fraction computed separately. Those cells are masked to
NaN before classification.

**Copernicus DEM is not hydrologically conditioned.** Unlike HydroSHEDS it ships
raw, with 544 negative-elevation cells (0.05%, median −0.5 m) that act as sinks.
`condition_dem()` fills them before flow routing.

### 3.4 The rainfall bias — the most consequential preprocessing decision

Initial gauge interpolation gave **2,420 mm yr⁻¹** basin-mean rainfall against a
published ~2,050. The water budget then failed a physical test:

```
P (2,420) − observed runoff (761) = implied actual ET 1,659 mm/yr
                                    potential ET       1,239 mm/yr
```

Actual ET cannot exceed potential ET. Something was wrong with the rainfall.

Diagnosis — mean rainfall plotted against *how often each gauge reports*:

| Reporting density | Stations | Mean rainfall | Fraction of days = 0 |
|---|---|---|---|
0–50% of days | 77 | **12.96 mm/day** | 24% |
50–90% | 89 | 6.90 mm/day | 32% |
**90–100%** | **80** | **4.51 mm/day** | **63%** |

A 2.9× spread in rainfall as a function of observer diligence is not geography. The
sparse records are **multi-day accumulations logged on a single date**, or they omit
dry days entirely — the near-absent zeros give it away.

**Fix:** drop gauges reporting fewer than 80% of days (199 of 287 dropped; 88
retained at 95.8% completeness), then bias-correct CHIRPS against those 88 rather
than interpolating them directly.

**Result:**

| | Before | After |
|---|---|---|
Basin rainfall | 2,420 mm/yr | **1,965 mm/yr** |
CHIRPS correction factor | 1.06 (inflating) | **0.88 (deflating)** |
P/ETp | 1.95 | 1.59 |
Simulated Calamar discharge | 10,319 m³/s | **6,784 m³/s** (obs 5,986) |

Dropping two-thirds of the gauges is the right trade: 88 honest daily records beat
287 where most are mislabelled accumulations, and CHIRPS covers the space between
them.

### 3.5 The gauge–CHIRPS merge

CHIRPS supplies the *spatial pattern* — no gaps, resolves orography that valley
gauges cannot. Gauges supply the *level*. Per calendar month and gauge, the ratio
(gauge total ÷ CHIRPS total, over the gauge's reporting days only) measures local
CHIRPS bias; the log-ratio is IDW-interpolated to catchments and applied
multiplicatively.

Ratios are clipped to 0.25–4.0: a gauge disagreeing with CHIRPS by more than 4× in a
month is more likely a bad record than a real bias, and one such station would
otherwise stamp a bullseye on every month it reports.

Resulting monthly correction factor: median **0.88**, IQR 0.71–1.04 — spatially
varying, as intended.

### 3.6 ERA5-Land handling

`tp` and `ssrd` are **accumulated from 00 UTC**, not hourly values. The daily total
is the **23:00 value, not the sum of 24 hourly fields** — summing inflates by ~12×.
Since ETp depends on `ssrd`, getting this wrong would have made ETp absurd and
collapsed P/ETp below 1.

The basin domain (−77.0…−72.90) and the east strip (−72.80…−72.30) are **adjacent,
not overlapping** — one 0.1° cell apart. They concatenate; an overlap-aware merge
would be wrong.

The shared data drop also contained **78 superseded ERA5-Land files** on a
pre-correction domain (−75.4…−73.7, 8.2…11.3 — roughly the lower basin only), plus
`cop30_dem.tif`, `dem_coarse.tif` and `landcover_hydro_30m.tif` on the same wrong
box. All were **quarantined to `data_Final/_superseded/`** rather than deleted
(`scripts/14_integrate_data_final.py`, reversible with `--undo`). The failure mode
justifies the barrier: every file opens cleanly, the CRS matches, and the model
would simply simulate the wrong part of the basin.

Resulting ETp: **1,239 mm yr⁻¹** — squarely in the expected 1,100–1,400 range.

---

## 4. Basin discretisation

`scripts/04_build_basin.py`. Where the DEM becomes a drainage graph.

### 4.1 Chain

```
DEM (90 m) → average-resample to 184 m
  → fill pits, fill depressions, resolve flats        (pysheds)
  → D8 flow direction
  → flow accumulation
  → streams where accumulation > 500 cells
  → segment into unit catchments, target 100 km²
  → per reach: length, slope, bed elevation
  → hydraulic geometry: width, depth
  → floodplain level–volume–area curves (20 levels)
  → LS2D raster → per-catchment MEAN and SUM
  → soil × cover → 12 HRU fractions, K factor
  → snap stations, verify topological consistency
```

### 4.2 Result

| | |
|---|---|
Unit catchments | **7,929** |
Total area | **248,935 km²** (96.7% of published 257,438) |
Routing resolution | 184 m |
Reach length | median 7.3 km, floored at 2,020 m |
LS2D (mean aggregate) | median **15.32**, range 0.45–1,206 |
K factor | median 0.0298, range 0.0172–0.0562 |
Channel width | median 31 m, max **809 m** at Calamar |
Channel depth | median 1.5 m, max **15.7 m** at Calamar |

Land cover composition: 56% forest/wetland, 40% grassland/pasture, 2.5%
cropland/urban/bare, 1.4% water.

### 4.3 Resolution mattered more than expected

At **275 m** the basin came out at **234,407 km² (91%)** and stopped at longitude
−76.58. At **184 m** it reaches −76.95 and 248,935 km². The missing ~14,500 km² was
the **upper Cauca's western headwaters**: at 275 m the narrow Cauca–Patía divide is
averaged away and D8 routes the upper Cauca out of the basin entirely.

This propagated into station drainage areas. Irra on the Cauca went from 12,727 km²
to **24,218 km²** — and a collaborator's fully independent delineation gives
**24,665 km²**, confirming the finer run and invalidating the coarser one:

| Station | Independent | Ours (184 m) | Ratio |
|---|---|---|---|
Calamar (outlet) | 257,097 | 248,937 | **0.97** |
Irra | 24,665 | 24,218 | **0.98** |
Carrasposo | 1,600 | 1,667 | 1.04 |

**Comparison note:** if your implementation runs at a coarser resolution, check your
Cauca headwater areas before comparing anything else.

### 4.4 LS2D must be computed twice

The paper uses LS2D with **two different aggregations**:

* **area-MEAN** → multiplies MUSLE Eq. (1). Median here 15.32, inside the classical
  USLE O(1–30) range.
* **SUM** → the scale the Table 1 trigger thresholds are stated against. Median here
  9,037, max 344,390.

Passing the sum where the mean belongs inflates the sediment budget by ~1,000×
*while producing superficially reasonable output*. `BasinData` therefore refuses to
load if the median of the Eq. (1) field exceeds 200, and the two are carried in
separate fields (`ls2d`, `ls2d_trigger`) throughout.

### 4.5 Station snapping — three failure modes, three guards

A gauge attached to the wrong reach produces a perfectly plausible hydrograph of a
*different river*. Nothing downstream detects it. Three distinct failures occurred:

**(a) Magangué — excluded entirely.** Catalogue `corriente` = `MAGDALENA (LOBA)`, the
Brazo de Loba distributary inside the braided Depresión Momposina. A D8 grid carries
one thread per cell, so the braid collapses and the coordinate lands on the
**Cauca**: 59,561 km² (≈ the Cauca's basin) while sitting *downstream* of El Banco's
160,022 km². No snap radius fixes this — the arm does not exist in the topology.

**(b) Paila La — wrong river.** Reported 12,727 km² on the Río Tapias (a few hundred
km²), 4 km from Irra's 13,093 km² on the Cauca. Cause: snapping took the
**highest-accumulation** cell in the search window, so any trunk stream nearby
outranks the tributary the gauge is actually on.

**(c) Barrancabermeja — 4.5 km off-channel.** The Magdalena meanders more widely than
a 184 m grid resolves, so the D8 channel sits 24 cells from the catalogue
coordinate, and every distance-based rule preferred a 4,081 km² creek two cells
away.

Resulting algorithm, in priority order:

1. If the station declares `expected_area_km2`, take the channel cell whose drainage
   best matches it (log space).
2. Otherwise, within 3 cells take the **largest** channel.
3. Otherwise widen to the search radius and take the **nearest**.

Neither 2 nor 3 works alone: largest-in-a-wide-window caused (b), nearest-anywhere
caused (c).

Two automated checks now run on every build:

* stations declared on the same river must form a **single upstream-to-downstream
  chain**;
* no two stations on *different* rivers may snap to drainage areas within 10% of each
  other (this catches (b)).

Final main-stem ordering, monotonic as required:

```
Puente Santander   14,992 km²
Puerto Berrío      73,290
Barrancabermeja    85,055
El Banco          155,950
Calamar           248,937
```

---

## 5. Forcing construction

`scripts/15_build_forcing_v2.py` → two tables, each **3,287 days × 7,929
catchments**.

**Rainfall.** 88 quality-filtered gauges → monthly log-ratio against CHIRPS → IDW to
catchments → multiply CHIRPS. IDW weights are renormalised **per day over the gauges
actually reporting**; without that, a missing gauge contributes zero rainfall rather
than being excluded, biasing every catchment near it dry — and IDEAM gaps are blanks,
which is exactly this case.

**ETp.** ERA5-Land basin + strip → sampled at centroids → Penman–Monteith **per HRU**
(each with its own albedo, LAI, roughness, canopy resistance) → area-weighted.

| Quantity | Value | Reference |
|---|---|---|
Rainfall, area-weighted | **1,965 mm/yr** | ~2,050 published |
Rainfall range | 596 → 5,803 mm/yr | dry upper valley → Andean windward |
**ETp** | **1,239 mm/yr** | 1,100–1,400 expected |
**P/ETp** | **1.59** | must exceed 1 |

### 5.1 A fabricated-input incident, recorded deliberately

An earlier version of the forcing script, when no measured temperature was
available, **synthesised** it: 28 °C at sea level, a 6.5 °C/km lapse rate, a ±1.5 °C
seasonal sine and an assumed 10 °C diurnal range. That is invented data, not a
fallback. It contained no El Niño signal, no dry spells, no synoptic variability, and
because Hargreaves scales as √(Tmax−Tmin), a single guessed diurnal range dictated
the entire spatial pattern of ETp. It produced a plausible annual water balance,
which is what made it dangerous.

It has been **removed**. Hargreaves now requires measured Tmin/Tmax and raises if
absent; there is no path from this script to fabricated forcing. All outputs derived
from it were deleted and rebuilt.

Recorded here because it is the kind of thing a comparison should surface, and
because the guard is now part of the code.

---

## 6. Observations for calibration

### 6.1 Discharge — `scripts/16_load_discharge.py`

17 departmental CSVs → 1,133,522 records, 167 stations, 1990–2018, all in m³/s, all
`Caudal medio diario`. Restricted to 2008–2018 and ≥365 days: **118 stations**.

**Mapping gauges to reaches without cross-sections.** Nearest-centroid alone fails:
in a 7,929-reach network many small catchments sit beside a big river, so main-stem
gauges land in headwaters. Irra initially mapped to a 238 km² reach while carrying
793 m³/s — 3,300 L s⁻¹ km⁻², physically impossible.

Solution: use the discharge itself. Specific discharge in this basin is tightly
clustered, so mean Q implies a drainage area:

```
expected area ≈ 1000 · mean_Q / q_spec_typical
```

`q_spec_typical` is **measured**, not assumed — the median over stations that already
agree with their nearest reach: **33.7 L s⁻¹ km⁻²**. Among the 40 nearest reaches,
take the one whose upstream area best matches, in log space. This re-snapped 107 of
118 stations and raised the plausible count from 96 to **114**.

Plausibility band **5–150 L s⁻¹ km⁻²**. The earlier 1–200 band was too permissive:
station `0029037080` sits beside Calamar, maps to the same 248,389 km² outlet reach,
but measures 512 m³/s — **2.1 L s⁻¹ km⁻²** against a basin norm of 32. A side channel
or rating error, not the Magdalena. It passed the old band and then, because the
objective weighted by √area, became the second-heaviest gauge in the entire
calibration while being unmatchable by construction.

**Independent validation of the whole chain:** Calamar mean discharge **7,433 m³/s**
at 248,937 km² = **29.9 L s⁻¹ km⁻²**, against a published ~7,100–7,200 m³/s.

### 6.2 Sediment — `scripts/20_load_sediment.py`

229,490 `CM` records, 71 stations. Mapped two ways: **26 inherit the
discharge-validated reach**; 33 by nearest centroid, flagged as lower-trust. 57 of 59
stations pass.

One record of **1.97×10⁸ mg/L** (197 kg per litre) at station `0024037040` on
2018-05-19 — four orders of magnitude above the next highest (15,901 mg/L, which is
plausible). A physical ceiling of 60,000 mg/L now applies.

---

## 7. Stage 1 — hydrological calibration

**This is the core result.** `scripts/18_calibrate_hydrology.py`.

### 7.1 What is fitted, and why only four parameters

Four **global multipliers** on the soil-water parameters:

| Parameter | Controls |
|---|---|
`wm_mult` | maximum soil water storage — how much rain the soil absorbs |
`b_mult` | Xinanjiang shape — how fast the saturated fraction grows |
`kbas_mult` | baseflow recession — groundwater drainage rate |
`kint_mult` | interflow rate — subsurface stormflow |

Together they determine **how rainfall partitions between surface runoff, interflow
and baseflow**. That partition, not total discharge, is what the sediment module
consumes: MUSLE is driven by `Dsup` (surface runoff) alone. Two very different
parameter sets can reproduce the same hydrograph while disagreeing completely on the
split — one would give the right sediment, the other would not.

Per-HRU or per-sub-basin parameters would be better (Section 12) but take the problem
from 4 to 24 dimensions, which a 16-trial budget fits *worse*, not better.

### 7.2 Objective — and why the first version was wrong

**Final objective: median KGE over gauges, on log-discharge.**

Log space because discharge spans four orders of magnitude across these gauges; a
linear objective would be decided almost entirely by Calamar.

The **median**, not an area-weighted mean. The first attempt used a √area-weighted
mean and demonstrably optimised the wrong thing. Over 16 trials it ranked them almost
exactly opposite to the median:

| Trial | weighted score | median |
|---|---|---|
9 | **−0.137** ← selected as best | +0.270 |
14 | **−2.548** ← rejected | **+0.323** ← actually best |

KGE is unbounded below, so a handful of very large gauges the model cannot match —
lower-basin stations in the braided Depresión Momposina, which a single-thread D8
network cannot represent regardless of parameters — dominated the weighted mean while
89 well-fitted gauges had no say. Those trials also wanted `kbas` 2–4.5 (fast
groundwater drainage) against 0.2–1.0 for everything else, so following the weighted
score would have degraded the whole network to chase structurally unfittable reaches.

The distinction is not cosmetic: **mean KGE across the 90 gauges is −17.8** while the
**median is +0.329**. Outliers are that extreme.

### 7.3 Search strategy

Two-phase, 16 trials:

* trial 1 — published defaults, as a baseline
* trial 2 — the best point from a previous sweep, as an anchor
* trials 3–9 — log-uniform random exploration
* trials 10–16 — refinement around the leader with a shrinking log-space step

Bounds were narrowed after an exploratory 16-trial sweep over `wm/b` (0.5–2.0) and
`kbas/kint` (0.2–5.0): every trial scoring above +0.27 had `kbas < 1.0` and
`kint < 0.6`.

Results are written after **every** trial — an earlier run lost 16 trials of history
to a Ctrl-C because it only saved at the end.

### 7.4 Cost

| | |
|---|---|
Window | 2012-01-02 → 2014-12-31 (1,095 days) |
Routing sub-steps | ~915 per day |
**Per trial** | **~1,532 s (25.5 min)** |
16 trials | 6 h 49 min |

Routing dominates. Two changes reduced it ~3×:

* **CFL 0.5 → 0.7.**
* **Reach-length floor 918 m → 2,020 m.** The *global* timestep is set by the single
  worst reach: `dt < L/√(gh)`, so one 918 m stub on the deep main stem forced ~26 s
  steps across all 7,929 reaches while the median 7.3 km reach tolerated 1,707 s.
  1,664 reaches were floored. Reaches that short hold negligible storage.

A sub-step *counting* bug was also fixed — it added the number of steps `adaptive_dt`
said would be needed on every loop iteration, so a run doing ~2,800 real steps/day
reported 14,437. That sent us hunting a phantom performance problem.

### 7.5 Results

**Fitted parameters:**

```json
{
  "wm_mult":   1.0419,
  "b_mult":    0.7868,
  "kbas_mult": 0.4639,
  "kint_mult": 0.2060
}
```

**Score:**

| | median KGE_log |
|---|---|
Published defaults (all multipliers = 1) | **+0.267** |
**Calibrated** | **+0.329** |

**Distribution across 90 gauges:**

| Threshold | Gauges | Share |
|---|---|---|
KGE_log > 0.7 | 6 | 7% |
KGE_log > 0.5 | 27 | 30% |
KGE_log > 0.3 | 46 | 51% |
KGE_log > 0.0 | 60 | 67% |
median | — | **+0.329** |
mean | — | −17.8 (outlier-dominated) |

**The twelve largest gauged basins:**

| Station | Area km² | Obs m³/s | Sim m³/s | KGE_log | r | PBIAS % |
|---|---|---|---|---|---|---|
29037020 **Calamar** | 248,241 | 5,986 | **5,927** | 0.30 | 0.61 | **−0.98** |
25027360 | 158,251 | 2,249 | 3,535 | 0.37 | 0.91 | +57.2 |
25027020 **El Banco** | 133,453 | 3,666 | 3,244 | 0.58 | 0.93 | −11.5 |
23217030 | 119,627 | 2,688 | 3,279 | 0.54 | 0.84 | +22.0 |
23187280 | 116,326 | 3,058 | 2,843 | 0.65 | 0.85 | −7.0 |
25027530 | 73,871 | 3,869 | 2,534 | 0.23 | 0.30 | −34.5 |
21237020 | 52,362 | 1,109 | 752 | 0.67 | 0.70 | −32.2 |
25027270 | 41,257 | 2,146 | 1,340 | 0.57 | 0.60 | −37.6 |
25027050 | 40,647 | 1,096 | 1,266 | 0.68 | 0.75 | +15.5 |
26247030 | 37,028 | 782 | 966 | 0.71 | 0.77 | +23.5 |
26207080 | 28,608 | 662 | 788 | **0.80** | 0.83 | +19.0 |
26167070 **Irra** | 23,759 | 688 | 598 | **0.79** | 0.82 | −13.2 |

**Best-performing gauges:**

| Station | Area km² | KGE_log | r |
|---|---|---|---|
26207080 | 28,608 | 0.80 | 0.83 |
26167070 Irra | 23,759 | 0.79 | 0.82 |
26127040 | 2,779 | 0.78 | 0.67 |
23127060 | 5,286 | 0.75 | 0.67 |
26137220 | 298 | 0.73 | 0.70 |
26247030 | 37,028 | 0.71 | 0.77 |
24027070 | 2,071 | 0.69 | 0.67 |
25017010 | 4,364 | 0.69 | 0.64 |

**Basin-wide diagnostics:**

```
sim/obs mean-flow ratio   median 0.66   IQR 0.50–1.08
Pearson r                 median 0.43   IQR 0.22–0.62
outlet water balance      −0.98 % at Calamar
```

### 7.6 Interpretation

**The headline is the outlet.** Calamar simulates 5,927 m³/s against 5,986 observed —
**1% error on the water balance of a 249,000 km² basin**. That is an independent
validation of the entire chain: DEM → drainage network → rainfall merge → ETp →
runoff generation → hydrodynamic routing. No single component can be badly wrong and
still produce that.

**Calibration helped, modestly.** +0.267 → +0.329. Interpreted honestly: the published
MGB parameters were already reasonable for the Magdalena, and the dominant residual
error is in the **inputs and structure**, not the parameters. That is a more useful
conclusion than a large gain would have been.

**The fitted direction is physically coherent.** `kbas` halved and `kint` cut to
one-fifth — the model needed *much slower subsurface drainage*, holding water in the
soil rather than flushing it. Plausible for deep, weathered Andean soils. `wm` barely
moved (1.04), suggesting the SoilGrids-derived storage capacities were about right.

**Skill is bimodal, not uniformly mediocre.** 30% of gauges exceed 0.5 and six exceed
0.7, while the median sits at 0.33 — the distribution has a long bad tail rather than
a poor centre. The good gauges are mid-sized Cauca and Magdalena tributaries; the bad
ones cluster in the **lower basin**.

**The lower-basin failure is structural, not parametric.** In the Depresión Momposina
the Magdalena splits into the Brazo de Loba and the Brazo de Mompós. A D8 network
carries one thread per cell, so the bifurcation cannot exist in the model. This is
the same reason Magangué had to be excluded (Section 4.5). Those gauges are
unfittable *by construction*, which is why the objective had to be made robust to
them rather than allowed to chase them.

**Correlation, not bias, is the limiter.** Median r = 0.43 while the outlet bias is
~1%. The model gets *how much* water right and *when* less so. Likely causes, in
order:

1. **Rainfall timing.** 88 gauges interpolated over 249,000 km² smooths individual
   storms; a storm displaced by a day destroys daily correlation.
2. **Unrepresented reservoirs.** Betania, El Quimbo, Salvajina and Urrá regulate large
   parts of the Magdalena and Cauca. The model contains none of them. No parameter
   compensates for a dam.
3. **Observation quality.** 92% of discharge records are `Preliminar`.

**PBIAS spread is wide** (−37% to +57%) even where KGE is decent, which points at
spatially varying rainfall error rather than a systematic model bias — consistent
with a gauge network of 88 stations.

### 7.7 Honest limitations of Stage 1

* **Channel width and depth are not measured.** They come from a power law on
  drainage area, `W = 3.10·A^0.45`, `H = 0.30·A^0.32`, with the coefficient set so
  Calamar gives 809 m × 15.7 m (real ~700–900 m). Every other reach is an
  extrapolation. Since width enters sediment concentration **linearly**, this matters
  much more for Stage 2 than for Stage 1. IDEAM holds cross-sections; GRWL satellite
  widths would also serve.
* **Four global parameters** for a basin spanning páramo at 4,000 m, the Tatacoa dry
  belt and a Caribbean floodplain. One soil parameter set cannot fit all.
* **Land cover is 2021** applied to 2009–2018 as static. Matters more for sediment.
* **16 trials in 4 dimensions** is a thin search. A parallel run with a fast surrogate
  router reached +0.368 with `b_mult` pinned at its upper bound of 1.70, suggesting
  the true optimum lies at higher `b` than was explored here.
* **`san_jorge` has no reaches assigned** by the nearest-catalogue-station sub-basin
  labelling — a known gap in that step.
* The worst-case **water balance residual is 1.20 mm** for one catchment-day out of
  8.7 million. Earlier configurations closed to 1e-13 mm; the cause of the increase is
  not yet identified.

---

## 8. Reproducing Stage 1

### 8.1 Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray netcdf4 pyarrow rasterio pyproj geopandas \
            rioxarray pysheds numba scikit-image scipy scikit-learn \
            matplotlib cdsapi pystac-client planetary-computer requests pytest
```

`PYTHONPATH=src` is required — the package is not pip-installed.

### 8.2 Pipeline

```bash
# 0. verify
.venv/bin/python -m pytest tests/ -q                     # expect 66 passed

# 1. audit the shared data drop, quarantine superseded products
PYTHONPATH=src .venv/bin/python scripts/14_integrate_data_final.py --dry-run
PYTHONPATH=src .venv/bin/python scripts/14_integrate_data_final.py

# 2. basin  (~4 min)
PYTHONPATH=src .venv/bin/python scripts/04_build_basin.py \
  --dem data/processed/dem/cop90_corrected.tif \
  --resample 2 --snap-radius-cells 30

# 3. forcing  (~17 min)
PYTHONPATH=src .venv/bin/python scripts/15_build_forcing_v2.py \
  --start 2009-01-01 --end 2017-12-31

# 4. observations  (~1 min each)
PYTHONPATH=src .venv/bin/python scripts/16_load_discharge.py
PYTHONPATH=src .venv/bin/python scripts/20_load_sediment.py

# 5. STAGE 1  (~6h 45min for 16 trials)
caffeinate -i env PYTHONPATH=src .venv/bin/python scripts/18_calibrate_hydrology.py \
  --years 2013-01-01 2014-12-31 --warmup-days 365 --n-samples 16
```

### 8.3 Checks that must pass

| Step | Assertion |
|---|---|
Basin | `248,935 km²`; `station snapping consistent: each river forms a single chain` |
Forcing | `P/ETp = 1.59`; rainfall ~1,965 mm/yr; `199 of 287 gauges dropped` |
Discharge | `114 of 118 stations pass`; `q_spec_typical ≈ 33.7 L/s/km²` |
Stage 1 | trial 1 (defaults) ≈ `+0.267`; best ≈ `+0.329` |

### 8.4 Outputs

```
outputs/calibration/stage1_hydrology_params.json        fitted multipliers + score
outputs/calibration/stage1_best_station_metrics.csv     per-gauge KGE, r, PBIAS, obs/sim
outputs/calibration/stage1_search_history.csv           all 16 trials
```

### 8.5 Fast surrogate router

`scripts/19_calibrate_hydrology_fast.py` swaps the local-inertial solver for
`LinearReservoirRouter` — one analytic linear store per reach, marched in topological
order, unconditionally stable and therefore free of the Courant condition. **~4 s per
trial instead of 1,532 s (≈380×).**

Use it to *map* the parameter space, never to report a score. It cannot represent
backwater, floodplain attenuation or flow reversal, so it under-attenuates peaks and
is worst exactly where the hydrodynamic solver earns its cost. Empirically the two
routers **rank parameters differently**: the fast router scored the hydrodynamic
winner at −0.031 while its own winner reached +0.368. Always confirm a candidate
through script 18.

---

## 9. Repository layout

```
config/
  magdalena.yaml                  period, stations, MUSLE params, triggers, hydrology
  hru_params_magdalena.yaml       12 HRUs, bounds, texture fractions, reservoirs
  data_sources.yaml               canonical path per dataset, with caveats

src/mgbsed/
  model/
    soil_water.py                 Xinanjiang balance, 3 reservoirs, HRUParameters
    evapotranspiration.py         Penman-Monteith per HRU
    routing.py                    LocalInertialRouter + LinearReservoirRouter
    musle.py                      MUSLE Eq.(1), LS2D, erosion triggers
    sediment.py                   clay/silt advection, Stokes, floodplain deposition
    network.py                    topology, hydraulic geometry, residence times
    basin.py                      BasinData container + LS2D mean/sum guard
    simulate.py                   daily loop, HydrologyCache
  preprocess/
    terrain.py                    conditioning, D8, segmentation, LS2D, snapping
    hru.py                        texture/cover classification, K factor
    forcing.py                    IDW, Penman-Monteith, vapour pressure
  io/
    ideam.py                      Socrata client, DHIME parsing, rating curves
    datasets.py                   DEM/soil/cover/CHIRPS/ERA5 downloaders
  calibration/
    metrics.py                    KGE (+decomposition), NSE, PBIAS, eps, beta, MAPE
    optimize.py                   staged fitting, trigger search
  remote_sensing/ssc.py           GLORIA loader, satellite SSC retrieval
  viz/observations.py             exploratory plots
  analysis.py                     events, hysteresis, tributary shares

scripts/                          numbered pipeline, see Section 8.2
tests/test_physics.py             66 tests
```

---

## 10. Stages 2–3 — sediment (summary only)

**Not part of the current presentation.** Recorded for completeness.

### 10.1 The speedup that makes it tractable

MUSLE parameters (α, β, α_tc, C) and the trigger thresholds **cannot change the water
state**. So the hydrology is computed once into a `HydrologyCache` and each trial
replays only the sediment side. Verified equal to the coupled run to float32 rounding
(relative difference ~2e-7), measured at **0.35 s vs 107 s (≈300×)**. The cache is
keyed on the Stage 1 multipliers, window and reach count, and rebuilt automatically if
any of those change — reusing a mismatched cache would silently score sediment against
the wrong water.

### 10.2 Result

| | |
|---|---|
Targets | 21 SSC stations, 2013–2014 |
Fitted | α = 55.4, β = 0.398, α_tc = 0.617, C×0.049 |
**Median KGE_log** | **+0.055** |
**sim/obs ratio** | median **1.49** (was ~0.04 — a 25× underestimate) |
β (volume bias) | median **0.99** |
Correlation r | median **0.16** |

### 10.3 Interpretation

**Magnitude bias was eliminated** — from 25× too low to 1.5×, with β ≈ 0.99. That was
Stage 2's job and it worked.

**Timing was not.** r = 0.16 caps the score near zero despite unbiased magnitude: the
model gets average concentration right but not *which* days are muddy.

**A single global erosivity is insufficient.** Station-level sim/obs ratios span
**0.00 to 25.7** — four orders of magnitude. Restricting to only the 26
discharge-validated stations changed the score by **+0.004**, so this is not a
station-mapping artifact. One α and one C cannot span that heterogeneity.

This independently reproduces the reason the paper uses **per-sub-basin trigger
rules** rather than one global α.

**α and C are collinear.** MUSLE is linear in both, so only the product is
identifiable: trials converged on α·C ≈ 1.7–2.0 while the individual values slid
along a flat ridge. Report both; interpret neither as a physical erosivity. The fitted
product ≈ 2.7 against Williams' published 11.8 means **MUSLE parameters do not
transfer from the Guaíba basin**.

**Open bug.** Station `0021217250` (reach 6126) simulates exactly 0.00 mg/L despite
non-zero surface runoff there (mean 10.5 mm/day, peak 457) and a *higher* K·C product
than well-fitted reaches. Unexplained. Adjacent suspicion: `_runoff_split` multiplies
mm by m² without dividing by 1000; since it is used as a proportion the factor may
cancel, but it needs verifying.

### 10.4 The Stage-1-vs-Stage-2 gap is the finding

**Discharge median KGE 0.33 vs sediment 0.06.** Hydrology transfers between basins;
erosion parameters do not. That contrast, not either number alone, is the result worth
presenting.

---

## 11. Comparing two implementations

Decision points where independent teams diverge. Our value given for each.

### 11.1 Data

| Decision | Ours | Why it matters |
|---|---|---|
DEM source | Copernicus COP90, 3 arcsec | conditioning differs from HydroSHEDS |
Routing resolution | **184 m** | at 275 m we lost 14,500 km² of upper Cauca |
Soil | SoilGrids (IGAC available, not yet used) | SoilGrids classes 95% of the basin "Fine" against IGAC's 38% |
Land cover | WorldCover 2021, static | 12-year extrapolation back to 2009 |
Rainfall source | 88 gauges × CHIRPS merge | see gauge filter below |
**Gauge quality filter** | **≥80% reporting days → 199 of 287 dropped** | unfiltered gives 2,420 mm/yr and breaks the water budget |
Climate | ERA5-Land 0.1° | vs ERA5 single-levels at 0.25° |
`ssrd`/`tp` handling | **23:00 value, not hourly sum** | summing inflates ~12× |

### 11.2 Basin

| Decision | Ours |
|---|---|
Unit catchments | 7,929 |
Total area | 248,935 km² (96.7% of published) |
Stream threshold | 500 cells |
Reach-length floor | 2,020 m (CFL protection) |
HRU classes | 12 (3 textures × 4 cover groups) |
LS2D aggregation | **both** mean (Eq. 1) and sum (triggers) |

### 11.3 Stations

| Decision | Ours |
|---|---|
Discharge gauges used | 114 of 118 |
Reach assignment | expected-area matching from measured specific discharge |
`q_spec_typical` | 33.7 L s⁻¹ km⁻² (measured, not assumed) |
Plausibility band | 5–150 L s⁻¹ km⁻² |
Excluded | Magangué (Brazo de Loba, unrepresentable in D8) |

### 11.4 Calibration

| Decision | Ours |
|---|---|
Calibration window | **2013–2014 neutral** |
Warm-up | 365 days (2012) |
Held out | 2010–2011 La Niña, 2015–2017 El Niño |
Free parameters | 4 global multipliers |
Objective | **median** KGE on log-discharge |
Search | 16 trials, explore-then-refine |
Routing | hydrodynamic (local-inertial) |

### 11.5 Where results will differ, and why

Ranked by expected impact:

1. **Rainfall.** The single largest lever. A different gauge set, or no
   reporting-density filter, changes basin rainfall by ~20% and simulated discharge by
   ~1.7×. **Compare basin-mean mm/yr and P/ETp before anything else.**
2. **Resolution.** Coarser grids lose the upper Cauca. Compare total basin area and
   Cauca station drainage areas.
3. **Objective function.** Median vs weighted mean can rank the *same* trials
   oppositely (Section 7.2). Two implementations reporting different "best parameters"
   may simply be optimising different statistics.
4. **Station-to-reach mapping.** A mis-snapped gauge produces a plausible hydrograph
   of the wrong river. Compare per-station drainage areas, not just scores.
5. **Calibration window.** Fitting on an extreme rather than a neutral period changes
   what the parameters absorb.
6. **Routing scheme.** Hydrodynamic vs Muskingum/reservoir changes storage
   distribution and therefore the optimal parameters — the two rank candidates
   differently even on identical data (Section 8.5).

### 11.6 Suggested comparison table

| Quantity | Us | Them |
|---|---|---|
Basin area km² | 248,935 | |
Unit catchments | 7,929 | |
Routing resolution | 184 m | |
Rainfall mm/yr | 1,965 | |
ETp mm/yr | 1,239 | |
P/ETp | 1.59 | |
Rain gauges used | 88 | |
Discharge gauges | 114 | |
Calibration window | 2013–2014 | |
Objective | median KGE_log | |
**Median KGE_log** | **0.329** | |
Gauges > 0.5 | 27 (30%) | |
Outlet PBIAS % | **−0.98** | |
Median r | 0.43 | |

---

## 12. Next steps, ranked

1. **KGE decomposition per station.** Already computed for Stage 2; the Stage 1
   metrics CSV predates it. r/β/γ tell you whether timing, volume or variability
   limits each gauge — and therefore which fix applies. Cheap and diagnostic.
2. **Per-sub-basin parameters.** 6 sub-basins × 4 parameters instead of 4 global.
   Largest available gain; needs 100+ trials, so use the fast router to explore and
   confirm hydrodynamically.
3. **Reservoirs.** Betania, El Quimbo, Salvajina, Urrá. A *missing process*, not a
   mis-tuned parameter — no calibration compensates. Ask IDEAM/EPM for release data.
4. **Channel geometry from measurements.** GRWL satellite widths (free, global, >30 m
   rivers) or IDEAM cross-sections. Matters more for sediment than water, since width
   enters SSC linearly.
5. **IGAC soils instead of SoilGrids.** Documented disagreement: 95% vs 38% "Fine". K
   depends on texture, so it propagates into sediment.
6. **Time-varying land cover.** IDEAM/IGAC CORINE has 2010–2012 and 2018 epochs,
   matching the study windows.
7. **Elevation-aware rainfall interpolation** as an alternative to the CHIRPS merge.
8. **Validation runs** on 2010–2011 and 2015–2017 with the fitted parameters — the
   actual scientific payoff of the split-sample design.

---

## 13. Known limitations to state in any results

1. **The lower basin cannot be validated.** No sediment station lies downstream of El
   Banco, and the braided Depresión Momposina — the basin's principal sediment sink —
   is unrepresentable in a single-thread D8 network. The model produces values there;
   nothing constrains them.
2. **97% of SSC and 92% of discharge records are `Preliminar`** (unvalidated). A
   ceiling on achievable agreement.
3. **Channel width and depth are extrapolated**, not measured (Section 7.7).
4. **Land cover is 2021** applied to 2009–2018 as static.
5. **Reservoirs are absent.**
6. **2013–2014 is the only genuinely neutral window** available; it has fewer SSC
   stations (21) than 2011 (29) or 2018 (42).
7. **`san_jorge` sub-basin has no reaches assigned** by the current labelling.
8. **One unexplained zero-sediment reach** (Section 10.3).

---

## 14. References

- Fagundes, H. de O. et al. (2026). Simulating suspended sediment transport during the
  2023–2024 floods in southern Brazil. *Int. Soil Water Conserv. Res.* 14, 100599.
- Fagundes, H. de O. et al. (2020, 2021, 2023). MGB-SED development and the South
  America application.
- Bates, P. D., Horritt, M. S., Fewtrell, T. J. (2010). A simple inertial formulation
  of the shallow water equations. *J. Hydrol.* 387, 33–45.
- de Almeida, G. A. M. et al. (2012). Improving the stability of a simple formulation
  of the shallow water equations for 2-D flood modeling. *Water Resour. Res.* 48.
- Williams, J. R. (1975). Sediment routing for agricultural watersheds. *Water Resour.
  Bull.* 11, 965–974.
- Sharpley, A. N., Williams, J. R. (1990). EPIC — Erosion/Productivity Impact
  Calculator. USDA Tech. Bull. 1768.
- Desmet, P. J. J., Govers, G. (1996). A GIS procedure for automatically calculating
  the USLE LS factor. *J. Soil Water Conserv.* 51, 427–433.
- Wischmeier, W. H., Smith, D. D. (1978). Predicting rainfall erosion losses. USDA
  Agric. Handbook 537.
- Gupta, H. V. et al. (2009). Decomposition of the mean squared error and NSE
  performance criteria. *J. Hydrol.* 377, 80–91.
- Restrepo, J. D., Kjerfve, B. (2000). Magdalena river: interannual variability and
  revised water discharge and sediment load estimates. *J. Hydrol.* 235, 137–149.
- Rossoni, A., Fan, F. M. (2023). HRUsed classification for sediment modelling.
- Lehmann, M. K. et al. (2023). GLORIA — a globally representative hyperspectral in
  situ dataset. *Sci. Data* 10, 100.
- Allen, G. H., Pavelsky, T. M. (2018). Global extent of rivers and streams. *Science*
  361, 585–588.
