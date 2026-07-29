# MGB-SED in Python — suspended sediment transport, Río Magdalena, 2016–2017

A from-scratch Python implementation of the MGB-SED hydrologic–hydrodynamic–sediment
model, applied to the Magdalena basin (Colombia) for **2016–2017**, following the
methodology of:

> Fagundes, H.O., Maciel, D.A., Fassoni-Andrade, A.C., Silva, V.A., Rossoni, R.,
> Cavalcanti, J.R.A., Buarque, D.C., Fan, F.M. (2026). *Simulating suspended
> sediment transport during the 2023–2024 floods in southern Brazil.*
> International Soil and Water Conservation Research 14, 100599.
> https://doi.org/10.1016/j.iswcr.2025.11.007

The paper simulated the Guaíba basin (Brazil, 82,842 km²) for 2023–2024. This
repository transfers the same method to the Magdalena (~257,000 km²) for 2016–2017.

**Status: the model works end to end. The data does not exist yet.** Run
`scripts/99_demo_synthetic.py` to see the whole pipeline execute on a synthetic
basin in about a minute.

---

## Read this before anything else — three blockers

### 1. IDEAM does not publish the two variables you need most

Verified against the live `datos.gov.co` API. What **is** open:

| Variable | Dataset ID |
|---|---|
| Station catalogue | `hp9r-jxuu` |
| Precipitation | `s54a-sgyg` |
| Air temperature | `sbwg-7ju4` |
| Atmospheric pressure | `62tk-nxj5` |
| Humidity | `debm-5t2v` |
| Wind speed | `sgfv-3yp8` |
| River **level** (instant / max / min) | `bdmn-sqnh`, `vfth-yucv`, `pt9a-aamx` |

What is **not** open, and blocks the study:

- **Suspended sediment concentration** — no dataset exists. Without it there is
  nothing to calibrate the sediment module against, and the method collapses to an
  uncalibrated MUSLE run.
- **Discharge (caudal)** — only *level* is published. Q needs IDEAM's rating curves.
- **Rating curves** — not published.

All three require a formal request at <https://atencionciudadano.ideam.gov.co/> —
which is precisely why your supervisor sent that link. **Submit it in week one**;
turnaround is measured in weeks.

```bash
python scripts/01_survey_ideam.py --catalog --write-request
```

That generates the Spanish-language request (asking for SSC, Q, rating curves and
*aforos sólidos* over the full historical record, not just 2016–2017 — the paper
calibrated on 1990–2014 and only *ran* the model over the event years).

### 2. Disk space

Right now this machine has **under 1 GB free**. The full setup needs roughly
**60–100 GB**:

| Item | Approx. |
|---|---|
| DEM (3 arcsec, basin bbox) | 5–10 GB |
| SoilGrids (4 vars × 3 depths) | 2–4 GB |
| ESA WorldCover 10 m | 10–20 GB |
| ERA5 (7 vars, hourly, 3 yr) | 15–30 GB |
| CHIRPS daily | 2–5 GB |
| Landsat-8 / Sentinel-2 scenes | 20–40 GB |

```bash
python scripts/00_check_environment.py   # prints the budget against actual free space
```

Cheapest ways out, in order: point `data.*.path` at an external drive; run one
sub-basin (Cauca alone) first; use HydroSHEDS 15-arcsec instead of a 3-arcsec DEM
(~25× smaller); skip the optical-imagery validation. The physics core, calibration
and ML layers need almost no disk — it is the raw rasters that dominate.

### 3. Sentinel-2 barely existed in 2016–2017

The paper used Sentinel-2 for 2023–2024. For your period, S2A flew **alone** until
S2B became operational in July 2017 — a 10-day revisit — and Colombia is heavily
clouded. **Landsat-8 OLI must be the primary sensor**, with S2 as a supplement from
mid-2017. Check feasibility before committing:

```bash
python scripts/02_survey_imagery.py     # counts usable scenes per year
```

Expect single-digit usable scenes per station per year, and size the validation
claims accordingly. Note OLI has no red-edge band, so its band ratios differ from
MSI's — train a separate retrieval per sensor (the code already does).

---

## Quick start

```bash
# 1. Environment (a project-local .venv already exists with numpy/pandas/xarray)
mamba env create -f environment.yml     # full env, including geospatial + ML
conda activate mgbsed
pip install -e .

# 2. Check what you can run
python scripts/00_check_environment.py

# 3. Prove the model works — no data needed, ~1 minute
python scripts/99_demo_synthetic.py --plot

# 4. Tests (64 of them, mostly conservation properties)
pytest tests/ -q
```

The demo prints event totals, per-station peak QSS, tributary shares, floodplain
retention, hysteresis classification and long-term ratios — i.e. every table the
paper reports, on fictional data.

---

## What the model does

Per unit catchment, per day, following the MGB-SED scheme:

```
forcing (rain, ETp)
  └─> vertical water balance per HRU        interception, saturation-excess runoff,
      │                                     ET, interflow, percolation, capillary rise
      └─> three linear reservoirs           surface / subsurface / groundwater
          └─> local-inertial routing        Bates et al. (2010) + floodplain storage
              └─> MUSLE erosion             Sed = α(Qsur·qpeak·A)^β·K·C·P·LS2D
                  └─> delivery reservoirs   catchment → channel, travel time γ
                      └─> 1D advection      clay + silt, no channel erosion/deposition
                          └─> floodplain    Stokes settling when it outpaces return flow
```

### Layout

```
src/mgbsed/
  config.py              typed config loader + validation
  utils.py               batch interpolation, scatter-add, Stokes, KGE
  analysis.py            the paper's Tables 2/3, hysteresis, tributary shares
  model/
    evapotranspiration.py  Penman–Monteith per HRU
    soil_water.py          MGB-IPH water balance + linear reservoirs
    network.py             reach topology, hydraulic geometry, floodplain curves
    routing.py             local-inertial solver, adaptive sub-stepping
    musle.py               MUSLE, EPIC erodibility, LS2D, erosion triggers
    sediment.py            delivery, advection, floodplain deposition, mass budget
    basin.py               static per-catchment fields
    simulate.py            the daily coupled loop
  preprocess/
    terrain.py             DEM → unit catchments, reach geometry, LS2D
    hru.py                 12 HRUsed from soil texture × land cover
    forcing.py             IDW gauge interpolation, gridded ETp
  io/
    ideam.py               Socrata client, rating curves, QC, data request
    datasets.py            DEM, SoilGrids, WorldCover, ERA5, CHIRPS, ENSO
  calibration/
    metrics.py             KGE, ε, β, MAPE, peak-focused variants
    optimize.py            3-stage calibration + automated trigger fitting
  ml/
    features.py            lags, antecedent wetness, hysteresis, landslide proxy
    models.py              RF/GBM/MLP with blocked CV + rating-curve baseline
  remote_sensing/
    ssc.py                 GLORIA → band convolution → RF retrieval → matching
  viz/plots.py             Figs. 7, 8, 9, 11 equivalents
```

---

## Deviations from the paper, and why

**Erosion-trigger fitting is automated.** The paper set its Table 1 thresholds by
hand — "hundreds of combinations … defined manually here through trial and error" —
and listed automating it as future work. `calibration.optimize.fit_triggers` does
that with greedy forward selection, capped rule count, and validation on a period
never optimised on.

**LS2D is carried as two separate fields.** The value that multiplies MUSLE Eq. (1)
must be the *area-mean* LS2D (dimensionless, O(1–30)). The paper's Table 1
thresholds of 40,000–300,000 are on a *summed* aggregate. `BasinData` holds both
(`ls2d` and `ls2d_trigger`) and refuses a mean above 200. Using the sum in Eq. (1)
inflates the sediment budget by three to four orders of magnitude while still
producing output that looks superficially reasonable — we hit exactly this during
development.

**The paper's trigger values are not reused.** They are Guaíba-specific fits for a
process (landslides) the model does not represent. Thresholds here are derived from
the Magdalena's own LS2D quantiles.

**A rating-curve baseline is reported alongside every ML model.** `SSC = aQ^b` is
what a hydrologist would do in ten minutes. If the tree ensembles do not beat it at
your sample size, that is the finding.

**Time series are never randomly split.** Blocked CV with a ≥30-day gap between
train and test. A random split on daily SSC inflates apparent R² from ~0.4 to ~0.9
through autocorrelation leakage.

---

## What is verified, and what is not

Verified by the test suite and the demo run:

- Water balance closes to ~1e-13 mm per HRU per step; basin-scale closure ~1e-16 relative.
- Sediment mass balance closes to ~1e-15 relative (input = output + deposited + storage).
- Routing conserves mass to ~1e-15 and reaches the correct steady state.
- Surface runoff is bounded by rainfall and by pure overflow across the whole (W, P) domain.
- Fast and reference sediment-advection paths agree to within 2% at steady state.
- MUSLE yields land in a physically plausible range (a magnitude guard against the LS2D trap).

Verified against the live IDEAM catalogue (dataset `hp9r-jxuu`, 6,923
Magdalena-Cauca stations, audited 2026-07-26):

- All 8 station codes in `config/magdalena.yaml` — name, code and coordinates
  match to 4 decimal places. Re-audit any time with
  `python scripts/01_survey_ideam.py --catalog`.
- The catalogue has **no `Sedimentos` category at all** (0 of 6,923). This is the
  hard confirmation that SSC cannot be obtained without the formal request.

**Not verified, because the data isn't here yet:**

- `has_ssc` in the config is an *aspiration*, not a fact — which of these stations
  actually holds sediment records can only come from IDEAM's reply.
- Hydraulic-geometry coefficients are regional defaults tuned to give ~900 m width
  and ~12 m depth at Calamar. Refit them the moment IDEAM cross-sections arrive —
  channel width scales concentration linearly.
- HRU parameters are physically plausible priors for tropical Andean conditions,
  not calibrated values.
- Land cover is ESA WorldCover 2020/2021 used for a 2016–2017 simulation. Pasture
  expansion in the Middle Magdalena over that gap biases the C factor toward *more*
  erosion than 2016 actually had.

---

## What to do first

1. **Submit the IDEAM data request.** Everything on the sediment side waits on it.
   `python scripts/01_survey_ideam.py --catalog --write-request`
2. **Resolve the disk problem.** Decide external drive vs. one sub-basin vs. coarser DEM.
3. **Run the imagery survey.** If 2016–2017 gives you five usable scenes, the
   remote-sensing validation needs rescoping now, not in month three.
4. **Download precipitation and level** — those are open and scriptable today.
   Run `completeness_report` and `regional_consistency_check` on them before
   choosing calibration stations. Note the paper's conclusion: extreme values
   corroborated by neighbouring stations must be **kept**, not filtered.
5. **Build the basin** from a DEM once disk allows, then calibrate hydrology
   against level-derived Q.
6. Only then calibrate sediment.

---

## For the supervisor's presentation

The concrete answers to *"cómo funciona y qué necesitan para usar este modelo para
el río Magdalena"*:

**How it works** — the diagram above, plus: semi-distributed unit catchments, 12
hydro-sedimentological response units from soil texture × land cover, MUSLE for
hillslope erosion, local-inertial hydrodynamics so floodplain storage attenuates
peaks, suspended load routed as clay + silt with no channel exchange.

**What is needed**, in order of risk:

| Need | Status | Risk |
|---|---|---|
| Observed SSC | Requires formal IDEAM request | **Blocking** |
| Observed Q / rating curves | Requires formal IDEAM request | **Blocking** |
| ~60–100 GB disk | Not available on this machine | **Blocking** |
| Precipitation, level | Open API, verified working | Low |
| DEM, soil, land cover | Open, large | Medium (disk) |
| ERA5 | Free account + queue | Low |
| 2016–17 optical imagery | Sparse; cloud + single S2 satellite | **High** |
| GLORIA training set | Manual download from PANGAEA | Low |
| Landslide inventory (SGC/SIMMA) | Would sharpen the trigger fitting | Medium |

**Honest scope statement.** The paper's own KGE for SSC ranged from −0.26 to 0.44
*with* in-situ sediment data and 25 years of calibration. Expect no better here.
The defensible outputs are the **relative** comparisons — event A versus event B,
peak versus long-term mean, Cauca versus Magdalena share — because model bias
largely cancels in a ratio. Absolute tonnages should carry an explicit uncertainty
statement, and every total is **suspended load only**: sand bedload is excluded, as
in the paper.

---

## References

Bates, Horritt & Fewtrell (2010) *J. Hydrol.* 387, 33–45 — local inertial equations.
Buarque (2015) PhD thesis, UFRGS — MGB-SED.
Collischonn et al. (2007) *Hydrol. Sci. J.* 52, 878–895 — MGB-IPH.
Desmet & Govers (1996) *J. Soil Water Conserv.* 51, 427–433 — 2D LS factor.
Fagundes et al. (2020) *Catena* 190, 104535; (2021) *WRR* 57; (2023) *WRR* 59.
Föeger et al. (2022) *Environ. Model. Softw.* 149, 105332.
Lehmann et al. (2023) *Sci. Data* 10, 100 — GLORIA.
Pontes et al. (2017) *Environ. Model. Softw.* 94, 1–20.
Restrepo & Kjerfve (2000) *J. Hydrol.* 235, 137–149 — Magdalena sediment yield.
Rossoni & Fan (2023) *RBRH* 28, e01 — HRUsed discretisation.
Sharpley & Williams (1990) USDA TB-1768 — EPIC erodibility.
Williams (1975) ARS-S-40 — MUSLE.

Plugin reference: <https://github.com/LabHig-Ufes/MGB-SED>
