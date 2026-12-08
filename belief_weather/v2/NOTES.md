# Belief Weather v2: Act IV prototype (US belief weather, 1952–2024)

```
python -m v2.lib.beliefs    # ANES + GSS -> v2/data/beliefs.json, surfaces.npz, dust.npy
python -m v2.lib.synth      # synthetic population -> v2/data/synth.npz
python -m v2.act4 map       # weather maps (all 13 beliefs; featured 6)
python -m v2.act4 still 2022 abany
python -m v2.act4 anim abany   # 960×540 preview, 1952 -> 2024
```

## Data
- **ANES Time Series Cumulative File, 1948–2016.** From the `jamesmartherus/anesr` GitHub package
  (`data/timeseries_cum.rda`), because electionstudies.org is blocked here. Weight: `VCF0009z`.
  The mirror stops at 2016.
- **GSS 1972–2024** (already cached for v1). Weights: `wtssps`, falling back to `wtssall`.
- **Each belief comes from one survey; nothing is spliced.** Party ID appears from both sources, and
  their overlap (1972–2016) serves as a cross-check.
- **GSS 2021** was fielded mostly online during COVID. Its values are marked as a possible mode
  effect.

## Model (the bright points; tagged MODEL)
- **Agents.** 3,000 synthetic people, each with a birth year and a death age (N(78, 11)). Each has a
  partisan trait and one private trait per belief, drifting as AR(1) processes with yearly
  persistence 0.95.
- **Calibration.** An agent holds a belief when its latent trait falls below the probit of that
  cohort's share in that year (GSS/ANES, smoothed over cohort with a 6-year bandwidth). Every
  cohort-year share therefore matches the data by construction. The fit is mean |error| 1.3 points
  across 441 belief-years; flat cohort sizes explain most of the error.
- **Partisan link.** Each belief's loading on the partisan trait is its observed correlation with
  party ID that year (point-biserial / 0.8). Sorting therefore comes from data, not choreography.
- **Not data:**
  - individual continuity between surveys
  - the drift rate
  - a single partisan factor as the only link between beliefs (religiosity and race are the
    obvious second factors to add)

## Known gaps
- Pre-1972 coverage is thin (ANES only: party, trust, efficacy, isolationism, school integration).
- ANES ends in 2016 in this mirror.
- Gallup, Pew, Roper and ICPSR are all blocked from this container.
