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

## Factors and fronts (second pass)

**Model.** The model is now two latent traits plus race.
- Traits:
  - F (partisan)
  - G (religiosity, anchored to attendance)
- corr(F, G) follows the measured party–religion link per year: about +0.03 in the 1970s, about +0.2 by 2022.
- Race is drawn from the cohort race mix. Race shifts party and belief thresholds by measured within-cohort probit gaps.
- Belief loadings come from within-race correlations with party and religiosity.

**Fit.** Mean |error| is 1.9 pts (max 6.0) over 441 belief-years. Black/white Democratic share of partisans, model vs data:
- 1968: 96/54 vs 97/58
- 2016: 94/43 vs 92/44
- 1956: 66 vs 74. This is the known miss. The race shift is held backward from the earliest data and smoothed, so the pre-1964 gap is understated.

**Lenses** (vertical axis; x stays partisan rank):
- race lanes, 1952–72
- latent religiosity, 1975–98
- trust, 2001 on

Morphs between lenses take 3 years. The trust lens uses a tanh squash, so coarse 4-point items don't pile up at the floor.

**Event fronts** are annotations, not model inputs.
- Time slows to about 1/4 speed around each event.
- A light band sweeps the cloud, and the event line brightens in THE RECORD.
- The aftermath card lists up to two measured departures from an 8-year kernel trend that are larger than 2 SE (design effect 1.5).
  - The window is within 2 years after the event.
  - Each departure is assigned only to the most recent prior event.
  - Series endpoints are excluded.
- Labelled "timing, not proof of cause". Some pairings are coincidental by construction (e.g. Obergefell → defense spending). That is the point of the label.

Run: `python -m v2.lib.beliefs && python -m v2.lib.synth && python -m v2.act4 anim abany`

## Tightening pass

- **Spotlight colour follows the era**, so the colour is never grey for long:
  - school integration in the race era (ANES 1962–2000)
  - abortion in the religiosity era
  - same-sex relations in the trust era
- **Race lanes** show each group's Democratic share (e.g. 1966: Black 89%, white 54%), not just population share.
- **Merged near-simultaneous events:** JFK with the Civil Rights Act; the oil shock with Nixon's resignation.
- **Aftermath cards are now tested against chance.**
  - The event's largest departure from trend is ranked against all ~900 year-to-trend residuals across every series.
  - Ranks in the top 5% are shown in colour as "biggest move: top N% of all years". Otherwise the card is greyed and says "no move bigger than an ordinary year's".
  - Pass: JFK/CRA (top 1%), Iran hostages (top 1%), 9/11 (1%), Berlin Wall (2%), COVID (2%, with a GSS web-mode caveat), Vietnam (3%), MLK/RFK (4%).
  - Fail: oil/Nixon (7%), Iraq (5.3%), Gulf War (6%), Obergefell (11%), 2008 crisis (14%).
  - Dobbs: too recent to judge.
  - Caveat: a top-5% move in the window after an event is still timing, not cause, and with 13 events and 2-year windows, one or two passes would be expected by chance.
