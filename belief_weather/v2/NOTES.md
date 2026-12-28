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

## Act V: the pull-back (prototype)

`python -m v2.lib.congress && python -m v2.lib.ngram_fetch && python -m v2.lib.ngram && python -m v2.act5 anim`

This act is DATA only, with no model. One time axis zooms out: 90 years → 240 years → 12,500 years. The witnesses change at each step:

| Instrument | Source | Notes |
|---|---|---|
| Surveys | ANES/GSS (Act IV) | Opening callback: trust 76% (1958) and same-sex acceptance |
| Roll calls | Voteview `HSall_members.csv`, all 119 Congresses, House + Senate, 50,730 member-terms | Two largest parties per Congress. "Between the parties" counts members of either major party who sit past the other party's most extreme member on dim 1. |
| Words in print | Google Books Ngram v3 (2020) English 1-grams, streamed (~10 GB) and filtered to 70 words, all case variants summed, per million tokens, 5-yr smoothing | `v2/data/ngram_raw/` (gitignored) |
| Coded history | Seshat moralizing gods (same data as v1 s6) | 30 regions; 131 of 151 "absent" codes are "unknown" in the source |

**Facts on screen (all computed from the data):**
- Roll calls:
  - 128–213 members sit between the parties in 1839–53.
  - The party gap is 0.83 in 1895 vs 0.91 in 2025.
  - 161–249 members sit between the parties in 1937–79; zero from 2005 (2 in 2009).
- Words in print:
  - Volumes per year: 15,778 in 1850; 221,835 in 2000.
  - "rights" passes "duty" in 1945; "honor" passes "honour" in 1866.
  - "God" bottoms out in 1978, then triples by 2017.

**Honesty notes:**
- DW-NOMINATE dim 1 is not the same issue space across centuries. The card says so.
- Ngram counts reflect corpus composition: one copy per edition, shifting genre and national mix (Pechenick, Danforth & Dodds 2015). "honour → honor" is shown as an instrument effect. The post-1978 rise of "God" is shown as "can't tell belief from what got scanned".
- The Ngram tail after ~2010 is noisy (e.g. "hell", "luck", "chance" all jump). Only "God" is featured there, with that caveat.
- Gallup's first polls date from 1935. ANES starts in 1948. The ladder's "~1,700 people per survey" is the mean ANES/GSS party-ID n.

**Gaps:**
- No Ngram cross-check against the surveys yet. A natural one: "homosexual"/"gay" in print vs GSS acceptance.
- Senate and House are pooled.
- Third parties are grey and not counted in overlap.

## Declutter pass (Acts IV and V)

Rule: one question per frame, and every label sits on what it labels.

- **Act IV:**
  - Header: year + one headline per era + one colour-key line + one event line.
  - Removed: the legend block, "lens:" label, population count, president bands and R/D strip.
  - The right panel shows 3 era-specific series on a fixed 0–100% scale (the religion era shows the measured religion–party r), with the full record drawn faint ahead of the cursor.
  - Race lanes are labelled in place with their Democratic share.
- **Act V:**
  - The instrument is a small eyebrow; the finding is the headline (top left, not a right-side card).
  - Removed: survey and Civil War shading.
  - The overlap bars appear only while they're discussed, and each word line only during its beat.
  - The source moves into the tag (one per instrument).
  - The Seshat dots are crisp, and the earlier instruments collapse to a labelled sliver.

## Acts I and II (prototypes)

**Act I** (`v2/act1.py`, 84 s, MODEL). A belief is a curve (best guess + certainty). The same news reaches open, settled and motivated minds; the motivated mind moves least. A "backfire" mind (moving away) is shown and then checked: survey experiments mostly find no backfire (Wood & Porter 2019; Guess & Coppock 2020). Then a stream of mixed news: open minds converge on the truth, motivated minds keep a gap (1.60 → 0.95). This is a Bayesian sketch, not fitted to data.

**Act II** (`v2/act2.py`, 100 s, MODEL). 260 people on a spatial network (kNN, k=5, plus 20 long ties; mean degree 6.2).
- Influence (Friedkin–Johnsen, stubbornness 0.2, step 0.15) takes neighbour agreement from r 0.01 to 0.63 with no news arriving. Pure averaging (DeGroot) also reaches high r but greys everyone out; stubbornness keeps the spread.
- Nudge: shifting 12 central people's anchors moves 32 people by > 0.05. The total shift is 0.99× the push: the network spreads it, but does not amplify it. The card says so.
- Triptych: influence / homophily (views fixed; people drift toward similar neighbours, ties re-made with whoever is near) / shared local news (7 regional outlets). Each run stops when r reaches 0.6. **They are matched on r by construction.** That is the point (the same summary from different causes), not a finding.
- Caveat: the panels do not look identical. Influence shrinks the spread, sorting keeps the extremes, and outlets shift the mean. With a before-snapshot or panel data you could tell them apart. The claim (Shalizi & Thomas 2011) is about observational cross-sections without strong assumptions.

## Act III: populations (prototype)

`v2/act3.py`, 118 s, MODEL. One belief, 2,000 people in 40 communities of 50 plus cross-community ties. Each step: b ← b + 0.2·[0.6·tanh(β·friends' mean + shock + everyday news) + 0.4·(own anchor + drift) − b] + noise. Above β ≈ 1.7 the population has two stable states, so a shock can tip it and it stays tipped (hysteresis).
- **A shock:** loose ties (β 0.8): −0.13 → peak +0.48 → back to −0.13. Tight ties (β 2.5): −0.49 → +0.53 → stays at +0.40.
- **Many histories:** 200 runs with the same shocks and different everyday news (AR(1), shared within a run). The big push moves all 200 up; a smaller push down splits them: 120 stay up and 80 fall back. Some runs also drift back on their own between the shocks. That is visible and left in.
- **Timing:** people's own leanings drift slowly (generational turnover). With no push, the population tips in yr 50. The same push in yr 10 fades (still tips in yr 50). In yr 30 it tips by yr 33, 18 years early.
- **Is it real?** The card: tipping is easy to model and hard to prove. The one experiment cited (Centola et al. 2018: a committed ~25% overturned a convention in lab groups) is a naming game, not political belief. Real-opinion hysteresis is not established here; Act IV is where to look.
- Everything is tuned to make the mechanisms visible (shock sizes, β). Nothing is fitted to data.

## Act IV: did it come back?

For each event whose biggest move beat 95% of ordinary years, take that series and read three levels:
- **before:** the mean of the surveys in the 4 years before the event (8 years if there are none).
- **at the move:** the unusual year.
- **later:** the mean of the surveys 4–8 years after the event.

retained = (later − before) / (move − before). The verdicts:

| retained | verdict |
|---|---|
| < 0 | came back, and further |
| < ⅓ | came back |
| < ⅔ | partly |
| ≤ 4/3 | stayed |
| above that | kept going |

If the move barely differs from the level before (< 4 pts), the verdict is "no jump".

| Event | Series | Before → move → later | Verdict |
|---|---|---|---|
| JFK/CRA | trust | 76 → 78 → 59 | no jump (the unusual move was against a falling trend) |
| Vietnam | trust | 78 → 68 → 54 | kept going |
| MLK/RFK | school integration | 52 → 61 → 38 | came back, and further |
| Iran | defense too low | 27 → 60 → 16 | came back, and further |
| Berlin Wall | officials care | 41 → 23 → 23 | stayed |
| 9/11 | trust | 42 → 55 → 30 | came back, and further |
| COVID | legal marijuana | — | too soon |

Headline: **of 5 moves we can follow, 3 came back.**

Caveats:
- The "later" level is often 1–2 surveys.
- "Kept going"/"stayed" can't tell an event's lasting effect from a trend that was already under way (trust was falling through the late 60s–70s for many reasons).
- Picking the biggest mover per event is post hoc.
- The schools question's wording and context changed across the 70s.
- This tests aggregate persistence, not Act III's hysteresis mechanism.

On screen:
- A third line on the event card.
- The timeline slows/holds so 3-line cards stay up ≥ 3.2 s.
- A 10 s end card lists every row (DATA tag).

## Visual spine and rough cut

`v2/lib/spine.py`, `python -m v2.cut` → `v2/out/belief_weather_v2_roughcut.mp4` (silent, 960×540, ~490 s).

**Rules carried through every act:**
- One dot = one person; colour = belief (blue..coral).
- Gold only for something arriving from outside: news, the nudge, shocks, events. Removed from:
  - the Act I "true value" line and backfire stamp
  - Act II's "moved" count
  - Act III's verdict labels and timing line
  - Act V's bracket and the "god" word line
- Grey band = middle 80%; time runs left to right; "for" is up.
- **Ladder** (bottom right, every frame): one mind › a network › a population › the US › history. The underline slides to the next rung during each act's hand-off; the current rung's scale is written beneath.

**Hand-offs** (each act ends on the frame the next begins from; a 0.5 s crossfade covers the seam):
- **I → II:** the belief curve folds into one dot, which is a node of Act II's network. Act II opens with the camera pulled in 30× on that node, then pulls out ("the mind from before" stays ringed).
- **II → III:** the network shrinks into one tile of an 8×5 grid of 40 communities. Act III opens on the same grid (its 40×50 people); the 360 it follows fly into the strip.
  - Known mismatch: Act II's tiles are mixed blue/coral, while Act III's population starts "against" (blue). The colours shift across the crossfade.
- **III → IV:** Act III's people gather into the exact positions and colours of Act IV's 1952 cloud (`act4.cloud`).
- **IV → V:** the "did it come back?" summary, then Act V opens on the survey record ("The last 75 years: surveys").

**Not done:**
- Data-vs-model marks (hollow rings for data).
- Music, narration, the coda.
