# Belief Weather: build notes

An ~8-minute data film made in code. Every frame is a simulation, a public dataset, or typography.
Each shot carries a `DATA`/`MODEL` tag and an evidence tag (bottom left).

## Run

```
pip install numpy numba pandas pyarrow pyreadr scipy scikit-learn pycairo pyyaml
python build.py data                      # fetch + derive data/ (prints a provenance table)
python build.py facts                     # checks [F#] coverage, writes SCRIPT_DIFF.md
python build.py tts --candidates          # 3 voices on the cold open (needs ELEVENLABS_API_KEY)
ELEVENLABS_VOICE_ID=... python build.py tts   # per-scene narration, re-times captions and scene lengths
python build.py music                     # synthesized score -> music/score.wav
python build.py render --quality low      # 960×540 preview
python build.py contact                   # contact sheet
python build.py mux --quality low         # out/belief_weather_low.mp4 + out/belief_weather.srt
python build.py render --quality high && python build.py mux --quality high && python build.py qa --quality high
```

Order matters after TTS: `load_script()` reads `script/caption_timing.json`, so every scene lasts at
least as long as its voice-over plus 2.5 s. Re-run `music`, `render` and `mux` after `tts`.

## Data provenance

| File | Source | How it was obtained |
|---|---|---|
| `voteview_house.npz`, `voteview_stats.json` | Voteview `HSall_members.csv` (DW-NOMINATE), Congresses 72–119 | voteview.com is blocked from the build machine. It was fetched from the public GitHub LFS mirror `clarkep/votes-in-congress` (Congress 1–119 rows). It is the same file Voteview distributes. |
| `gss_network.json`, `gss_trends.json` | General Social Survey 1972–2024 cumulative file | gss.norc.org is blocked. It was fetched via the `kjhealy/gssr` R package data (`gss_all.rda`), converted with pyreadr. Weights `wtssps`. |
| `seshat.json` | Seshat moralizing-gods data | Authors' repos `pesavage/moralizing-gods` (2019) and `babeheim/moralizing-gods-reanalysis` (2021). |
| `midterms.json` | Brookings *Vital Statistics on Congress* table 2-4, plus the AP count for 2026 | Hand-entered from search-verified figures. 2026 is provisional (≈ −45; not certified). |
| `gallup_ssm.json` | Gallup same-sex marriage trend | Hand-entered: 1996 27, 2022 71, 2023 71, 2025 69, 2026 65. |
| AI persuasion numbers | Lin et al. *Nature* 2025; Hackenburg et al. *Science* 2025 | On-screen numbers only. See FACTS F17–F19. |

Derivations (all in `lib/data.py`):

- **Voteview.** Dimension-2 SD per Congress. "Overlap" counts Democrats to the right of the most liberal
  Republican, plus Republicans to the left of the most conservative Democrat, on dimension 1.
- **GSS network.** Per decade: pairwise correlations among 42 items, weighted. Each item's
  correlation with `polviews`. Count of items with |r| > 0.15 (40 items, excluding the ideology
  items). Force-directed layout, warm-started decade to decade.
- **Same-sex marriage.** GSS `marhomo` is split across `marsame` and `marsame1`. They are combined,
  with agree = 1–2. The cohort decomposition is Firebaugh's linear decomposition (year + cohort
  regression).
- **Seshat.**
  - Social complexity is PC1 of 9 variables, averaged over 20 imputations.
  - P(moralizing gods | SC) is a plain logistic fit, done two ways: unknowns coded absent (as in
    2019), or unknowns dropped.
  - This is a simplified re-fit, not Beheim et al.'s full model. It reproduces the direction of
    their result: P at SC = 0.3 is 0.04 vs 0.43.

## Fact check

Every ⟦verify⟧ claim is in `FACTS.md` with URLs. Claims that did not hold were rewritten, and
`SCRIPT_DIFF.md` shows before/after. Most publisher and dataset hosts (nature.com, science.org,
gallup.com, brookings.edu, voteview.com) were unreachable from the build machine. Those checks used
search-engine excerpts of the primary pages, plus secondary coverage where marked. Data claims
(F7, F12, F15) were checked directly against the data.

## Departures from the brief

- **Type rendered with pycairo, not Manim.** A single renderer keeps text and the points in one
  frame clock. There is no 4K supersample; points use bilinear splats with a separable glow at 1080p.
- **Captions** are burned in only while the narration is estimated, so the preview is watchable.
  Once ElevenLabs timing exists they ship as a soft subtitle track plus `belief_weather.srt`.
- **Two-layer points** (core = private, ring = public) are used only in the Scene 2 cascade. That
  is the one model in the film with a private/public split. The brief asks for them from Scene 3
  on, but there they would have shown identical layers (no shimmer), so the later clouds stay
  single-layer.
- **Scene 6 curve** is my simplified logistic re-fit, labelled as such on screen.
- **Scene 7 schematics** for Hackenburg et al. show direction only and are labelled
  "schematic, not the fitted estimates".
- **Music:** the drone is driven by curves measured from the simulations and data:
  - s0 cloud spread and mean
  - s1 network energy
  - s2 share of dissenters speaking
  - s4 DW-NOMINATE dim-2 SD

  The other cues are scripted to scene constants.
- **Narration engine.** ElevenLabs is wired up (`lib/tts.py`), but no key was available. The free
  fallback is Kokoro-82M (Apache-2.0 open weights, run locally via `kokoro-onnx`), selected
  automatically when `ELEVENLABS_API_KEY` is unset. Kokoro returns no timestamps, so each caption
  line is synthesized on its own and captions sit at exact sample offsets.
  - Candidates: `python build.py tts --candidates`
  - Full run: `KOKORO_VOICE=<voice> python build.py tts`
  - Narration is paced uniformly, so `vo_at` in `scenes.yaml` holds chosen lines back until their
    picture beat arrives (s1–s4, s6).
  - QA measures caption sync against voice onsets detected in `audio/narration.wav`.
