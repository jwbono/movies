# NOTES — Dispersal build

## Run it
```
python3 build.py data                    # DEM tiles + vectors -> terrain/, data/vec.json (~1 min)
python3 build.py facts                   # fact tags resolve; writes SCRIPT_DIFF.md
python3 build.py music                   # music/score.wav
python3 build.py render --quality low    # ~2 min on 4 cores (960x540)
python3 build.py render --quality high   # ~25 min on 4 cores (1920x1080; 3D scenes dominate)
python3 build.py mux --quality high      # out/dispersal_high.mp4 + out/dispersal.srt
python3 build.py qa                      # QA.md
python3 build.py contact                 # out/contact_sheet.png
```
Python deps: numpy, scipy, matplotlib, pycairo, pillow, pyyaml, shapely. ffmpeg on PATH. Fonts: Inter, JetBrains Mono.

## Where this departs from the brief, and why
- **No ElevenLabs voice (yet).** The build environment had no `ELEVENLABS_API_KEY` and could not reach
  api.elevenlabs.io. Per the director's call, narration is carried by styled on-screen text (word-by-word
  reveal, ember rule, legibility band) and the SRT. `lib/tts.py` is written: `build.py tts --candidates`
  renders the cold open in 3 voices; `build.py tts` renders per-scene audio with timestamps, re-times the
  captions to the voice, and `mux` ducks the score under it (sidechain) before loudness normalization.
  If narration is added, consider dropping the full-sentence captions to a smaller subtitle style.
- **One renderer, not Manim + Blender.** Maps, diagrams, charts and sims are drawn with pycairo. The oblique
  night flyovers (S0, S5b, S7 ending) come from `lib/terrain3d.py`, a numpy height-field ("voxel space")
  renderer: per-column depth marching with dithered steps, bilinear height/texture, moonlit hillshade, haze
  and a depth buffer so tracks, county lines and labels are occluded by ridges. ~0.65 s/frame at 1080p.
- **Data sources.** DEM: AWS Terrain Tiles (terrarium), a mosaic of SRTM and USGS 3DEP/NED, resampled to
  equirectangular grids per region. Rivers/lakes: Natural Earth 10m instead of NHD (NHD hosts were not
  reachable, and at these scales NE is enough). Counties: Census cartographic boundaries via a GitHub mirror.
- **Fact checking via search excerpts.** CDFW/ODFW/NPS/journal hosts were blocked for direct fetch.
  Each claim was checked against search-engine excerpts of the primary URLs; FACTS.md flags which rows rest
  on secondary press reports. Re-read the URLs in full before public release.
- **Script changes forced by the facts** (see SCRIPT_DIFF.md, FACTS.md): Dec 28 is three days after
  Christmas; OR-7 spent over a year in California; ">1,000 miles" is the walk to the state line; the Yowlumni
  female is a descendant (not confirmed offspring) and the gap was "more than 200 miles"; mange hit in 2025;
  the LA County female was born in Beyem Seyo and turned back north; "badly oversold" isn't the Hobbs/Cooper
  wording; the "1954 forest now gone" aspen stand couldn't be sourced and was replaced by the documented
  tallest-tree sampling bias (Brice et al. 2022); "Beckwourth" isn't in current CDFW material.
- **Scene 5** counts 70 losses (Mar 28 – Sep 10, 2025, CDFW) rather than the later full-year 90 tally.
- **Scene 7** says "a dozen, and counting" rather than "dozens": 14 settlement events, 2015–2026.

## v2 changes (after the first cut)
- **Structure:** two wolves, thirteen years apart. Cold open (S0) on OR-7 crossing the state line in 3D;
  BEY03F gets her own 3D scene (S5b) walking the Sierra to the LA County line and turning back.
- **Real data instead of toy models:** dispersal distances (Jimenez et al. 2017) as a 60-mile ring vs OR-7's
  live straight-line distance (S2); CA minimum counts, verified points only (S4); northern Yellowstone elk and
  park wolf counts with the hunter harvest annotated (S6). The S6 toy model is gone.
- **Science:** S7 is now a seeded simulation of the identification problem (true effect 1.00; naive
  with-vs-without 1.71; staggered before/after vs not-yet 0.95) and what happens with no baseline data.
- **Look:** KDE home ranges from simulated GPS fixes, contours that glow around wolves, bloom, film grain.
- **Sound:** collar-ping motif whenever a collared wolf is being tracked.
- **Captions:** ~40% fewer words; more silent passages. Runtime 6:28.

## Approximations on screen (all tagged)
OR-7 route, pack positions, BEY03F path, drainage assignment. Illustrative-only elements (labeled): the
Scene 3 simulation, Scene 5 cattle-grid arrangement, Scene 6 aspen stands, Scene 7 drainage simulation.

## Music
`lib/music.py`: additive cello drone in A minor with slow vibrato and bow noise; wind (S1); Karplus-Strong
plucks, one per 100 miles walked (S2); counterpoint grows as packs light (S4); lush A-major pads (6A),
tape-stop on the rewind, then the chord detunes and thins voice by voice as each confounder lands (6B);
lone motif ending on D, unresolved (S7). Hard silences under the state-line pulse and the empty valley.
