# movies

Films made entirely in code.

- [`dispersal/`](dispersal/) — *Dispersal*, a ~6-minute animated documentary. See `dispersal/NOTES.md`.
- [`belief_weather/`](belief_weather/): *Belief Weather*, an ~8-minute data film on how beliefs move, from hours to millennia. See `belief_weather/NOTES.md` and `belief_weather/FACTS.md`.

## Website

A small static site (GitHub Pages) to watch and share the films: `site/`.

- `site/movies.json` lists the films (title, logline, summary, poster frame time, video file).
- Videos live on the **`media` branch** (orphan history, never merged), one `<slug>.mp4` each, under 100 MB.
- `.github/workflows/pages.yml` checks out `main` + `media`, runs `site/build.py` (cuts posters with ffmpeg,
  writes one page per film with link-preview tags), and deploys to Pages. Pushing to `media` triggers it too.

Add a film: push `<slug>.mp4` to `media`, add an entry to `site/movies.json` on `main`.

Local preview:
```bash
python3 site/build.py --media /path/to/videos --out _site && python3 -m http.server -d _site
```
(Python's server doesn't do byte ranges, so `?t=` seeking only works on Pages or a range-capable server.)
