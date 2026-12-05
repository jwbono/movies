# media

Video files for the movie site. This branch has its own history and is never merged into `main`.
Pushing here redeploys the site (`.github/workflows/redeploy.yml` runs `pages.yml` on main).

- `<slug>.mp4` — one file per movie, named by its `slug` in `site/movies.json` on `main`.
- Keep each file under 100 MB (GitHub's per-file limit): H.264 + AAC, 1080p, `-crf 26 -tune grain` is about 70 MB for 6.5 minutes.
- To replace a cut without growing history forever: amend the commit and force-push this branch.
