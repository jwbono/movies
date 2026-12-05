"""Build the static movie site into _site/.

Videos live on the orphan `media` branch (never merged into main, so main stays light); the
deploy workflow checks that branch out into --media. Posters are cut from each video with
ffmpeg, and one static page per movie carries Open Graph tags so shared links unfurl.

  python3 site/build.py --media <checkout of media branch> --out _site --base-url https://<user>.github.io/<repo>
"""
import argparse, html, json, os, shutil, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
E = html.escape


def sh(*cmd):
    subprocess.run(cmd, check=True)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         check=True, capture_output=True, text=True).stdout
    s = int(round(float(out)))
    return f"{s // 60}:{s % 60:02d}"


def page(title, body, meta, depth):
    up = "../" * depth
    tags = "\n".join(f'  <meta property="{k}" content="{E(str(v))}">' for k, v in meta.items() if v)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{E(title)}</title>
  <meta name="description" content="{E(meta.get('og:description', ''))}">
{tags}
  <meta name="twitter:card" content="summary_large_image">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=JetBrains+Mono:wght@400&display=swap" rel="stylesheet">
  <link rel="stylesheet" href="{up}assets/style.css">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><circle cx='8' cy='8' r='4' fill='%23FF8A3D'/></svg>">
</head>
<body>
{body}
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "_site"))
    ap.add_argument("--media", default=os.path.join(ROOT, "_media"), help="folder holding the video files")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "jwbono/movies"))
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", ""))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "movies.json")))
    site, movies = cfg["site"], cfg["movies"]
    base = a.base_url.rstrip("/")

    if os.path.exists(a.out): shutil.rmtree(a.out)
    os.makedirs(a.out)
    shutil.copytree(os.path.join(HERE, "assets"), os.path.join(a.out, "assets"))
    open(os.path.join(a.out, ".nojekyll"), "w").close()

    cards = []
    for m in movies:
        slug = m["slug"]
        src = os.path.join(a.media, m["file"])
        if not os.path.exists(src):
            raise SystemExit(f"missing {src}: add the video to the media branch")
        d = os.path.join(a.out, slug); os.makedirs(d)
        shutil.copy(src, os.path.join(d, "movie.mp4"))
        sh("ffmpeg", "-y", "-loglevel", "error", "-ss", str(m.get("poster_time", 5)), "-i", src,
           "-frames:v", "1", "-vf", "scale=1280:-2", "-q:v", "3", os.path.join(d, "poster.jpg"))
        runtime = m.get("runtime") or duration(src)
        url = f"{base}/{slug}/" if base else ""
        meta = {"og:type": "video.movie", "og:title": m["title"], "og:description": m["logline"],
                "og:url": url, "og:image": f"{url}poster.jpg" if url else "",
                "og:video": f"{url}movie.mp4" if url else "", "og:video:type": "video/mp4",
                "og:video:width": 1920, "og:video:height": 1080, "og:site_name": site["title"]}
        body = f"""<header class="top"><a class="home" href="../">&larr; {E(site['title'])}</a></header>
<main class="watch">
  <div class="screen">
    <video id="v" controls playsinline preload="metadata" poster="poster.jpg">
      <source src="movie.mp4" type="video/mp4">
    </video>
  </div>
  <section class="info">
    <div class="meta mono">{m.get('year', '')} &middot; {runtime}</div>
    <h1>{E(m['title'])}</h1>
    <p class="logline">{E(m['logline'])}</p>
    <p>{E(m['summary'])}</p>
    <div class="actions">
      <button id="share" class="btn primary">Share</button>
      <button id="share-t" class="btn">Copy link at <span id="now" class="mono">0:00</span></button>
      <a class="btn" href="movie.mp4" download="{E(slug)}.mp4">Download</a>
      <a class="btn" href="https://github.com/{a.repo}/tree/main/{E(m['source'])}">Source</a>
    </div>
    <p class="note">{E(m.get('notes', ''))}</p>
    <div id="toast" class="toast" role="status"></div>
  </section>
</main>
<script src="../assets/player.js"></script>"""
        open(os.path.join(d, "index.html"), "w").write(page(f"{m['title']} · {site['title']}", body, meta, 1))
        cards.append(f"""  <a class="card" href="{slug}/">
    <div class="thumb"><img src="{slug}/poster.jpg" alt="" loading="lazy"><span class="rt mono">{runtime}</span></div>
    <h2>{E(m['title'])}</h2>
    <p>{E(m['logline'])}</p>
  </a>""")

    body = f"""<header class="hero">
  <h1>{E(site['title'])}</h1>
  <p>{E(site['tagline'])}</p>
</header>
<main class="grid">
{chr(10).join(cards)}
</main>
<footer><a href="{E(site['repo'])}">Source on GitHub</a></footer>"""
    first = movies[0]["slug"] if movies else ""
    meta = {"og:type": "website", "og:title": site["title"], "og:description": site["tagline"],
            "og:url": f"{base}/" if base else "", "og:image": f"{base}/{first}/poster.jpg" if base and first else ""}
    open(os.path.join(a.out, "index.html"), "w").write(page(site["title"], body, meta, 0))
    print(f"built {len(movies)} movie(s) into {a.out}")


if __name__ == "__main__":
    main()
