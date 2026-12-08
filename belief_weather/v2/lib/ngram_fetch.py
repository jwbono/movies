"""Stream Google Books Ngram v3 (2020) English 1-grams, keep only a fixed word list (all case variants,
POS-tagged forms dropped). One output TSV per shard; re-runnable shard by shard."""
import os, subprocess, urllib.request, concurrent.futures as cf
WORDS = """god providence sin salvation heaven hell soul prayer church faith miracle devil
liberty freedom rights equality democracy duty obedience honor honour virtue loyalty authority king
progress science evolution reason nature chance luck fate destiny
nation people citizen slavery slave abolition union race
trust doubt belief opinion truth fact facts propaganda
family marriage divorce homosexual gay abortion
government state market capitalism socialism communism individual society""".split()
W = set(WORDS)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ngram_raw")
URL = "http://storage.googleapis.com/books/ngrams/books/20200217/eng/1-{:05d}-of-00024.gz"


def shard(i):
    """curl | gunzip | grep: python's gzip-over-HTTP silently stopped early on these files."""
    p = os.path.join(OUT, f"{i:02d}.tsv")
    if os.path.exists(p): return p
    pat = "^(" + "|".join(WORDS) + ")\t"
    cmd = f"curl -sf {URL.format(i)} | gunzip | grep -iE $'{pat}' > {p}.tmp; echo ${{PIPESTATUS[@]}}"
    st = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True).stdout.split()
    if st[:2] != ["0", "0"]: raise RuntimeError(f"shard {i}: {st}")
    os.replace(p + ".tmp", p)
    print("shard", i, sum(1 for _ in open(p)), flush=True); return p


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tc = os.path.join(OUT, "totalcounts.txt")
    if not os.path.exists(tc):
        urllib.request.urlretrieve("http://storage.googleapis.com/books/ngrams/books/20200217/eng/totalcounts-1", tc)
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(shard, range(24)))
    print("done")
