// Share links, timestamp links (?t=90), and resume-from-timestamp on load.
(function () {
  const v = document.getElementById("v");
  const toast = document.getElementById("toast");
  const now = document.getElementById("now");
  const base = location.origin + location.pathname;
  const fmt = s => { s = Math.floor(s); return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); };
  const say = msg => { toast.textContent = msg; toast.classList.add("on"); setTimeout(() => toast.classList.remove("on"), 1800); };
  const copy = async url => {
    try { await navigator.clipboard.writeText(url); say("Link copied"); }
    catch (e) { prompt("Copy this link:", url); }
  };
  const t = parseFloat(new URLSearchParams(location.search).get("t"));
  const seek = () => { v.currentTime = Math.min(t, v.duration - 1); };
  if (t > 0) { if (v.readyState >= 1) seek(); else v.addEventListener("loadedmetadata", seek, { once: true }); }
  v.addEventListener("timeupdate", () => { now.textContent = fmt(v.currentTime); });
  document.getElementById("share").addEventListener("click", async () => {
    if (navigator.share) {
      try { await navigator.share({ title: document.title, url: base }); return; } catch (e) { if (e.name === "AbortError") return; }
    }
    copy(base);
  });
  document.getElementById("share-t").addEventListener("click", () => copy(base + "?t=" + Math.floor(v.currentTime)));
})();
