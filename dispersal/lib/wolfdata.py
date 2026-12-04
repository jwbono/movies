"""Approximate wolf geography, reconstructed from county-level public descriptions (CDFW, ODFW).
Nothing here is GPS data. Coordinates are hand-placed inside the counties / areas the agencies
name; see FACTS.md for the source of each description. Every on-screen use carries an
'approximate' tag."""
import datetime as dt

# Litchfield, Lassen County: 1924 specimen locality (CDFW) [F1]
LAST_1924 = (-120.39, 40.39)

IMNAHA = (-116.95, 45.30)   # Wallowa County, OR [F2]
ROGUE = (-122.25, 42.55)    # eastern Jackson County, Rogue-Siskiyou NF [F8]

# OR-7 route: waypoints through the counties CDFW lists, in the order described [F3-F5]
OR7_OREGON = [  # Sep 10 2011 -> Dec 28 2011
    IMNAHA, (-117.55, 45.0), (-118.2, 44.75), (-118.9, 44.35), (-119.55, 43.85), (-120.4, 43.65),
    (-121.25, 43.75), (-121.0, 43.2), (-121.6, 42.9), (-122.35, 43.15), (-122.3, 42.75),
    (-122.15, 42.4), (-121.85, 41.995)]
OR7_CROSS = (-121.85, 41.995)   # NE of Dorris, Siskiyou County [F4]
OR7_CALIFORNIA = [  # Dec 28 2011 -> spring 2013 (Siskiyou, Modoc, Lassen, Shasta, Plumas, Tehama, Butte)
    OR7_CROSS, (-121.6, 41.75), (-121.1, 41.55), (-120.85, 41.2), (-121.0, 40.85), (-121.65, 40.8),
    (-121.9, 40.55), (-121.35, 40.25), (-121.85, 40.2), (-121.6, 39.9), (-121.1, 40.05),
    (-120.85, 40.4), (-121.3, 40.75), (-121.2, 41.2), (-121.6, 41.6), (-122.05, 41.85)]
OR7_HOME = [(-122.05, 41.85), (-122.2, 42.1), (-122.3, 42.35), ROGUE]
OR7_CA_COUNTIES = ["Siskiyou", "Modoc", "Lassen", "Shasta", "Plumas", "Tehama", "Butte"]
OR7_OR_COUNTIES = ["Wallowa", "Baker", "Grant", "Harney", "Deschutes", "Lake", "Klamath", "Douglas", "Jackson"]

D_LEAVE = dt.date(2011, 9, 10)
D_CROSS = dt.date(2011, 12, 28)
D_MAR12 = dt.date(2012, 3, 1)
D_HOME = dt.date(2013, 4, 1)

# Packs: name, (lon, lat), first year, last active year (None = active Oct 2026),
# lineage ('son' | 'daughter' | 'descendant' | None), year label override, area description.
PACKS = [
    dict(name="Shasta", ll=(-122.05, 41.45), y0=2015, y1=2015, line=None, area="eastern Siskiyou Co."),   # [F9]
    dict(name="Lassen", ll=(-121.15, 40.35), y0=2017, y1=None, line="son", who="CA08M, his son", area="SW Lassen / N Plumas"),  # [F10]
    dict(name="Whaleback", ll=(-121.78, 41.68), y0=2021, y1=None, line="daughter", who="CA039, his daughter", area="eastern Siskiyou Co."),  # [F11]
    dict(name="Harvey", ll=(-120.85, 40.68), y0=2023, y1=None, line=None, area="Lassen Co."),
    dict(name="Beyem Seyo", ll=(-120.33, 39.74), y0=2023, y1=2025, line=None, area="Sierra Valley"),  # [F17][F18]
    dict(name="Yowlumni", ll=(-118.62, 35.95), y0=2023, y1=2026, line="descendant", who="breeding female, an OR-7 descendant", area="E Tulare / N Kern"),  # [F14][F15]
    dict(name="Ice Cave", ll=(-121.55, 40.22), y0=2024, y1=None, line=None, area="E Tehama / NW Plumas"),
    dict(name="Diamond", ll=(-120.62, 40.18), y0=2024, y1=None, line=None, label="by 2025", area="Plumas / Lassen"),
    dict(name="Ashpan", ll=(-121.62, 40.88), y0=2025, y1=None, line=None, label="by 2025", area="eastern Shasta Co."),
    dict(name="Grizzly", ll=(-120.88, 39.88), y0=2025, y1=None, line=None, area="southern Plumas Co."),
    dict(name="Tunnison", ll=(-120.52, 40.45), y0=2025, y1=2026, line=None, area="near Susanville"),
    dict(name="Interstate", ll=(-120.62, 41.9), y0=2026, y1=None, line=None, area="northern Modoc Co."),
    dict(name="Whitehorse", ll=(-121.3, 41.72), y0=2026, y1=None, line=None, area="W Modoc / E Siskiyou"),
    dict(name="Long Valley", ll=(-120.12, 40.02), y0=2026, y1=None, line=None, area="E Plumas / S Lassen"),
]

# Approximate drainage for each pack (Scene 7). Reconstructed, not mapped watershed polygons.
BASINS = {
    "Shasta": "McCloud", "Lassen": "N. Fork Feather", "Whaleback": "Butte Valley",
    "Harvey": "Susan River", "Beyem Seyo": "M. Fork Feather", "Yowlumni": "Tule / Kern",
    "Ice Cave": "Mill & Deer Creeks", "Diamond": "Indian Creek", "Ashpan": "Hat Creek",
    "Grizzly": "Feather (south)", "Tunnison": "Susan River (east)", "Interstate": "Goose Lake",
    "Whitehorse": "Lost River", "Long Valley": "Long Valley Creek",
}

# BEY03F / CA091: born Beyem Seyo 2023; in the Yowlumni area; LA County Feb 7 2026; then north [F16]
BEY03F = [(-120.33, 39.74), (-120.0, 39.1), (-119.55, 38.3), (-119.15, 37.4), (-118.8, 36.6),
          (-118.65, 36.0), (-118.75, 35.5), (-118.85, 35.05), (-118.7, 34.75), (-118.55, 34.56)]
BEY03F_BACK = [(-118.55, 34.56), (-118.62, 34.8), (-118.55, 35.15), (-118.4, 35.45)]
LA_ENTRY = (-118.55, 34.56)
