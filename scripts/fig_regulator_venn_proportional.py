"""Area-approximate 3-set Venn (circles): Kemmeren deletions, Rossi ChIP-exo, Hackett + Chao inductions.

Circle areas are proportional to set sizes; centres are optimised so the 7 region areas
approximate the region counts (exact area-proportional 3-circle Venns usually don't exist).
"""
import contextlib, io, sys
PANEL = "--panel-sizes" in sys.argv  # multi-panel type sizes: counts 16, set names 18 bold (Figure 4)
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import distance_transform_edt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
sys.path.insert(0, "scripts")
import common

with contextlib.redirect_stdout(io.StringIO()):
    import kemmeren_rossi_hackett_chao_venn as o

K, R, HS = o.K_all, o.R, o.H | o.S
names = ["Kemmeren\ndeletions", "Rossi\nChIP-exo", "Hackett + Chao\ninductions"]
sets = [K, R, HS]
colors = ["#1b9e77", "#d95f02", "#7570b3"]
keys = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
target = np.array([len([x for x in set().union(*sets) if tuple(int(x in s) for s in sets) == k]) for k in keys], float)
n = np.array([len(s) for s in sets], float)
radii = np.sqrt(n / np.pi)  # area == count

# raster grid
G = 700
lim = 1.15 * (radii.max() * 2)
xs = np.linspace(-lim, lim, G); X, Y = np.meshgrid(xs, xs)
cell = (xs[1] - xs[0]) ** 2

def masks(c):
    return [(X - c[i][0])**2 + (Y - c[i][1])**2 <= radii[i]**2 for i in range(3)]

def region_areas(c):
    m = masks(c)
    return np.array([(np.logical_and.reduce([m[i] if k[i] else ~m[i] for i in range(3)])).sum() * cell for k in keys])

def lens(r1, r2, d):
    if d >= r1 + r2: return 0.0
    if d <= abs(r1 - r2): return np.pi * min(r1, r2)**2
    a = r1**2*np.arccos((d**2+r1**2-r2**2)/(2*d*r1)) + r2**2*np.arccos((d**2+r2**2-r1**2)/(2*d*r2))
    return a - 0.5*np.sqrt((-d+r1+r2)*(d+r1-r2)*(d-r1+r2)*(d+r1+r2))

# init: pairwise distances from pairwise intersection sizes
def dist_for(i, j, inter):
    lo, hi = abs(radii[i]-radii[j]), radii[i]+radii[j]
    for _ in range(60):
        mid = (lo+hi)/2
        if lens(radii[i], radii[j], mid) > inter: lo = mid
        else: hi = mid
    return (lo+hi)/2
inter = lambda a, b: len(sets[a] & sets[b])
d01, d02, d12 = dist_for(0,1,inter(0,1)), dist_for(0,2,inter(0,2)), dist_for(1,2,inter(1,2))
x2 = (d02**2 - d12**2 + d01**2) / (2*d01); y2 = -np.sqrt(max(d02**2 - x2**2, 0))
c0 = np.array([[0,0],[d01,0],[x2,y2]], float)

def loss(p):
    c = np.array([[0,0],[p[0],0],[p[1],p[2]]])
    return np.sum((region_areas(c) - target)**2 / np.maximum(target, 1))
res = minimize(loss, [c0[1][0], c0[2][0], c0[2][1]], method="Nelder-Mead",
               options={"xatol": 0.05, "fatol": 1e-3, "maxiter": 400})
p = res.x; cen = np.array([[0,0],[p[0],0],[p[1],p[2]]])
cen -= cen.mean(axis=0)
got = region_areas(cen)
for k, t, g in zip(keys, target, got): print(k, int(t), round(g))

# labels: pole of inaccessibility per region
m = masks(cen); pos = []
for k in keys:
    reg = np.logical_and.reduce([m[i] if k[i] else ~m[i] for i in range(3)])
    # restrict outside-only regions to the circle's own side
    dt = distance_transform_edt(reg)
    j = np.unravel_index(np.argmax(dt), dt.shape); pos.append((xs[j[1]], xs[j[0]], dt.max()*(xs[1]-xs[0])))

fig, ax = plt.subplots(figsize=(11, 11))
for i in range(3):
    ax.add_patch(Circle(cen[i], radii[i], color=colors[i], alpha=0.35, lw=0))
    ax.add_patch(Circle(cen[i], radii[i], fill=False, ec=colors[i], lw=2))
for (x, y, room), t in zip(pos, target):
    ax.text(x, y, str(int(t)), ha="center", va="center", fontsize=common.fs(8 if PANEL else (11 if room > 2.2 else 8)))
# set names placed clear of the circles: two above, one below
gap = 0.12 * radii.max()
anchors = [
    (cen[0][0] - 0.55 * radii[0], cen[0][1] + radii[0] + gap, "bottom"),
    (cen[1][0] + 0.45 * radii[1], cen[1][1] + radii[1] + gap, "bottom"),
    (cen[2][0], cen[2][1] - radii[2] - gap, "top"),
]
for i, (x, y, va) in enumerate(anchors):
    ax.text(x, y, f"{names[i]}\n(n = {int(n[i])})", ha="center", va=va,
            fontsize=common.fs(9 if PANEL else 11), fontweight="bold")
ax.set_aspect("equal"); ax.axis("off")
ax.set_xlim((cen[:, 0] - radii).min() - gap, (cen[:, 0] + radii).max() + gap)
ax.set_ylim((cen[:, 1] - radii).min() - 3.5 * gap, (cen[:, 1] + radii).max() + 4.5 * gap)
out = common.ROOT / "figures"
stem = "venn_proportional_kemmeren_rossi_hackett_chao" + ("_panel" if PANEL else "")
for ext in ("svg", "png"):
    fig.savefig(out / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
