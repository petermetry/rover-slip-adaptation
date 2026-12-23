"""A traverse over changing soils with the soil-bank filter learning on the way.  Writes ../figures/traverse.gif."""

import sys
from plotstyle import *
from run import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
Z = np.load(f"{OUT}/banks.npz")
real = Z["model_mismatch"]
a, s, y, soil, cps = traverse(np.random.default_rng(107), real)
x = np.arange(len(a)) * DS
z = np.r_[0, np.cumsum(np.tan(np.radians(a[:-1])) * DS)]
FLT, REG = SoilBank(Z["train"], NOISE), BLR(Basis(Z["train"]), NOISE, 0.95)
STEP, N0 = 3, 480
G_ = np.linspace(-10, 25, 71)
hist = []
for i in range(N0 + 1):
    if i % STEP == 0:
        hist.append((FLT.predict(G_), REG.predict(G_)[0], FLT.prob_above(np.array([15.0]), LIM)[0]))
    FLT.update(a[i], y[i])
    REG.update(a[i], y[i])
sr = np.array([np.interp(15, GRID, r) for r in real])
cm = plt.get_cmap("YlOrBr")
fig = plt.figure(figsize=(8.0, 4.7), dpi=100)
g = fig.add_gridspec(2, 2, height_ratios=(1, 1.35), width_ratios=(1.25, 1))
A, B, D = fig.add_subplot(g[0, :]), fig.add_subplot(g[1, 0]), fig.add_subplot(g[1, 1])
edge = [0] + list(cps) + [len(a) - 1]
base = z.min() - 30
for p, q in zip(edge[:-1], edge[1:]):
    A.fill_between(x[p : q + 1], z[p : q + 1], base, color=cm(0.12 + 0.75 * sr[soil[p]]), lw=0)
A.plot(x, z, color="k", lw=1)
A.set(
    title="Ground, darker = more slip.  The rover does not know where the soil changes",
    aspect="equal",
    ylim=(-5, 10),
    yticks=[],
    xlabel="distance [m]",
)
A.spines["left"].set_visible(False)
body = A.fill([0], [0], fc=C["blue"], ec="k", lw=0.8, zorder=5)[0]
wh = [A.fill([0], [0], fc="#333", ec="k", zorder=6)[0] for _ in range(2)]
sp = A.plot([], [], color="w", lw=1.2, zorder=7)[0]
note = A.text(0.995, 0.95, "", transform=A.transAxes, ha="right", va="top", fontsize=8.5)
band = [B.fill_between(G_, 0, 0, color=C["blue"], alpha=0.18, lw=0)]
true = B.plot([], [], color="k", lw=2, label="true curve of this soil")[0]
reg = B.plot([], [], color=C["gold"], ls="--", label="regression + forgetting")[0]
flt = B.plot([], [], color=C["blue"], label="soil-bank filter, 95 %")[0]
old = B.scatter([], [], s=12, color=C["red"], zorder=4)
B.set(
    xlim=(-10, 25),
    ylim=(-0.03, 1.12),
    xlabel="slope [deg]",
    ylabel="slip [-]",
    title="Slip expected on every slope",
)
B.legend(loc="upper left", fontsize=7.5)
D.axhline(LIM, color=C["light"], lw=0.8)
[D.axvline(c * DS, color=C["red"], lw=0.7, ls=":") for c in cps if c <= N0]
t15 = np.array([np.interp(15, GRID, real[k]) for k in soil])
D.plot(x[: N0 + 1], t15[: N0 + 1], color="k", lw=1.2)
l15 = D.plot([], [], color=C["blue"])[0]
r15 = D.plot([], [], color=C["gold"], ls="--", lw=1.2)[0]
D.set(
    xlim=(0, N0 * DS),
    ylim=(-0.03, 1.12),
    xlabel="distance driven [m]",
    title="Slip expected on 15 deg (black: truth)",
)
R_, L_ = 0.9, 3.2  # rover drawn about three times its size
j15 = np.argmin(abs(G_ - 15))


def draw(n):
    i = n * STEP
    c, sn = np.cos(np.radians(a[i])), np.sin(np.radians(a[i]))
    T = np.array([[c, -sn], [sn, c]])
    o = np.array([x[i], z[i]])
    body.set_xy(
        np.array(
            [
                [-0.75, 1.0],
                [0.75, 1.0],
                [0.75, 1.75],
                [0.2, 1.75],
                [0.2, 2.6],
                [0.05, 2.6],
                [0.05, 1.75],
                [-0.75, 1.75],
            ]
        )
        * [L_ / 1.5, 1]
        @ T.T
        + o
    )
    th = np.linspace(0, 2 * np.pi, 25)
    ph = -x[i] / max(1 - s[i], 0.05) / R_ * 0.5
    seg = []
    for w, dx in zip(wh, (-L_ / 2, L_ / 2)):
        k = T @ [dx, R_]
        w.set_xy(o + k + R_ * np.c_[np.cos(th), np.sin(th)])
        e = 0.75 * R_ * np.array([np.cos(ph), np.sin(ph)])
        seg += [o + k - e, o + k + e, [np.nan, np.nan]]
    sp.set_data(*np.array(seg).T)
    x0 = max(0, x[i] - 30)
    zc = np.interp(np.linspace(x0, x0 + 85, 40), x, z).mean()
    A.set(xlim=(x0, x0 + 85), ylim=(zc - 7, zc + 8))
    note.set_text(f"{x[i]:.0f} m driven,  slope {a[i]:.0f} deg,  slip {100 * s[i]:.0f} %")
    (m, q), r, _ = hist[n]
    band[0].remove()
    band[0] = B.fill_between(
        G_,
        np.clip(m - 1.96 * q, 0, 1.1),
        np.clip(m + 1.96 * q, 0, 1.1),
        color=C["blue"],
        alpha=0.18,
        lw=0,
    )
    true.set_data(GRID, real[soil[i]])
    flt.set_data(G_, m)
    reg.set_data(G_, r)
    k0 = max(0, i - 20)
    old.set_offsets(np.c_[a[k0 : i + 1], y[k0 : i + 1]])
    old.set_alpha(np.linspace(0.1, 1, i + 1 - k0))
    l15.set_data(x[: i + 1 : STEP], [h[0][0][j15] for h in hist[: n + 1]])
    r15.set_data(x[: i + 1 : STEP], [h[1][j15] for h in hist[: n + 1]])


if __name__ == "__main__":
    movie(f"{F}/traverse.gif", fig, draw, N0 // STEP + 1, fps=12, colors=80)
