"""How the wheel-soil model and the filter work.  Writes ../figures/wheel.png and ../figures/filter.png."""

import sys
from plotstyle import *
from run import *

F = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures")
Z = np.load(f"{OUT}/banks.npz")


def stresses(w, soil, s, th1, m=60):
    """Normal and shear stress along the contact; the same formulas as Wheel.forces."""
    thm, th = (w.a0 + w.a1 * s) * th1, np.linspace(0, th1, m)
    k = (soil["kc"] / w.b + soil["kphi"]) * w.r ** soil["n"]
    te = th1 - th / thm * (th1 - thm)
    lift = lambda q: np.clip(np.cos(q) - np.cos(th1), 0, None) ** soil["n"]
    sig = k * np.where(th >= thm, lift(th), lift(te))
    j = w.r * ((th1 - th) - (1 - s) * (np.sin(th1) - np.sin(th)))
    return (
        th,
        sig,
        (soil["c"] + sig * np.tan(np.radians(soil["phi"])))
        * (1 - np.exp(-np.clip(j, 0, None) / soil["K"])),
    )


w, soil = Wheel(), SOILS["lunar nominal"]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), width_ratios=(1, 1, 1.2))
for a, s in zip(ax, (0.1, 0.6)):
    th1, dp, _ = w.equilibrium(soil, s, w.W)
    th, sig, tau = stresses(w, soil, s, th1)
    q = np.linspace(0, 2 * np.pi, 200)
    R, h = 100 * w.r, 100 * w.r * np.cos(th1)
    a.fill_between([-22, R * np.sin(th1)], [-h + 0, -h + 0], -32, color="#E3DACB", lw=0)
    a.fill_between([-22, 24], -h, -32, color="#E3DACB", lw=0)
    a.fill(R * np.cos(q), R * np.sin(q), fc="w", ec="k", lw=1.4, zorder=2)
    P0 = R * np.c_[np.sin(th), -np.cos(th)]
    k = 13 / 16e3
    P1 = P0 + (sig * k)[:, None] * np.c_[np.sin(th), -np.cos(th)]
    P2 = P0 + (tau * k)[:, None] * np.c_[np.sin(th), -np.cos(th)]
    a.fill(*np.r_[P0, P1[::-1]].T, color=C["blue"], alpha=0.35, lw=0, zorder=3)
    a.plot(*P1.T, color=C["blue"], lw=1.2, zorder=4)
    a.plot(*P2.T, color=C["orange"], lw=1.4, ls="--", zorder=5)
    a.annotate("", (9, -4), (0, -4), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2), zorder=6)
    a.text(-1, -4, "drives", fontsize=7.5, ha="right", va="center")
    a.set(
        xlim=(-14, 18),
        ylim=(-31, 3),
        aspect="equal",
        title=f"Slip {100 * s:.0f} %: pull {dp:.0f} N",
    )
    noaxis(a)
    print(
        "slip",
        s,
        "entry angle",
        np.degrees(th1).round(1),
        "pull",
        dp.round(2),
        "max sigma kPa",
        (sig.max() / 1e3).round(1),
    )
ax[0].text(-13.5, -26, "normal stress", color=C["blue"], fontsize=8)
ax[0].text(-13.5, -29.5, "shear stress (dashed)", color=C["orange"], fontsize=8)
S = np.linspace(0.01, 0.95, 40)
for (n, q), c, ls in zip(SOILS.items(), (C["blue"], C["orange"], C["green"], C["purple"]), LS):
    d = [w.equilibrium(q, s, w.W * np.cos(np.radians(10)))[1] for s in S]
    ax[2].plot(S, d, color=c, ls=ls, label=n)
need = w.W * np.sin(np.radians(10))
ax[2].axhline(need, color="k", lw=0.8)
ax[2].text(0.98, need - 0.6, "10 deg slope", fontsize=7.5, ha="right", va="top")
ax[2].axhline(0, color=C["light"], lw=0.8)
ax[2].set(
    xlabel="slip [-]", ylabel="pull [N]", title="Slip gives pull", ylim=(-12, 38), xlim=(0, 1)
)
ax[2].legend(fontsize=7.5, loc="upper left", ncol=1)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/wheel.png")
plt.close(fig)

# the filter after 0, 2 and 12 measurements on a new soil
real = Z["model_mismatch"]
rng = np.random.default_rng(3)
k = next(
    i
    for i in range(len(real))
    if 0.3 < np.interp(12, GRID, real[i]) < 0.45 and (np.diff(real[i]) > -1e-3).all()
)
sl = np.r_[2.0, 5.0, 3.0, 6.0, 4.0, 7.0, 8.0, 6.5, 7.5, 9.0, 8.0, 9.5]
ym = np.interp(sl, GRID, real[k]) + NOISE * rng.normal(size=len(sl))
M = SoilBank(Z["train"], NOISE)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
for a, n in zip(ax, (0, 2, 12)):
    while (done := getattr(M, "seen", 0)) < n:
        M.update(sl[done], ym[done])
        M.seen = done + 1
    al = np.clip(M.w / M.w.max(), 0.04, 1)
    for i in np.argsort(M.w)[::1]:
        if al[i] > 0.05 or i % 8 == 0:
            a.plot(
                GRID,
                Z["train"][i],
                color=C["blue"] if n else C["light"],
                lw=0.7,
                alpha=0.5 if n == 0 else 0.6 * al[i],
            )
    m, sd = M.predict(GRID)
    a.plot(GRID, real[k], color="k", lw=1.8)
    a.plot(GRID, m, color=C["orange"], lw=1.8, ls="--")
    a.plot(sl[:n], ym[:n], "o", color=C["red"], ms=3.5, zorder=5)
    p = M.prob_above(np.array([15.0]), LIM)[0]
    ne = 1 / (M.w**2).sum()
    a.set(
        xlabel="slope [deg]",
        title=f"{n} measurements, {ne:.0f} soils left" if n else "Before driving, 400 soils",
        xlim=(-10, 26),
        ylim=(-0.03, 1.13),
    )
    a.text(-9, 1.04, f"dig-in at 15 deg: {100 * p:.0f} %", fontsize=8)
    print(
        n,
        "effective soils",
        round(ne, 1),
        "p dig-in at 15",
        round(p, 3),
        "truth",
        np.interp(15, GRID, real[k]).round(2),
    )
ax[0].set_ylabel("slip [-]")
ax[2].text(25.5, 0.02, "black: truth\ndashed: mean of the filter", fontsize=7.5, ha="right")
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/filter.png")
