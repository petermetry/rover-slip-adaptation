import json, numpy as np
from plotstyle import *
from run import *

F = os.path.join(here, "..", "figures")
R = json.load(open(f"{OUT}/results.json"))
Z = np.load(f"{OUT}/banks.npz")
short = {
    "offline average": "offline average",
    "regression, no forgetting": "regression",
    "regression, forgetting": "regression + forgetting",
    "regression + change detection": "regression + change detection",
    "soil-bank Bayes filter": "soil-bank filter",
}
col = dict(zip(short, (C["grey"], C["purple"], C["gold"], C["orange"], C["blue"])))

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
sl = np.arange(-10, 26, 1.25)
for (k, s), c, ls in zip(SOILS.items(), (C["blue"], C["orange"], C["green"], C["purple"]), LS):
    ax[0].plot(sl, Wheel().slip_curve(s, sl)[0], ls=ls, color=c, label=k)
ax[0].axhline(0.95, color=C["light"], lw=0.8)
ax[0].text(-10, 0.965, "wheel digs in", color="#555", fontsize=8)
ax[0].set(
    xlabel="slope [deg]",
    ylabel="slip [-]",
    title="Same slope, very different slip",
    ylim=(-0.02, 1.05),
)
ax[0].legend(loc=(0.02, 0.45))
ax[1].plot(GRID, Z["train"][::8].T, color=C["light"], lw=0.6)
ax[1].plot(GRID, Z["train"].mean(0), color=C["grey"], lw=2.2)
ax[1].text(27, 0.52, "average", color="#555", ha="right", fontsize=8)
ax[1].set(
    xlabel="slope [deg]",
    title="Pre-training bank: 50 of 400 random soils",
    ylim=(-0.02, 1.05),
    xlim=(-12, 28),
)
[letter(a, s) for a, s in zip(ax, "ab")]
fig.savefig(f"{F}/slip_curves.png")
plt.close(fig)

rng = np.random.default_rng(107)
real = Z["model_mismatch"]
a, s, y, soil, cps = traverse(rng, real)
d = np.arange(len(a)) * DS
B = Basis(Z["train"])
fig, ax = plt.subplots(3, 1, figsize=(7.2, 5), sharex=True, height_ratios=(1, 1.2, 1.6))
ax[0].plot(d, a, color=C["grey"])
ax[0].set(ylabel="slope [deg]", title="Terrain driven")
ax[1].plot(d, y, ".", ms=2.5, color=C["light"])
ax[1].plot(d, s, color="k", lw=1)
ax[1].set(ylabel="slip [-]", title="Measured (dots) and true (line) slip under the wheels")
true = np.array([np.interp(15, GRID, real[k]) for k in soil])
ax[2].plot(d, true, "k", lw=1.2)
ax[2].text(d[-1] + 2, true[-1], "truth", va="center", fontsize=8)
for n, dy in (("regression, forgetting", 0), ("soil-bank Bayes filter", 0)):
    M = make(Z["train"], B)[n]()
    p = []
    for i in range(len(a)):
        p.append(M.predict(np.array([15.0])))
        M.update(a[i], y[i])
    m = np.array([q[0][0] for q in p])
    ax[2].plot(d, m, color=col[n], ls="-" if "bank" in n else "--", label=short[n])
    if "bank" in n:
        q = np.array([q[1][0] for q in p])
        ax[2].fill_between(d, m - 1.96 * q, m + 1.96 * q, color=col[n], alpha=0.15, lw=0)
for x in ax:
    [x.axvline(c * DS, color=C["red"], lw=0.7, ls=":") for c in cps]
ax[2].set(
    xlabel="distance driven [m]",
    ylabel="slip at 15 deg [-]",
    title="Prediction for a 15 deg slope the rover has not reached yet",
    ylim=(-0.05, 1.4),
    xlim=(0, 300),
)
ax[2].legend(ncol=2, loc="upper left")
[letter(x, s) for x, s in zip(ax, "abc")]
fig.savefig(f"{F}/traverse.png")
plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), width_ratios=(1.2, 1, 1))
lag = np.arange(0, 60, 5) * DS + 1.25
r = R["results"]["model mismatch"]
for i, n in enumerate(short):
    ax[0].plot(lag, r[n]["by_lag"], marker=MK[i], ls=LS[i], color=col[n], label=short[n], ms=3)
ax[0].set(
    xlabel="distance since soil change [m]",
    ylabel="slip error, RMS [-]",
    ylim=(0, 0.42),
    title="Error after a soil change",
)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
for j, (k, lab) in enumerate((("missed", "missed dig-ins"), ("false_alarm", "false alarms"))):
    for i, n in enumerate(short):
        ax[1].plot(
            100 * r[n][k],
            -i - 0.35 * j + 0.17,
            MK[i],
            color=col[n],
            mfc=col[n] if j == 0 else "w",
            ms=5,
        )
ax[1].set(
    yticks=-np.arange(5),
    yticklabels=["average", "regr.", "forget", "change", "bank"],
    xlabel="cases [%]",
    title="Filled: missed, open: false",
    ylim=(-4.6, 0.6),
)
v = R["sweep"]["bank_size"]
ax[2].plot([int(k) for k in v], list(v.values()), "o-", color=C["blue"])
ax[2].set(
    xscale="log",
    xticks=[25, 50, 100, 200, 400],
    xticklabels=["25", "50", "100", "200", "400"],
    xlabel="soils in the bank",
    ylabel="RMS error [-]",
    title="100 soils are enough",
)
ax[2].minorticks_off()
ax[2].set_ylim(0.09, 0.15)
[letter(a, s) for a, s in zip(ax, "abc")]
fig.savefig(f"{F}/comparison.png")
