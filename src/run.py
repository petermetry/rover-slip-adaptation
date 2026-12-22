import json, os, time
import numpy as np
from scipy.stats import norm
from terramechanics import *
from predictors import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
NOISE, DS = 0.035, 0.5  # 1-sigma slip noise per 0.5 m sample (visual vs wheel odometry)


def bank(n, seed, mismatch=0.0):
    """n curves on GRID.  mismatch adds a smooth multiplicative model error for the 'real' soils."""
    rng, w = np.random.default_rng(seed), Wheel()
    C = []
    for _ in range(n):
        c = np.interp(GRID, GRID[::4], w.slip_curve(random_soil(rng), GRID[::4])[0])
        if mismatch:
            c = np.clip(
                c * np.exp(mismatch * rng.normal() + 0.5 * mismatch * rng.normal() * (GRID / 15))
                + 0.3 * mismatch * rng.normal() * 0.1,
                0,
                0.95,
            )
        C.append(c)
    return np.array(C)


def slope_profile(n, rng):
    x = np.arange(n) * DS
    a = 6 + sum(
        rng.uniform(1.5, 4.5) * np.sin(2 * np.pi * x / L + rng.uniform(0, 6.3))
        for L in (17, 37, 83)
    )
    return np.clip(a, -10, 24)


def traverse(rng, real, seg=(60, 200), n=600):
    """600 samples (300 m); soil changes every 30-100 m."""
    a, k, soil, cps = slope_profile(n, rng), 0, np.zeros(n, int), []
    while k < n:
        L = rng.integers(*seg)
        soil[k : k + L] = rng.integers(len(real))
        cps.append(k)
        k += L
    s = np.array([np.interp(a[i], GRID, real[soil[i]]) for i in range(n)])
    a = np.where(s > 0.8, a * 0.4, a)
    s = np.array([np.interp(a[i], GRID, real[soil[i]]) for i in range(n)])  # driver backs off
    return a, s, np.clip(s + NOISE * rng.normal(size=n), 0, 1), soil, cps[1:]


def make(train, B):
    return {
        "offline average": lambda: Offline(train),
        "regression, no forgetting": lambda: BLR(B, NOISE),
        "regression, forgetting": lambda: BLR(B, NOISE, 0.95),
        "regression + change detection": lambda: ChangePoint(B, NOISE),
        "soil-bank Bayes filter": lambda: SoilBank(train, NOISE),
    }


TEST = np.array([4.0, 8.0, 12.0, 16.0, 20.0])
LIM = 0.6


def evaluate(train, real, ntrav, seed):
    B = Basis(train)
    mk = make(train, B)
    names = list(mk)
    acc = {
        k: dict(se=[], next=[], cov=[], nll=[], lag=[], p=[], dig=[], t=0.0, n=0, delay=[], false=0)
        for k in names
    }
    tr = []
    for q in range(ntrav):
        rng = np.random.default_rng(seed + q)
        a, s, y, soil, cps = traverse(rng, real)
        last = np.zeros(len(a), int)
        c0 = 0
        for i in range(len(a)):
            if i in cps:
                c0 = i
            last[i] = i - c0
        for k in names:
            M = mk[k]()
            A = acc[k]
            t = time.perf_counter()
            e = np.zeros((len(a), len(TEST)))
            nx = np.zeros(len(a))
            for i in range(len(a)):
                m, sd = M.predict(np.append(TEST, a[i]))
                true = np.interp(TEST, GRID, real[soil[i]])
                e[i] = m[:-1] - true
                nx[i] = m[-1] - s[i]
                if i % 5 == 0:
                    z = (true - m[:-1]) / np.sqrt(np.maximum(sd[:-1] ** 2 - NOISE**2, 1e-4) + 0.0)
                    A["cov"].append(np.abs(z) < 1.96)
                    pr = (
                        M.prob_above(TEST, LIM)
                        if hasattr(M, "prob_above")
                        else 1
                        - norm.cdf(
                            (LIM - m[:-1]) / np.sqrt(np.maximum(sd[:-1] ** 2 - NOISE**2, 1e-4))
                        )
                    )
                    A["p"].append(pr)
                    A["dig"].append(true > LIM)
                M.update(a[i], y[i])
            A["t"] += time.perf_counter() - t
            A["n"] += len(a)
            A["se"].append((e**2).mean(1))
            A["next"].append(nx**2)
            A["lag"].append(last)
            if hasattr(M, "alarms"):
                al = np.array(M.alarms)
                for c, d in zip(cps, cps[1:] + [len(a)]):
                    h = al[(al > c) & (al <= d)]
                    A["delay"].append(h[0] - c if len(h) else np.nan)
                first = al[al <= (cps[0] if cps else len(a))]
                A["false"] += len(first)
            if q == 0:
                tr.append((k, e))
    out = {}
    for k, A in acc.items():
        se, lag, p, dig = (
            np.concatenate(A["se"]),
            np.concatenate(A["lag"]),
            np.concatenate(A["p"]),
            np.concatenate(A["dig"]),
        )
        fl = p > 0.2
        out[k] = dict(
            rmse=float(np.sqrt(se.mean())),
            rmse_next=float(np.sqrt(np.concatenate(A["next"]).mean())),
            coverage95=float(np.concatenate(A["cov"]).mean()),
            brier=float(((p - dig) ** 2).mean()),
            missed=float((~fl & dig).sum() / dig.sum()),
            false_alarm=float((fl & ~dig).sum() / (~dig).sum()),
            us_per_step=1e6 * A["t"] / A["n"],
            by_lag=[float(np.sqrt(se[(lag >= i) & (lag < i + 5)].mean())) for i in range(0, 60, 5)],
            delay_median=float(np.nanmedian(A["delay"])) if A["delay"] else None,
            undetected=float(np.isnan(A["delay"]).mean()) if A["delay"] else None,
            false_alarms_first_segment=A["false"] / ntrav if A["delay"] else None,
        )
    return out


if __name__ == "__main__":
    t = time.time()
    train = bank(400, 1)
    print("bank", time.time() - t)
    real = {"same family": bank(200, 2), "model mismatch": bank(200, 3, 0.25)}
    R = {k: evaluate(train, v, 60, 100) for k, v in real.items()}
    # sensitivity
    sw = {}
    B = Basis(train)
    for nm, vals, f in (
        ("hazard", (1e-4, 1e-3, 1e-2, 5e-2), lambda v: SoilBank(train, NOISE, hazard=v)),
        ("forget", (0.8, 0.9, 0.95, 0.98, 0.995), lambda v: BLR(B, NOISE, v)),
        ("bank_size", (25, 50, 100, 200, 400), lambda v: SoilBank(train[:v], NOISE)),
    ):
        g = globals()["make"]
        sw[nm] = {}
        for v in vals:
            globals()["make"] = lambda tr, BB, v=v, f=f: {"m": lambda: f(v)}
            sw[nm][str(v)] = evaluate(train, real["model mismatch"], 20, 900)["m"]["rmse"]
        globals()["make"] = g
    np.savez_compressed(
        f"{OUT}/banks.npz", train=train, **{k.replace(" ", "_"): v for k, v in real.items()}
    )
    json.dump(
        dict(results=R, sweep=sw, noise=NOISE, traverses=60),
        open(f"{OUT}/results.json", "w"),
        indent=1,
    )
    for k, r in R.items():
        print(k)
        [
            print("  %-32s" % n, {a: round(b, 3) for a, b in v.items() if isinstance(b, float)})
            for n, v in r.items()
        ]
    print(sw, time.time() - t)
