"""3단계: 수치 기법을 '적용 전후'로 비교합니다.

1) BGK: 매일 관측 낙인을 연속 관측 계산으로 근사할 때 생기는 오차와, 배리어를 옮겨 줄인 뒤의 오차
2) Rannacher: 평가일 직전 감마가 크랭크-니콜슨에서 진동하는 문제와 보정 후
3) 민감도: FDM 격자값 vs MC 재계산(같은 난수 / 다른 난수, 가격 변화 폭)
4) 분산감소: 표준오차·계산시간·효율
5) 스트레스·시나리오
결과: reports/numerics.json, reports/figures/*.png
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from plotstyle import C1, C2, C3, C4, SUB, plt  # noqa: E402

from elsval import analytic, fdm, mc  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

FIG = ROOT / "reports/figures"
m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
N = e.notional
REF = dict(nodes_to_barrier=480, steps_per_day=8, rannacher="all", cell_avg=True)
FAST = dict(nodes_to_barrier=240, steps_per_day=4, rannacher="all", cell_avg=True)
out = {}
dt = 1 / e.days_per_year

# ---------------------------------------------------------------- 1. BGK
bgk = []
for vol in (0.15, 0.22, 0.30):
    mv = m.bumped(vol=vol)
    daily = fdm.price_els(e, mv, **REF).price
    cont = fdm.price_els(e, mv, monitoring="continuous", **REF).price
    Bs = analytic.bgk_shift(e.ki_barrier, vol, dt)
    shifted = fdm.price_els(e.with_(ki_barrier=Bs), mv, monitoring="continuous", **REF).price
    row = {"vol": vol, "daily": daily, "continuous": cont, "bgk_barrier_pct": 100 * Bs,
           "continuous_bgk": shifted, "err_before": cont - daily, "err_after": shifted - daily}
    bgk.append(row)
    print("BGK", row)
mcd = mc.price_els(e, m, n_paths=2_000_000, seed=31, antithetic=True, control=True)
mcc = mc.price_els(e, m, n_paths=2_000_000, seed=31, antithetic=True, control=True, monitoring="continuous")
out["bgk"] = {"fdm": bgk, "mc_daily": [mcd.price, mcd.stderr], "mc_continuous": [mcc.price, mcc.stderr]}

# ---------------------------------------------------------------- 2. Rannacher (1차 평가일 하루 전 감마)
stop = e.obs_days[0] - 1
ran = {}
for label, kw in [("크랭크-니콜슨만", dict(rannacher="none")), ("크랭크-니콜슨 + Rannacher", dict(rannacher="obs"))]:
    f = fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=1, stop_day=stop, **kw)
    S, d, g = f.greeks()
    sel = (S > 80) & (S < 100)
    ran[label] = {"S": S[sel].tolist(), "gamma": g[sel].tolist(), "delta": d[sel].tolist(),
                  "gamma_min": float(g[sel].min()), "gamma_max": float(g[sel].max()),
                  "price_at_90": float(np.interp(90, f.grid.S, f.V[:, 0]))}
    print("Rannacher", label, ran[label]["gamma_min"], ran[label]["gamma_max"])
fine = fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=32, stop_day=stop, rannacher="obs")
S, d, g = fine.greeks()
sel = (S > 80) & (S < 100)
ran["기준(하루 32단계)"] = {"S": S[sel].tolist(), "gamma": g[sel].tolist()}
out["rannacher"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("S", "gamma", "delta")}
                    for k, v in ran.items() if "gamma_min" in v}   # 기준 곡선은 그림용. 정확도 비교는 run_rannacher_accuracy.py

# ---------------------------------------------------------------- 3. 민감도 (델타·감마·베가)
def fdm_greeks(spot):
    mk = m.bumped(spot=spot)
    f = fdm.price_els(e, mk, **REF)
    S, dl, gm = f.greeks()
    j = f.grid.j0 - 1
    up = fdm.price_els(e, mk.bumped(vol=mk.vol + 0.01), **REF).price
    dn = fdm.price_els(e, mk.bumped(vol=mk.vol - 0.01), **REF).price
    return {"price": f.price, "delta": float(dl[j]), "gamma": float(gm[j]), "vega_1pct": (up - dn) / 2}


def mc_greeks(spot, h_rel, crn, rep, n=100_000):
    h = spot * h_rel
    s = 1000 + rep * 3
    seeds = (s, s, s) if crn else (s, s + 1, s + 2)
    v0 = mc.price_els(e, m.bumped(spot=spot), n_paths=n, seed=seeds[0]).price
    vu = mc.price_els(e, m.bumped(spot=spot + h), n_paths=n, seed=seeds[1]).price
    vd = mc.price_els(e, m.bumped(spot=spot - h), n_paths=n, seed=seeds[2]).price
    vv_u = mc.price_els(e, m.bumped(spot=spot, vol=m.vol + 0.01), n_paths=n, seed=seeds[1]).price
    vv_d = mc.price_els(e, m.bumped(spot=spot, vol=m.vol - 0.01), n_paths=n, seed=seeds[2]).price
    return (vu - vd) / (2 * h), (vu - 2 * v0 + vd) / h**2, (vv_u - vv_d) / 2


greeks = []
REPS = 10
for spot in (100.0, 55.0):
    ref = fdm_greeks(spot)
    print("FDM greeks", spot, ref)
    for crn in (True, False):
        for h_rel in (0.01, 0.05):
            t0 = time.perf_counter()
            res = np.array([mc_greeks(spot, h_rel, crn, r) for r in range(REPS)])
            row = {"spot": spot, "crn": crn, "bump": h_rel, "fdm": ref,
                   "delta_mean": res[:, 0].mean(), "delta_sd": res[:, 0].std(ddof=1),
                   "gamma_mean": res[:, 1].mean(), "gamma_sd": res[:, 1].std(ddof=1),
                   "vega_mean": res[:, 2].mean(), "vega_sd": res[:, 2].std(ddof=1),
                   "seconds": time.perf_counter() - t0}
            greeks.append(row)
            print("MC greeks", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "fdm"})
out["greeks"] = greeks

f0 = fdm.price_els(e, m, **REF)

# ---------------------------------------------------------------- 4. 분산감소
vr = []
for a_, c_ in [(False, False), (True, False), (False, True), (True, True)]:
    r = mc.price_els(e, m, n_paths=400_000, seed=77, antithetic=a_, control=c_)
    vr.append({"antithetic": a_, "control": c_, "price": r.price, "stderr": r.stderr, "seconds": r.seconds})
base = vr[0]
for r in vr:
    r["variance_ratio"] = (base["stderr"] / r["stderr"]) ** 2
    r["efficiency"] = (base["stderr"] ** 2 * base["seconds"]) / (r["stderr"] ** 2 * r["seconds"])
    print("VR", r)
out["variance_reduction"] = vr

# 같은 정확도(표준오차 0.5원)까지 걸리는 시간: MC는 1/√n, FDM은 기준값까지의 차이
out["speed"] = {"fdm_ref_seconds": f0.seconds,
                "fdm_fast": (lambda f: {"price": f.price, "seconds": f.seconds})(fdm.price_els(e, m, **FAST))}

# ---------------------------------------------------------------- 5. 스트레스·시나리오
base_p = fdm.price_els(e, m, **FAST).price
sc = []
def add(name, mk=None, ts=None):  # noqa: E302
    p = fdm.price_els(ts or e, mk or m, **FAST).price
    sc.append({"scenario": name, "price": p, "change": p - base_p, "change_pct": 100 * (p - base_p) / N})
    print("SC", sc[-1])
add("기준")
for s in (-10, -20, -30, -40):
    add(f"기초자산 {s}%", m.bumped(spot=m.spot * (1 + s / 100)))
for dv in (+0.05, -0.05):
    add(f"변동성 {dv*100:+.0f}%p", m.bumped(vol=m.vol + dv))
for dr in (+0.01, -0.01):
    add(f"금리 평행이동 {dr*1e4:+.0f}bp", m.bumped(rate_shift=dr))
for dq in (+0.01, -0.01):
    add(f"배당수익률 {dq*100:+.0f}%p", m.bumped(div=m.div + dq))
add("복합: 기초자산 −30% & 변동성 +10%p", m.bumped(spot=70.0, vol=m.vol + 0.10))
out["scenarios"] = sc

spots = [60, 70, 80, 90, 100, 110, 120]
vols = [0.15, 0.20, 0.25, 0.30, 0.35]
grid = np.array([[fdm.price_els(e, m.bumped(spot=float(s), vol=v), **FAST).price for s in spots] for v in vols])
out["heatmap"] = {"spots": spots, "vols": vols, "prices": grid.tolist()}
fig, ax = plt.subplots(figsize=(7.5, 3.6))
im = ax.imshow(grid / N * 100, cmap="RdBu", aspect="auto", origin="lower", vmin=60, vmax=110)
ax.set_xticks(range(len(spots)), [str(s) for s in spots])
ax.set_yticks(range(len(vols)), [f"{v:.0%}" for v in vols])
for i in range(len(vols)):
    for j in range(len(spots)):
        ax.text(j, i, f"{grid[i, j]/N*100:.1f}", ha="center", va="center", fontsize=8,
                color="white" if abs(grid[i, j] / N * 100 - 85) > 18 else "black")
ax.set_xlabel("오늘 기초자산 가격 (최초기준가 100, 낙인 전)")
ax.set_ylabel("변동성")
ax.set_title("기초자산·변동성이 바뀔 때 ELS 가격 (액면 대비 %)")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(FIG / "scenario_heatmap.png")

(ROOT / "reports/numerics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
subprocess.run([sys.executable, str(ROOT / "scripts/fig_fdm_profiles.py")], check=True)
print("done")
