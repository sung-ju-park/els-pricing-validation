"""2단계: ELS 본 평가와 교차검증.

1) 기준 FDM 값과 MC 값이 표본오차 안에서 맞는지
2) 극한 사례: 답을 공식으로 아는 경우로 계약을 바꿔 엔진이 그 답을 내는지
3) 수렴: 격자·시간간격·경로 수를 늘릴 때 값이 어디로 가는지
결과: reports/els_validation.json, reports/figures/*.png
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


from elsval import fdm, mc  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)
m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
N, P0, T = e.notional, e.initial_price, e.maturity
REF = dict(nodes_to_barrier=480, steps_per_day=8, rannacher="all", cell_avg=True)
out = {}

# ---------------------------------------------------------------- 1. 기준값 교차검증
f_ref = fdm.price_els(e, m, **REF)
mc_ref = mc.price_els(e, m, n_paths=4_000_000, seed=2026, antithetic=True, control=True)
z = (f_ref.price - mc_ref.price) / mc_ref.stderr
out["reference"] = {
    "fdm": f_ref.price, "fdm_seconds": f_ref.seconds, "fdm_nodes": f_ref.extra["nodes"],
    "mc": mc_ref.price, "mc_stderr": mc_ref.stderr, "mc_paths": mc_ref.n_paths, "mc_seconds": mc_ref.seconds,
    "diff": f_ref.price - mc_ref.price, "z": z, "status": "PASS" if abs(z) <= 3 else "REVIEW",
    "redemption_prob": mc_ref.extra["redemption_prob"],
}
print("기준", out["reference"])

# ---------------------------------------------------------------- 2. 극한 사례
limits = []


def lim(name, why, mine, ref, tol, se=None):
    d = mine - ref
    ok = abs(d / se) <= 3 if se else abs(d) <= tol
    limits.append({"case": name, "why": why, "mine": mine, "ref": ref, "diff": d,
                   "tolerance": "|차이| ≤ 3×표준오차" if se else f"|차이| ≤ {tol:g}원",
                   "status": "PASS" if ok else "REVIEW"})
    print(limits[-1]["status"], name, mine, ref, d)


# L1: 조기상환 조건을 아무도 못 넘게, 낙인도 사실상 불가능하게 → 만기에 반드시 원금+18%
e1 = e.with_(strikes=(50.0,) * 6, ki_barrier=0.02)
ans1 = N * (1 + e.coupons[-1]) * float(m.curve.df(T))
lim("L1 FDM: 조기상환 불가·낙인 불가", "만기에 반드시 원금+18%를 받으므로 = 원금×1.18×DF(3년)",
    fdm.price_els(e1, m, nodes_to_barrier=240, steps_per_day=4, s_min=0.5).price, ans1, 0.05)
r1 = mc.price_els(e1, m, n_paths=200_000, seed=3)
lim("L1 MC: 조기상환 불가·낙인 불가", "같은 답 (모든 경로가 같은 금액이라 표준오차 0)", r1.price, ans1, 1e-6)

# L2: 조기상환 없음, 수익 0, 만기 상환조건 100% → ELS = 채권 − 낙인 풋(일별 관측)
e2 = e.with_(strikes=(50.0,) * 5 + (1.0,), coupon_per_year=0.0)
dip_f = fdm.price_down_in_put(m.spot, P0, e.ki_barrier * P0, T, m, "daily_close", nodes_to_barrier=480, steps_per_day=8).price
ans2 = N * float(m.curve.df(T)) - N / P0 * dip_f
lim("L2 FDM: 조기상환·수익 없음", "ELS = 원금×DF − (원금/기준가)×하방 낙인 풋(K=100, H=50, 매일 관측). 낙인 풋은 별도 함수로 계산",
    fdm.price_els(e2, m, **REF).price, ans2, 0.05)
r2 = mc.price_els(e2, m, n_paths=1_000_000, seed=5, antithetic=True)
lim("L2 MC: 조기상환·수익 없음", "같은 관계를 MC로", r2.price, ans2, None, se=r2.stderr)

# L3: 첫날 무조건 낙인(배리어 150%), 조기상환 불가 → 만기에 S_T/S0 를 받음 = 원금 × e^(−qT)
e3 = e.with_(strikes=(50.0,) * 6, ki_barrier=1.5)
r3 = mc.price_els(e3, m, n_paths=1_000_000, seed=9, antithetic=True)
lim("L3 MC: 첫날 낙인·조기상환 불가", "만기에 주가 비율만큼 받으므로 = 원금 × e^(−배당×3년). 배당·할인 처리 확인",
    r3.price, N * math.exp(-m.div * T), None, se=r3.stderr)

# L4: 변동성이 0에 가까우면 → 주가가 선도가격을 따라감: 6개월 선도 = 100·e^{(r−q)0.5} ≥ 90 → 1차에 상환
e4 = e
m4 = m.bumped(vol=0.01)
ans4 = N * (1 + e.coupons[0]) * float(m.curve.df(0.5))
lim("L4 FDM: 변동성≈0(1%)", "1차 평가일 주가가 90%를 거의 확실히 넘으므로 = 원금×1.03×DF(6개월)",
    fdm.price_els(e4, m4, nodes_to_barrier=480, steps_per_day=8).price, ans4, 0.05)
out["limits"] = limits

# ---------------------------------------------------------------- 3. 수렴
nbs = [60, 120, 240, 480, 960]
space = {}
for label, kw in [("셀 평균 + Rannacher", dict(rannacher="all", cell_avg=True)),
                  ("셀 평균 없음", dict(rannacher="all", cell_avg=False))]:
    space[label] = [fdm.price_els(e, m, nodes_to_barrier=nb, steps_per_day=8, **kw).price for nb in nbs]
    print(label, space[label])
spds = [1, 2, 4, 8, 16]
timec = {}
for label, kw in [("크랭크-니콜슨 + Rannacher(매일)", dict(rannacher="all")),
                  ("크랭크-니콜슨 + Rannacher(평가일만)", dict(rannacher="obs")),
                  ("완전 내재", dict(theta=1.0, rannacher="none"))]:
    timec[label] = [fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=s, **kw).price for s in spds]
    print(label, timec[label])
paths = [25_000, 50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000]
mcc = []
for n in paths:
    r = mc.price_els(e, m, n_paths=n, seed=123)
    mcc.append((n, r.price, r.stderr))
    print("mc", n, r.price, r.stderr)
out["convergence"] = {"nodes_to_barrier": nbs, "space": space, "steps_per_day": spds, "time": timec,
                      "mc": mcc, "fdm_ref": f_ref.price}

(ROOT / "reports/els_validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
import make_figures  # noqa: E402,F401  (수렴·상환확률 그림)
print("done")
