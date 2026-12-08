"""1단계: 부품 검증(검증 사다리).

내 엔진(공식·FDM·MC)이 단순한 상품에서 QuantLib과 맞는지 먼저 확인합니다.
차이가 허용범위를 넘으면 REVIEW로 표시하고, 원인을 확인하는 추가 계산을 같이 남깁니다.
결과: reports/validation.json
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elsval import analytic, fdm, mc, qlref  # noqa: E402
from elsval.market import Market, ZeroCurve, load_market_raw, market_from_raw  # noqa: E402

m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
rows = []


def add(group, item, mine, ref, tol, note="", kind="abs", se=None):
    diff = mine - ref
    if kind == "z":
        ok = abs(diff / se) <= tol
        tol_s = f"|차이| ≤ {tol}×표준오차({se:.4f})"
    else:
        ok = abs(diff) <= tol
        tol_s = f"|차이| ≤ {tol:g}"
    rows.append({"group": group, "item": item, "mine": mine, "ref": ref, "diff": diff,
                 "tolerance": tol_s, "status": "PASS" if ok else "REVIEW", "note": note})


# ------------------------------------------------ A. 금리커브 입력 대조
today, h = qlref.setup(m, "matched")
for t in (0.25, 0.5, 1.0, 3.0):
    add("A. 할인계수", f"DF({t}년) · 하루 간격 할인계수로 전달", float(m.curve.df(t)), h.discount(t), 1e-6,
        "" if (t * 365).is_integer() else "커브 꺾이는 점(노드)이 하루 간격 두 점 사이에 있어 그 사이 보간 방식 차이만큼(1e-7) 남음")
_, h2 = qlref.setup(m, "tenor_dates")
for t in (0.25, 0.5):
    add("A. 할인계수", f"DF({t}년) · 만기를 날짜로 반올림해 제로금리 노드로 전달", float(m.curve.df(t)), h2.discount(t), 1e-6,
        f"노드가 {round(t*365)}일 = {round(t*365)/365:.5f}년에 놓여 보간 구간이 조금 달라짐(날짜 반올림). 가격 영향은 미미")
_, h3 = qlref.setup(m, "annual_comp")
add("A. 할인계수", "DF(3년) · 제로금리를 연복리로 잘못 전달", float(m.curve.df(3.0)), h3.discount(3.0), 1e-6,
    "복리 관행 불일치(연속 vs 연복리). 같은 2.72%라도 할인계수가 달라짐 → 입력 관행을 맞춰야 함")

# ------------------------------------------------ B. 유럽형 옵션
for T in (1.0, 3.0):
    r = m.curve.flat_equivalent(T)
    for kind in ("call", "put"):
        ql_px = qlref.european(m, 100, T, kind, h).NPV()
        add("B. 유럽형 옵션", f"{kind} K=100 T={T:g} · 블랙숄즈 공식", analytic.bs_price(100, 100, T, r, m.div, m.vol, kind), ql_px, 1e-8,
            "커브가 있어도 유럽형은 만기 등가금리 하나로 정확히 같음")
        add("B. 유럽형 옵션", f"{kind} K=100 T={T:g} · 내 FDM(커브)", fdm.price_european(100, 100, T, m, kind).price, ql_px, 1e-3)
        res = mc.price_european(100, 100, T, m, kind, n_paths=400_000, seed=7)
        add("B. 유럽형 옵션", f"{kind} K=100 T={T:g} · 내 MC 40만 경로", res.price, ql_px, 3, kind="z", se=res.stderr)  # noqa
    c = fdm.price_european(100, 100, T, m, "call").price
    p = fdm.price_european(100, 100, T, m, "put").price
    add("B. 유럽형 옵션", f"풋-콜 패리티 T={T:g} · 내 FDM: C − P vs S·e^(−qT) − K·DF", c - p,
        100 * math.exp(-m.div * T) - 100 * float(m.curve.df(T)), 1e-3)

# ------------------------------------------------ C. 연속 관측 하방 낙인 풋
for T in (1.0, 3.0):
    r = m.curve.flat_equivalent(T)
    flat = Market(m.spot, ZeroCurve((T,), (r,)), m.vol, m.div)
    a_mine = analytic.down_in_put(100, 100, 70, T, r, m.div, m.vol)
    add("C. 낙인 풋(연속)", f"K=100 H=70 T={T:g} · 내 공식 vs QuantLib 공식", a_mine,
        qlref.down_in_put(m, 100, 70, T, qlref.flat_handle(r)).NPV(), 1e-8)
    add("C. 낙인 풋(연속)", f"K=100 H=70 T={T:g} · 내 FDM(단일금리) vs 공식", fdm.price_down_in_put(100, 100, 70, T, flat).price, a_mine, 5e-4)
    own_curve = fdm.price_down_in_put(100, 100, 70, T, m, nodes_to_barrier=300, steps_per_day=4).price
    ql_default = qlref.down_in_put(m, 100, 70, T, h, "fd", (800, 1500)).NPV()
    add("C. 낙인 풋(연속)", f"K=100 H=70 T={T:g} · 내 FDM(커브) vs QuantLib FD(커브, 격자 800×1500)", own_curve, ql_default, 5e-4,
        "원인 확인은 아래 두 줄")
    g1 = qlref.down_in_put(m, 100, 70, T, h, "fd", (1600, 3000)).NPV()
    g2 = qlref.down_in_put(m, 100, 70, T, h, "fd", (3200, 6000)).NPV()
    rich = 2 * g2 - g1
    add("C. 낙인 풋(연속)", f"T={T:g} · 내 FDM(커브) vs QuantLib FD 격자 2배씩 늘려 외삽(2×g₃₂₀₀ − g₁₆₀₀)", own_curve, rich, 5e-4,
        f"QuantLib FD: 800격자 {ql_default:.5f} → 1600 {g1:.5f} → 3200 {g2:.5f}. 격자 2배마다 차이가 절반 → QuantLib 쪽 격자 오차")
    ql_flat = qlref.down_in_put(m, 100, 70, T, qlref.flat_handle(r), "fd", (3200, 6000)).NPV()
    own_flat = fdm.price_down_in_put(100, 100, 70, T, flat, nodes_to_barrier=300, steps_per_day=4).price
    add("C. 낙인 풋(연속)", f"T={T:g} · 커브 효과(커브 − 단일금리) 내 FDM vs QuantLib FD", own_curve - own_flat, g2 - ql_flat, 2e-4,
        "격자 오차는 서로 상쇄되고 '금리커브를 반영한 효과'만 남김")

# ------------------------------------------------ D. 매일 종가 관측 낙인 풋 (QuantLib에 같은 상품 없음 → 내 엔진끼리 + BGK)
for T in (1.0, 3.0):
    r = m.curve.flat_equivalent(T)
    f_d = fdm.price_down_in_put(100, 100, 70, T, m, "daily_close", nodes_to_barrier=300, steps_per_day=4).price
    res = mc.price_down_in_put(100, 100, 70, T, m, "daily_close", n_paths=400_000, seed=11)
    add("D. 낙인 풋(매일 관측)", f"K=100 H=70 T={T:g} · 내 FDM vs 내 MC 40만 경로", f_d, res.price, 3, kind="z", se=res.stderr,
        note="QuantLib에는 일별 관측 배리어 해석 엔진이 없어 서로 다른 두 방법끼리 교차검증")
    Hs = analytic.bgk_shift(70, m.vol, 1 / 252)
    add("D. 낙인 풋(매일 관측)", f"T={T:g} · 내 FDM vs BGK 보정 공식(배리어 70 → {Hs:.3f})", f_d,
        analytic.down_in_put(100, 100, Hs, T, r, m.div, m.vol), 0.01, "BGK는 근사식이라 허용범위를 넓게 둠. 커브 vs 단일금리 차이도 포함")

out = {"rows": rows, "n_pass": sum(r["status"] == "PASS" for r in rows), "n_review": sum(r["status"] == "REVIEW" for r in rows)}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
for r in rows:
    print(f"{r['status']:6} {r['group']:14} {r['item'][:70]:70} mine={r['mine']:.6f} ref={r['ref']:.6f} diff={r['diff']:+.2e}")
print(out["n_pass"], "PASS /", out["n_review"], "REVIEW")
