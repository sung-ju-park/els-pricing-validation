"""입력 점검: 평가 엔진에 넣기 전에 계약조건과 시장데이터가 말이 되는지 확인합니다.

결과는 지우거나 고치지 않고 단계만 붙여 돌려줍니다.
  ERROR   : 이대로는 평가하면 안 됨 (계산 중단)
  WARNING : 계산은 되지만 결과 해석에 주의
  REVIEW  : 값은 가능하지만 평소 범위를 벗어나 사람이 확인해야 함
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date


@dataclass
class Finding:
    level: str
    field: str
    message: str


def _f(out, level, field, msg):
    out.append(Finding(level, field, msg))


def check_termsheet(ts: dict) -> list[Finding]:
    out: list[Finding] = []
    need = ["notional", "initial_price", "maturity_years", "trading_days_per_year",
            "observation_times", "autocall_strikes", "coupon_per_year", "knock_in_barrier"]
    for k in need:
        if k not in ts:
            _f(out, "ERROR", k, "필수 항목이 없습니다.")
    if any(f.level == "ERROR" for f in out):
        return out

    obs, ks = ts["observation_times"], ts["autocall_strikes"]
    T, dpy = ts["maturity_years"], ts["trading_days_per_year"]
    if ts["notional"] <= 0:
        _f(out, "ERROR", "notional", "명목금액은 0보다 커야 합니다.")
    if ts["initial_price"] <= 0:
        _f(out, "ERROR", "initial_price", "최초기준가는 0보다 커야 합니다.")
    if len(obs) != len(ks):
        _f(out, "ERROR", "autocall_strikes", f"평가일 {len(obs)}개와 상환조건 {len(ks)}개의 개수가 다릅니다.")
    if any(b <= a for a, b in zip(obs, obs[1:])):
        _f(out, "ERROR", "observation_times", "평가일이 순서대로 늘어나지 않거나 같은 날이 겹칩니다.")
    if obs and abs(obs[-1] - T) > 1e-12:
        _f(out, "ERROR", "observation_times", f"마지막 평가일({obs[-1]})이 만기({T})와 다릅니다.")
    for t in obs:
        if abs(t * dpy - round(t * dpy)) > 1e-9:
            _f(out, "WARNING", "observation_times", f"평가일 {t}년이 거래일 격자({dpy}일/년)에 딱 맞지 않아 가장 가까운 날로 반올림됩니다.")
    if any(not (0 < k <= 2) for k in ks):
        _f(out, "ERROR", "autocall_strikes", "상환조건은 최초기준가 대비 0~200% 사이여야 합니다.")
    if any(b > a + 1e-12 for a, b in zip(ks, ks[1:])):
        _f(out, "WARNING", "autocall_strikes", "상환조건이 뒤로 갈수록 높아지는 구간이 있습니다(스텝다운 구조가 아님).")
    B = ts["knock_in_barrier"]
    if not (0 < B < 1):
        _f(out, "ERROR", "knock_in_barrier", "낙인 기준은 최초기준가 대비 0~100% 사이여야 합니다.")
    elif ks and B >= min(ks):
        _f(out, "ERROR", "knock_in_barrier", "낙인 기준이 상환조건보다 같거나 높습니다.")
    c = ts["coupon_per_year"]
    if c < 0:
        _f(out, "ERROR", "coupon_per_year", "수익률이 음수입니다.")
    elif c > 0.3:
        _f(out, "REVIEW", "coupon_per_year", f"연 수익률 {c:.1%}는 평소 범위를 크게 벗어납니다. 입력 단위(%/소수)를 확인하세요.")
    if ts.get("knock_in_monitoring", "daily_close") not in ("daily_close", "continuous"):
        _f(out, "ERROR", "knock_in_monitoring", "낙인 관측 방식은 daily_close 또는 continuous 이어야 합니다.")
    return out


def check_market(mk: dict, maturity: float | None = None) -> list[Finding]:
    out: list[Finding] = []
    try:
        date.fromisoformat(mk.get("valuation_date", ""))
    except ValueError:
        _f(out, "ERROR", "valuation_date", "평가일이 없거나 날짜 형식(YYYY-MM-DD)이 아닙니다.")
    if mk.get("data_type") == "synthetic":
        _f(out, "WARNING", "data_type", "합성(가정) 데이터입니다. 실제 시장 가격으로 해석하면 안 됩니다.")

    s = mk.get("spot")
    if s is None or s <= 0:
        _f(out, "ERROR", "spot", "기초자산 가격이 없거나 0 이하입니다.")

    zc = mk.get("zero_curve", {})
    ten, rat = zc.get("tenors", []), zc.get("zero_rates", [])
    if not ten or len(ten) != len(rat):
        _f(out, "ERROR", "zero_curve", "만기와 금리 개수가 맞지 않거나 비어 있습니다.")
        return out
    if any(r is None for r in rat):
        _f(out, "ERROR", "zero_curve", "누락된 금리가 있습니다.")
        return out
    if len(set(ten)) != len(ten):
        _f(out, "ERROR", "zero_curve.tenors", "같은 만기가 두 번 들어 있습니다.")
    if any(b <= a for a, b in zip(ten, ten[1:])):
        _f(out, "ERROR", "zero_curve.tenors", "만기가 순서대로 늘어나지 않습니다.")
    for t, r in zip(ten, rat):
        if not (-0.01 <= r <= 0.15):
            _f(out, "REVIEW", "zero_curve.zero_rates", f"{t}년 금리 {r:.2%}가 평소 범위(-1%~15%)를 벗어납니다. 입력 단위를 확인하세요.")
    if not any(f.level == "ERROR" for f in out):
        import numpy as np
        t = np.asarray(ten, float)
        r = np.asarray(rat, float)
        logdf = -r * t
        fwd = -(np.diff(logdf) / np.diff(t))
        for i, f in enumerate(fwd):
            if f < 0:
                _f(out, "WARNING", "zero_curve", f"{ten[i]}~{ten[i+1]}년 구간 선도금리가 음수({f:.2%})입니다. 할인계수가 만기가 길수록 커집니다.")
        jumps = np.abs(np.diff(fwd))
        for i, j in enumerate(jumps):
            if j > 0.01:
                _f(out, "REVIEW", "zero_curve", f"{ten[i+1]}년 전후로 선도금리가 {j:.2%}p 급변합니다. 호가 오류일 수 있습니다.")
        if maturity is not None and ten[-1] < maturity:
            _f(out, "WARNING", "zero_curve", f"커브 마지막 만기({ten[-1]}년)가 상품 만기({maturity}년)보다 짧아 끝 금리를 그대로 연장합니다.")

    v = mk.get("volatility")
    if v is None or v <= 0:
        _f(out, "ERROR", "volatility", "변동성이 없거나 0 이하입니다.")
    elif v > 1.0:
        _f(out, "ERROR", "volatility", f"변동성 {v}는 100%를 넘습니다. %로 입력했는지 확인하세요(예: 22 → 0.22).")
    elif not (0.05 <= v <= 0.6):
        _f(out, "REVIEW", "volatility", f"변동성 {v:.1%}가 지수형 기초자산의 평소 범위(5~60%)를 벗어납니다.")

    q = mk.get("dividend_yield")
    if q is None:
        _f(out, "ERROR", "dividend_yield", "배당수익률이 없습니다.")
    elif not (0 <= q <= 0.1):
        _f(out, "REVIEW", "dividend_yield", f"배당수익률 {q:.2%}가 평소 범위(0~10%)를 벗어납니다.")
    return out


def has_error(findings) -> bool:
    return any(f.level == "ERROR" for f in findings)


def as_dicts(findings):
    return [asdict(f) for f in findings]
