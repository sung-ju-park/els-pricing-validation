"""QuantLib 기준값. 내 엔진과 독립된 외부 라이브러리로 같은 상품을 계산해 대조합니다.

QuantLib은 날짜로 시간을 셉니다. 여기서는 평가일부터의 일수/365(Actual/365 Fixed)를 '년'으로 쓰고,
만기 T년 = 평가일 + T×365일로 맞춥니다(T=1, 3이면 딱 떨어짐).
"""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from .market import Market

DC = ql.Actual365Fixed()
CAL = ql.NullCalendar()


def _qdate(iso: str) -> ql.Date:
    d = date.fromisoformat(iso)
    return ql.Date(d.day, d.month, d.year)


def setup(market: Market, curve_mode: str = "matched", horizon_years: float = 5.0):
    """curve_mode
    - 'matched'  : 내 커브의 할인계수를 하루 간격으로 그대로 넘김 (입력을 똑같이 맞춘 기준 비교)
    - 'tenor_dates': 만기(년)를 날짜로 반올림해 제로금리 노드로 넘김 (흔히 하는 방식, 날짜 반올림 차이 발생)
    - 'annual_comp': 제로금리를 연속복리가 아닌 연복리로 잘못 넘김 (관행 불일치 사례)
    - 'flat'     : 단일 금리(만기 등가금리)는 바깥에서 따로 넣음
    """
    today = _qdate(market.valuation_date)
    ql.Settings.instance().evaluationDate = today
    c = market.curve
    if curve_mode == "matched":
        n = int(horizon_years * 365) + 2
        dates = [today + i for i in range(n)]
        dfs = [float(c.df(i / 365.0)) for i in range(n)]
        ts = ql.DiscountCurve(dates, dfs, DC)
    elif curve_mode in ("tenor_dates", "annual_comp"):
        comp = ql.Continuous if curve_mode == "tenor_dates" else ql.Compounded
        freq = ql.Annual
        dates = [today] + [today + int(round(t * 365)) for t in c.tenors]
        rates = [c.rates[0]] + list(c.rates)
        ts = ql.ZeroCurve(dates, rates, DC, CAL, ql.Linear(), comp, freq)
    else:
        raise ValueError(curve_mode)
    ts.enableExtrapolation()
    return today, ql.YieldTermStructureHandle(ts)


def _process(market: Market, rf_handle):
    today = ql.Settings.instance().evaluationDate
    spot = ql.QuoteHandle(ql.SimpleQuote(market.spot))
    div = ql.YieldTermStructureHandle(ql.FlatForward(today, market.div, DC, ql.Continuous))
    vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, CAL, market.vol, DC))
    return ql.BlackScholesMertonProcess(spot, div, rf_handle, vol)


def flat_handle(rate: float):
    today = ql.Settings.instance().evaluationDate
    return ql.YieldTermStructureHandle(ql.FlatForward(today, rate, DC, ql.Continuous))


def european(market: Market, K, T, kind, rf_handle, engine="analytic", fd_grid=(400, 800)):
    today = ql.Settings.instance().evaluationDate
    ex = ql.EuropeanExercise(today + int(round(T * 365)))
    pay = ql.PlainVanillaPayoff(ql.Option.Call if kind == "call" else ql.Option.Put, K)
    opt = ql.VanillaOption(pay, ex)
    proc = _process(market, rf_handle)
    if engine == "analytic":
        opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    else:
        opt.setPricingEngine(ql.FdBlackScholesVanillaEngine(proc, fd_grid[0], fd_grid[1]))
    return opt


def down_in_put(market: Market, K, H, T, rf_handle, engine="analytic", fd_grid=(400, 800)):
    today = ql.Settings.instance().evaluationDate
    ex = ql.EuropeanExercise(today + int(round(T * 365)))
    pay = ql.PlainVanillaPayoff(ql.Option.Put, K)
    opt = ql.BarrierOption(ql.Barrier.DownIn, H, 0.0, pay, ex)
    proc = _process(market, rf_handle)
    if engine == "analytic":
        opt.setPricingEngine(ql.AnalyticBarrierEngine(proc))
    else:
        opt.setPricingEngine(ql.FdBlackScholesBarrierEngine(proc, fd_grid[0], fd_grid[1]))
    return opt
