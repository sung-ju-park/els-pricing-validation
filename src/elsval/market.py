"""시장데이터: 무위험 금리커브(연속복리 제로금리)와 변동성·배당수익률."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ZeroCurve:
    """만기별 제로금리를 선형 보간하고, 양 끝 밖은 끝값을 그대로 씁니다(flat extrapolation)."""

    tenors: tuple
    rates: tuple

    def zero(self, t):
        t = np.asarray(t, dtype=float)
        return np.interp(t, self.tenors, self.rates)

    def df(self, t):
        """할인계수 DF(t) = exp(-z(t)·t)."""
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def fwd(self, t1, t2):
        """t1~t2 구간의 평균 선도금리(연속복리). 할인계수 비율에서 바로 구합니다."""
        return np.log(self.df(t1) / self.df(t2)) / (t2 - t1)

    def flat_equivalent(self, t):
        """만기 t까지 할인계수가 같아지는 단일 금리 (블랙숄즈 공식에 넣을 값)."""
        return float(self.zero(t))


@dataclass(frozen=True)
class Market:
    spot: float
    curve: ZeroCurve
    vol: float
    div: float
    valuation_date: str = ""
    data_type: str = ""

    def bumped(self, *, spot=None, vol=None, div=None, rate_shift=0.0):
        """시나리오·민감도 계산용으로 일부 값만 바꾼 사본."""
        curve = self.curve
        if rate_shift:
            curve = ZeroCurve(curve.tenors, tuple(r + rate_shift for r in curve.rates))
        return Market(
            spot=self.spot if spot is None else spot,
            curve=curve,
            vol=self.vol if vol is None else vol,
            div=self.div if div is None else div,
            valuation_date=self.valuation_date,
            data_type=self.data_type,
        )


def load_market_raw(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


SUPPORTED_COMPOUNDING = ("continuous",)
SUPPORTED_INTERPOLATION = ("linear_on_zero_rate",)


def market_from_raw(raw: dict) -> Market:
    """입력에 적힌 복리·보간 방식이 이 엔진의 실제 계산 방식과 다르면 받지 않습니다
    (설정만 바꾸고 계산은 그대로인 상황을 막기 위함)."""
    zc = raw["zero_curve"]
    comp = zc.get("compounding", "continuous")
    interp = zc.get("interpolation", "linear_on_zero_rate")
    if comp not in SUPPORTED_COMPOUNDING or interp not in SUPPORTED_INTERPOLATION:
        raise ValueError(f"지원하지 않는 금리커브 설정입니다(복리 {comp!r}, 보간 {interp!r}). "
                         f"지원: 복리 {SUPPORTED_COMPOUNDING}, 보간 {SUPPORTED_INTERPOLATION}")
    return Market(
        spot=float(raw["spot"]),
        curve=ZeroCurve(tuple(map(float, zc["tenors"])), tuple(map(float, zc["zero_rates"]))),
        vol=float(raw["volatility"]),
        div=float(raw["dividend_yield"]),
        valuation_date=raw.get("valuation_date", ""),
        data_type=raw.get("data_type", ""),
    )
