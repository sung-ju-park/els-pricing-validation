"""ELS 계약조건(텀시트)."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path


MONITORING = ("daily_close", "continuous")


@dataclass(frozen=True)
class StepDownELS:
    notional: float
    initial_price: float
    maturity: float
    days_per_year: int
    obs_times: tuple          # 조기상환 평가 시점(년). 마지막 값 = 만기
    strikes: tuple            # 평가 시점별 상환 조건 (최초기준가 대비 비율)
    coupon_per_year: float    # 연 수익률. k번째 평가일 상환 시 coupon_per_year × obs_times[k]
    ki_barrier: float         # 낙인 기준 (최초기준가 대비 비율)
    ki_monitoring: str = "daily_close"   # daily_close | continuous
    name: str = ""

    @property
    def coupons(self):
        return tuple(self.coupon_per_year * t for t in self.obs_times)

    @property
    def n_days(self) -> int:
        return int(round(self.maturity * self.days_per_year))

    @property
    def obs_days(self):
        return tuple(int(round(t * self.days_per_year)) for t in self.obs_times)

    def with_(self, **kw) -> "StepDownELS":
        return replace(self, **kw)

    def check_engine_inputs(self, monitoring: str) -> None:
        """엔진에 바로 넣을 때도 계산이 틀어지지 않게 막는 최소 점검 (입력 점검 모듈을 거치지 않은 경우 대비)."""
        from . import checks
        checks.choice("낙인 관측 방식", monitoring, MONITORING)
        checks.number("명목금액", self.notional, positive=True)
        checks.number("최초기준가", self.initial_price, positive=True)
        checks.number("연 수익률", self.coupon_per_year, nonneg=True)
        checks.horizon_days(self.maturity, self.days_per_year)
        if not self.obs_times or len(self.obs_times) != len(self.strikes):
            raise ValueError("평가일과 상환조건의 개수가 다르거나 비어 있습니다.")
        for t, k in zip(self.obs_times, self.strikes):
            checks.number("평가일", t, positive=True)
            checks.number("상환조건", k, positive=True)
        if any(b <= a for a, b in zip(self.obs_times, self.obs_times[1:])):
            raise ValueError("평가일이 순서대로 늘어나지 않습니다.")
        if abs(self.obs_times[-1] - self.maturity) > 1e-12:
            raise ValueError("마지막 평가일이 만기와 다릅니다.")
        for t in self.obs_times:
            if abs(t * self.days_per_year - round(t * self.days_per_year)) > 1e-9:
                raise ValueError(f"평가일 {t}년이 거래일 격자({self.days_per_year}일/년)에 맞지 않습니다. "
                                 "가격은 반올림한 날로, 수익은 원래 날로 계산돼 어긋나므로 받지 않습니다.")
        if not (0 < self.ki_barrier < min(self.strikes)):
            raise ValueError("낙인 기준은 0보다 크고 상환조건보다 낮아야 합니다(엔진 격자 조건).")

    def payoff_at_redemption(self, k: int) -> float:
        """k번째 평가일에 조기(또는 만기) 상환될 때 받는 금액."""
        return self.notional * (1.0 + self.coupons[k])


def load_termsheet_raw(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def els_from_raw(raw: dict) -> StepDownELS:
    return StepDownELS(
        notional=float(raw["notional"]),
        initial_price=float(raw["initial_price"]),
        maturity=float(raw["maturity_years"]),
        days_per_year=int(raw["trading_days_per_year"]),
        obs_times=tuple(map(float, raw["observation_times"])),
        strikes=tuple(map(float, raw["autocall_strikes"])),
        coupon_per_year=float(raw["coupon_per_year"]),
        ki_barrier=float(raw["knock_in_barrier"]),
        ki_monitoring=raw.get("knock_in_monitoring", "daily_close"),
        name=raw.get("name", ""),
    )
