"""계산 엔진용 공통 입력 검증.

입력 점검 모듈(quality)을 거치지 않고 엔진을 바로 불러도, 잘못된 값이 Python 내부 오류나
조용히 틀린 결과로 이어지지 않고 이해할 수 있는 ValueError로 멈추게 합니다.
"""
from __future__ import annotations

import math
import numbers


def number(name, v, *, positive=False, nonneg=False, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v):
        raise ValueError(f"{name}은(는) 유한한 숫자여야 합니다: {v!r}")
    if positive and v <= 0:
        raise ValueError(f"{name}은(는) 0보다 커야 합니다: {v!r}")
    if nonneg and v < 0:
        raise ValueError(f"{name}은(는) 0 이상이어야 합니다: {v!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{name}은(는) {lo} 이상이어야 합니다: {v!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name}은(는) {hi} 이하여야 합니다: {v!r}")
    return v


def integer(name, v, *, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        raise ValueError(f"{name}은(는) 정수여야 합니다: {v!r}")
    if lo is not None and v < lo:
        raise ValueError(f"{name}은(는) {lo} 이상이어야 합니다: {v!r}")
    if hi is not None and v > hi:
        raise ValueError(f"{name}은(는) {hi} 이하여야 합니다: {v!r}")
    return int(v)


def boolean(name, v):
    """True/False만 허용 ('false' 같은 문자열이나 0·1은 거부 — 문자열은 참으로 취급되는 실수를 막음)."""
    if not isinstance(v, bool):
        raise ValueError(f"{name}은(는) True 또는 False여야 합니다: {v!r}")
    return v


def choice(name, v, options):
    if v not in options:
        raise ValueError(f"{name}은(는) {options} 중 하나여야 합니다: {v!r}")
    return v


def horizon_days(T, dpy):
    """만기 T년이 거래일 격자에 정확히 맞는지 확인하고 거래일 수를 돌려줌."""
    number("만기 T", T, positive=True)
    integer("연간 거래일 수", dpy, lo=1)
    n = T * dpy
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"만기 {T}년이 거래일 격자({dpy}일/년)에 맞지 않습니다.")
    return int(round(n))


def curve(c):
    """금리커브 구조: 만기·금리 개수가 같고 비어 있지 않으며, 만기는 양수이고 엄격하게 오름차순."""
    ten, rat = tuple(c.tenors), tuple(c.rates)
    if not ten or len(ten) != len(rat):
        raise ValueError(f"금리커브 만기({len(ten)}개)와 금리({len(rat)}개)의 개수가 다르거나 비어 있습니다.")
    for t, r in zip(ten, rat):
        number("금리커브 만기", t, positive=True)
        number("금리", r, lo=-1.0, hi=1.0)
    if any(b <= a for a, b in zip(ten, ten[1:])):
        raise ValueError(f"금리커브 만기가 엄격하게 오름차순이 아닙니다: {ten}")


def market(m):
    number("기초자산 가격", m.spot, positive=True)
    number("변동성", m.vol, positive=True, hi=5.0)
    number("배당수익률", m.div, lo=-1.0, hi=1.0)
    curve(m.curve)
