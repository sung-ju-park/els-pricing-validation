"""유한차분법(FDM) 엔진.

블랙숄즈 편미분방정식을 로그 주가 x = ln S 격자 위에서 만기부터 오늘까지 거꾸로 풉니다.

    V_t + ½σ² V_xx + (r(t) − q − ½σ²) V_x − r(t) V = 0

- 시간 방향은 θ-방식: θ=0.5 크랭크-니콜슨(2차 정확도), θ=1 완전 내재(1차, 대신 매끄러움).
- Rannacher 보정: 지급조건이 갑자기 바뀌는 시점(만기, 조기상환 평가일) 직후 첫 2단계를
  내재 방식 반 단계 4번으로 바꿔, 크랭크-니콜슨이 만드는 진동을 없앱니다.
- 낙인은 상태가 둘(아직 낙인 전 / 이미 낙인)이라 격자를 두 장 같이 풉니다.
  낙인 확인 시점마다 배리어 아래 구간에서 '낙인 전' 값을 '낙인 후' 값으로 바꿉니다.
- 셀 평균: 조기상환처럼 지급액이 계단처럼 뛰는 곳이 격자점 사이에 걸리면, 그 격자 칸 중
  조건을 만족하는 비율만큼만 반영해 수렴을 매끄럽게 만듭니다.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_banded

from . import checks
from .market import Market
from .termsheet import StepDownELS


# ---------------------------------------------------------------- 격자
@dataclass
class LogGrid:
    x: np.ndarray
    S: np.ndarray
    dx: float
    j0: int                    # 현재 주가 위치
    jB: int | None = None      # 배리어 위치(격자점에 정확히 맞춤)


def make_grid(S0, dx, s_min, s_max, barrier=None) -> LogGrid:
    lo = int(math.ceil(math.log(S0 / s_min) / dx))
    hi = int(math.ceil(math.log(s_max / S0) / dx))
    j = np.arange(-lo, hi + 1)
    x = math.log(S0) + j * dx
    jB = None
    if barrier is not None:
        jB = lo + int(round(math.log(barrier / S0) / dx))
        assert abs(x[jB] - math.log(barrier)) < 1e-9, "배리어가 격자점에 맞지 않습니다"
    return LogGrid(x=x, S=np.exp(x), dx=dx, j0=lo, jB=jB)


def step_frac(grid: LogGrid, level: float, cell_avg: bool):
    """각 격자 칸에서 S ≥ level 인 비율 (셀 평균을 안 쓰면 0 또는 1)."""
    if not cell_avg:
        return (grid.S >= level * (1 - 1e-12)).astype(float)
    return np.clip((grid.x + 0.5 * grid.dx - math.log(level)) / grid.dx, 0.0, 1.0)


# ---------------------------------------------------------------- 한 단계
def _theta_step(V, dt, r, q, sigma, dx, theta, lo_new, hi_new):
    """V: (격자점 수, 상태 수). 양 끝은 주어진 값(디리클레 경계)으로 고정."""
    a = 0.5 * sigma * sigma
    b = r - q - a
    cl = a / dx**2 - b / (2 * dx)
    cd = -2 * a / dx**2 - r
    cu = a / dx**2 + b / (2 * dx)
    Vi = V[1:-1]
    rhs = Vi.copy()
    if theta < 1.0:
        rhs += (1 - theta) * dt * (cl * V[:-2] + cd * Vi + cu * V[2:])
    rhs[0] += theta * dt * cl * lo_new
    rhs[-1] += theta * dt * cu * hi_new
    n = Vi.shape[0]
    ab = np.empty((3, n))
    ab[0, :] = -theta * dt * cu
    ab[1, :] = 1 - theta * dt * cd
    ab[2, :] = -theta * dt * cl
    out = np.empty_like(V)
    out[1:-1] = solve_banded((1, 1), ab, rhs)
    out[0], out[-1] = lo_new, hi_new
    return out


@dataclass
class FDMResult:
    price: float
    seconds: float
    grid: LogGrid
    V: np.ndarray               # 평가 시점의 값(상태별 열)
    extra: dict = field(default_factory=dict)

    def greeks(self, col=0):
        """격자에서 바로 구한 델타·감마 (주가 1원 기준)."""
        V, dx, S = self.V[:, col], self.grid.dx, self.grid.S
        Vx = (V[2:] - V[:-2]) / (2 * dx)
        Vxx = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx**2
        delta = Vx / S[1:-1]
        gamma = (Vxx - Vx) / S[1:-1] ** 2
        return S[1:-1], delta, gamma


# ---------------------------------------------------------------- 공통 구동부
def _run(grid, market, n_days, dpy, steps_per_day, theta, rannacher, terminal, boundary,
         day_event, cont_barrier=False, stop_day=0):
    """만기일(n_days)부터 stop_day까지 거꾸로 진행. day_event(d, V) -> (V, restart).

    cont_barrier=True(연속 관측 낙인)면 '낙인 전' 격자를 배리어 위쪽에서만 풀고,
    배리어 지점 값은 같은 시점 '낙인 후' 값으로 고정합니다(정확한 디리클레 경계).
    단계가 끝난 뒤 값을 덮어쓰는 방식은 시간 간격에 대해 1차보다 느리게 수렴해서 쓰지 않습니다.
    """
    dt_day = 1.0 / dpy
    h = dt_day / steps_per_day
    curve, q, sig, dx = market.curve, market.div, market.vol, grid.dx
    jB = grid.jB

    def theta_step(V, dt, r, q, sigma, dx, th, lo, hi):
        if not cont_barrier:
            return _theta_step(V, dt, r, q, sigma, dx, th, lo, hi)
        V1 = _theta_step(V[:, 1:2], dt, r, q, sigma, dx, th, lo[1:2], hi[1:2])
        V0 = _theta_step(V[jB:, 0:1], dt, r, q, sigma, dx, th, V1[jB], hi[0:1])
        out = np.empty_like(V)
        out[:, 1] = V1[:, 0]
        out[jB:, 0] = V0[:, 0]
        out[:jB, 0] = V1[:jB, 0]
        return out

    V = terminal
    V, _ = day_event(n_days, V)
    ran_left = 2 if rannacher else 0
    for d in range(n_days, stop_day, -1):
        t_hi = d * dt_day
        for s in range(steps_per_day):
            ta, tb = t_hi - (s + 1) * h, t_hi - s * h
            r = float(curve.fwd(ta, tb))
            lo, hi = boundary(ta)
            if ran_left > 0:
                tm = 0.5 * (ta + tb)
                lo_m, hi_m = boundary(tm)
                V = theta_step(V, 0.5 * h, r, q, sig, dx, 1.0, lo_m, hi_m)
                V = theta_step(V, 0.5 * h, r, q, sig, dx, 1.0, lo, hi)
                ran_left -= 1
            else:
                V = theta_step(V, h, r, q, sig, dx, theta, lo, hi)
        V, restart = day_event(d - 1, V)
        if restart and rannacher:
            ran_left = 2
    return V


# ---------------------------------------------------------------- ELS
def price_els(els: StepDownELS, market: Market, nodes_to_barrier: int = 120,
              steps_per_day: int = 2, theta: float = 0.5, rannacher: str = "obs",
              cell_avg: bool = True, monitoring: str | None = None,
              s_min_ratio: float = 0.005, s_max_ratio: float = 4.0, stop_day: int = 0,
              barrier_node: str = "average") -> FDMResult:
    """스텝다운 ELS. rannacher: 'none' | 'obs'(만기·평가일 직후) | 'all'(매일 낙인 확인 직후까지).
    stop_day > 0 이면 그 날짜 시점의 값(남은 일정 그대로)을 돌려줍니다.

    barrier_node (매일 관측일 때 낙인선과 딱 겹치는 격자점 처리):
      'average'   : 그 격자점이 대표하는 칸의 절반은 낙인선 아래, 절반은 위이므로 두 상태 값을 반씩 섞음(칸 평균)
      'knock_in'  : 계약 문구(기준 '이하'면 낙인)대로 그 격자점을 낙인으로 처리
    격자를 촘촘히 하면 두 방식은 같은 값으로 모입니다(reports 참고).

    s_min_ratio, s_max_ratio: 주가 격자의 아래·위 끝 (둘 다 최초기준가 대비 비율)."""
    t0 = time.perf_counter()
    monitoring = monitoring or els.ki_monitoring
    els.check_engine_inputs(monitoring)
    if rannacher not in ("none", "obs", "all"):
        raise ValueError(f"rannacher는 none/obs/all 중 하나여야 합니다: {rannacher!r}")
    if barrier_node not in ("average", "knock_in"):
        raise ValueError(f"barrier_node는 average/knock_in 중 하나여야 합니다: {barrier_node!r}")
    checks.integer("낙인선~현재가 격자점 수", nodes_to_barrier, lo=2, hi=20_000)
    checks.integer("하루 시간 단계 수", steps_per_day, lo=1, hi=1_000)
    checks.number("θ", theta, lo=0.0, hi=1.0)
    checks.integer("stop_day", stop_day, lo=0, hi=els.n_days - 1)
    checks.number("격자 아래 끝 비율", s_min_ratio, positive=True)
    checks.number("격자 위 끝 비율", s_max_ratio, positive=True)
    checks.boolean("cell_avg", cell_avg)
    checks.market(market)
    S0, P0 = market.spot, els.initial_price
    B = els.ki_barrier * P0
    if not (s_min_ratio * P0 < B and S0 > B and s_max_ratio * P0 > max(S0, P0)):
        raise ValueError("격자 범위가 낙인선·현재가를 포함하지 않습니다(아래 끝 < 낙인선 < 현재가 < 위 끝). "
                         "현재가가 이미 낙인선 이하라면 몬테카를로로 평가하세요.")
    dx = math.log(S0 / B) / nodes_to_barrier
    grid = make_grid(S0, dx, s_min_ratio * P0, s_max_ratio * P0, barrier=B)
    S, N, jB = grid.S, els.notional, grid.jB
    dpy, n_days, T = els.days_per_year, els.n_days, els.maturity
    obs_day_k = {d: k for k, d in enumerate(els.obs_days)}
    last = len(els.obs_times) - 1
    fracs = [step_frac(grid, K * P0, cell_avg) for K in els.strikes]
    obs_t = np.array(els.obs_times)
    df = market.curve.df

    full_T = els.payoff_at_redemption(last)
    term = np.empty((len(S), 2))
    term[:, 0] = full_T
    term[:, 1] = fracs[last] * full_T + (1 - fracs[last]) * N * S / P0

    def apply_ki(V):
        V = V.copy()
        V[:jB, 0] = V[:jB, 1]
        if cell_avg and monitoring == "daily_close" and barrier_node == "average":
            V[jB, 0] = 0.5 * (V[jB, 0] + V[jB, 1])
        else:
            V[jB, 0] = V[jB, 1]
        return V

    def day_event(d, V):
        restart = False
        k = obs_day_k.get(d)
        if k is not None and k < last:
            f = fracs[k][:, None]
            V = f * els.payoff_at_redemption(k) + (1 - f) * V
            restart = True
        if d == n_days:
            restart = True
        if monitoring == "daily_close":
            V = apply_ki(V)
            restart = restart or (rannacher == "all")
        return V, restart

    def boundary(t):
        # 아주 낮은 주가: 낙인이 이미 일어났고 조기상환 가능성은 0 → 만기에 S/P0 를 받는 것과 같음
        lo = N * S[0] / P0 * math.exp(-market.div * (T - t))
        # 아주 높은 주가: 다음 평가일 중 상환조건을 넘는 첫 날에 상환. 넘는 날이 없으면(조건이 격자보다 높음)
        # 낙인 걱정 없이 만기에 전액+수익을 받는 것으로 둠
        hi = els.payoff_at_redemption(last) * float(df(T) / df(t))
        for k in range(int(np.searchsorted(obs_t, t - 1e-12)), last + 1):
            if S[-1] >= els.strikes[k] * P0:
                hi = els.payoff_at_redemption(k) * float(df(obs_t[k]) / df(t))
                break
        return np.array([lo, lo]), np.array([hi, hi])

    cont = monitoring == "continuous"
    if cont:
        term[: jB + 1, 0] = term[: jB + 1, 1]

    V = _run(grid, market, n_days, dpy, steps_per_day, theta, rannacher != "none",
             term, boundary, day_event, cont, stop_day)
    return FDMResult(float(V[grid.j0, 0]), time.perf_counter() - t0, grid, V,
                     {"nodes": len(S), "dx": dx, "steps_per_day": steps_per_day})


# ---------------------------------------------------------------- 검증용 기초 상품
def price_european(S0, K, T, market: Market, kind="put", nodes_per_ln2=200, steps_per_day=2,
                   theta=0.5, rannacher=True, cell_avg=True, dpy=252) -> FDMResult:
    checks.number("S0", S0, positive=True)
    checks.number("행사가", K, positive=True)
    checks.horizon_days(T, dpy)
    checks.choice("옵션 종류", kind, ("call", "put"))
    checks.boolean("rannacher", rannacher)
    checks.boolean("cell_avg", cell_avg)
    checks.integer("격자 밀도", nodes_per_ln2, lo=2, hi=20_000)
    checks.integer("하루 시간 단계 수", steps_per_day, lo=1, hi=1_000)
    checks.number("θ", theta, lo=0.0, hi=1.0)
    checks.market(market)
    if not (0.02 * K < S0 < 5 * K):
        raise ValueError("현재가가 격자 범위(행사가의 2%~500%) 밖입니다.")
    t0 = time.perf_counter()
    dx = math.log(2) / nodes_per_ln2
    grid = make_grid(S0, dx, 0.02 * K, 5 * K)
    S = grid.S
    if cell_avg:   # 꺾이는 지급구조도 칸 평균(정확한 적분)으로
        xl, xr = grid.x - dx / 2, grid.x + dx / 2
        lk = math.log(K)
        if kind == "call":
            a = np.maximum(xl, lk)
            pay = np.where(xr > lk, ((np.exp(xr) - np.exp(a)) - K * (xr - a)) / dx, 0.0)
        else:
            b = np.minimum(xr, lk)
            pay = np.where(xl < lk, (K * (b - xl) - (np.exp(b) - np.exp(xl))) / dx, 0.0)
    else:
        pay = np.maximum(S - K, 0) if kind == "call" else np.maximum(K - S, 0)
    df, q = market.curve.df, market.div

    def boundary(t):
        dK = K * float(df(T) / df(t))
        if kind == "call":
            return np.array([0.0]), np.array([S[-1] * math.exp(-q * (T - t)) - dK])
        return np.array([dK - S[0] * math.exp(-q * (T - t))]), np.array([0.0])

    n_days = int(round(T * dpy))
    V = _run(grid, market, n_days, dpy, steps_per_day, theta, rannacher, pay[:, None],
             boundary, lambda d, V: (V, d == n_days))
    return FDMResult(float(V[grid.j0, 0]), time.perf_counter() - t0, grid, V)


def price_down_in_put(S0, K, H, T, market: Market, monitoring="continuous", nodes_to_barrier=150,
                      steps_per_day=2, theta=0.5, rannacher=True, dpy=252) -> FDMResult:
    checks.choice("낙인 관측 방식", monitoring, ("daily_close", "continuous"))
    checks.number("S0", S0, positive=True)
    checks.number("행사가", K, positive=True)
    checks.number("배리어", H, positive=True)
    checks.horizon_days(T, dpy)
    checks.integer("낙인선~현재가 격자점 수", nodes_to_barrier, lo=2, hi=20_000)
    checks.integer("하루 시간 단계 수", steps_per_day, lo=1, hi=1_000)
    checks.number("θ", theta, lo=0.0, hi=1.0)
    checks.boolean("rannacher", rannacher)
    checks.market(market)
    if not (0.02 * K < H < S0 < 5 * K):
        raise ValueError("하방 낙인 풋은 행사가의 2% < 배리어 < 현재가 < 행사가의 500% 이어야 합니다.")
    t0 = time.perf_counter()
    dx = math.log(S0 / H) / nodes_to_barrier
    grid = make_grid(S0, dx, 0.02 * K, 5 * K, barrier=H)
    S, jB = grid.S, grid.jB
    df, q = market.curve.df, market.div
    term = np.zeros((len(S), 2))
    term[:, 1] = np.maximum(K - S, 0)

    def ki(V, half):
        V = V.copy()
        V[:jB, 0] = V[:jB, 1]
        V[jB, 0] = 0.5 * (V[jB, 0] + V[jB, 1]) if half else V[jB, 1]
        return V

    def boundary(t):
        lo = K * float(df(T) / df(t)) - S[0] * math.exp(-q * (T - t))
        return np.array([lo, lo]), np.array([0.0, 0.0])

    n_days = int(round(T * dpy))
    if monitoring == "continuous":
        V = _run(grid, market, n_days, dpy, steps_per_day, theta, rannacher, ki(term, False),
                 boundary, lambda d, V: (V, d == n_days), cont_barrier=True)
    else:
        V = _run(grid, market, n_days, dpy, steps_per_day, theta, rannacher, term, boundary,
                 lambda d, V: (ki(V, True), d == n_days))
    return FDMResult(float(V[grid.j0, 0]), time.perf_counter() - t0, grid, V)
