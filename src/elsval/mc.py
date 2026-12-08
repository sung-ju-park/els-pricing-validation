"""몬테카를로 엔진.

기초자산은 위험중립 기하 브라운 운동을 따른다고 가정합니다.
금리가 시간에 따라 정해져 있으므로(결정적 금리커브) 하루 단위 로그수익률을
정확한 분포에서 바로 뽑을 수 있습니다. 그래서 일별 관측 상품은 시간 격자 오차가 없고,
남는 오차는 경로 수에서 오는 표본 오차뿐입니다.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import checks
from .analytic import bs_price, digital_call
from .market import Market
from .termsheet import StepDownELS


@dataclass
class MCResult:
    price: float
    stderr: float
    n_paths: int
    seconds: float
    extra: dict = field(default_factory=dict)

    @property
    def ci95(self):
        return (self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr)


def _day_params(market: Market, n_days: int, dpy: int):
    dt = 1.0 / dpy
    t = np.arange(n_days + 1) * dt
    dfs = market.curve.df(t)
    r_int = np.log(dfs[:-1] / dfs[1:])           # 하루 동안 쌓이는 금리 ∫r dt
    drift = r_int - market.div * dt - 0.5 * market.vol**2 * dt
    return dt, t, dfs, drift, market.vol * math.sqrt(dt)


def _normals(rng, n, antithetic):
    if not antithetic:
        return rng.standard_normal(n)
    z = rng.standard_normal(n // 2)
    return np.concatenate([z, -z])


def _uniforms(rng, n, antithetic):
    """브라운 브리지 판정용 균등난수. 반대난수법이면 +Z 경로에 U, −Z 경로에 1−U를 써서 짝 구조를 맞춤."""
    if not antithetic:
        return rng.random(n)
    u = rng.random(n // 2)
    return np.concatenate([u, 1.0 - u])


def _pair(a):
    """한 묶음 안에서 만든 +Z 경로(앞 절반)와 −Z 경로(뒤 절반)를 짝지어 평균."""
    h = len(a) // 2
    return 0.5 * (a[:h] + a[h:])


def _summarize(samples, antithetic, controls=None, control_means=None):
    """표본 평균과 표준오차. 반대난수법이면 짝끼리 먼저 평균, 통제변량이면 회귀로 보정.

    antithetic=True는 samples 전체가 '한 번에' 만든 경로일 때만 씁니다(앞 절반 +Z, 뒤 절반 −Z).
    여러 묶음으로 나눠 만든 경우에는 묶음마다 _pair로 먼저 짝 평균을 내고 antithetic=False로 넘깁니다."""
    y = np.asarray(samples, float)
    X = None if controls is None else np.asarray(controls, float)
    if antithetic:
        h = len(y) // 2
        y = 0.5 * (y[:h] + y[h:])
        if X is not None:
            X = 0.5 * (X[:h] + X[h:])
    extra = {}
    if X is not None:
        Xc = X - X.mean(axis=0)
        beta, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None)
        y_adj = y - (X - np.asarray(control_means)) @ beta
        extra["beta"] = beta.tolist()
        extra["raw_price"] = float(y.mean())
        extra["raw_stderr"] = float(y.std(ddof=1) / math.sqrt(len(y)))
        y = y_adj
    return float(y.mean()), float(y.std(ddof=1) / math.sqrt(len(y))), extra


def price_els(els: StepDownELS, market: Market, n_paths: int = 100_000, seed: int = 1,
              antithetic: bool = False, control: bool = False, monitoring: str | None = None,
              chunk: int = 100_000, return_samples: bool = False) -> MCResult:
    """스텝다운 ELS 가격(명목금액 기준 원화).

    monitoring: 'daily_close'(매일 종가로 낙인 확인) 또는 'continuous'(장중 어느 순간이든 닿으면 낙인).
    continuous는 하루 시작·끝 가격이 주어졌을 때 그 사이 배리어에 닿았을 확률(브라운 브리지)로 판정합니다.
    control=True면 통제변량(기대값을 공식으로 정확히 아는 값)으로 회귀 보정합니다:
      각 평가일의 디지털(그날 주가 ≥ 상환조건이면 1) 6개 + 만기 풋 2개(행사가 = 만기 상환조건, 낙인 기준) + 만기 주가.
      디지털은 '언제 상환되나'를, 만기 풋은 분산의 대부분을 만드는 낙인 손실 구간을 따라갑니다.
    """
    t0 = time.perf_counter()
    monitoring = monitoring or els.ki_monitoring
    els.check_engine_inputs(monitoring)
    checks.boolean("antithetic", antithetic)
    checks.boolean("control", control)
    checks.integer("경로 수", n_paths, lo=2)
    checks.integer("묶음 크기", chunk, lo=2)
    checks.integer("시드", seed, lo=0)
    checks.market(market)
    n_days, dpy = els.n_days, els.days_per_year
    dt, t, dfs, drift, sd = _day_params(market, n_days, dpy)
    S0 = market.spot
    logB = math.log(els.ki_barrier * els.initial_price)
    obs_idx = {d: k for k, d in enumerate(els.obs_days)}
    last = len(els.obs_days) - 1
    rng = np.random.default_rng(seed)

    ys, xs = [], []
    hist = np.zeros(last + 2)
    done = 0
    while done < n_paths:
        n = min(chunk, n_paths - done)
        if antithetic and n % 2:
            n += 1
        logS = np.full(n, math.log(S0))
        ki = np.zeros(n, bool)
        alive = np.ones(n, bool)
        pv = np.zeros(n)
        redeem_k = np.full(n, -1)
        obs_S = np.empty((n, last + 1))
        for d in range(1, n_days + 1):
            prev = logS
            logS = prev + drift[d - 1] + sd * _normals(rng, n, antithetic)
            hit = logS <= logB
            if monitoring == "continuous":
                a, b = prev - logB, logS - logB
                both_above = (a > 0) & (b > 0)
                p = np.zeros(n)
                p[both_above] = np.exp(-2.0 * a[both_above] * b[both_above] / (market.vol**2 * dt))
                hit |= both_above & (_uniforms(rng, n, antithetic) < p)
            ki |= hit
            k = obs_idx.get(d)
            if k is None:
                continue
            S = np.exp(logS)
            obs_S[:, k] = S
            if k < last:
                red = alive & (S >= els.strikes[k] * els.initial_price)
                pv[red] = els.payoff_at_redemption(k) * dfs[d]
                redeem_k[red] = k
                alive &= ~red
            else:
                full = alive & ((S >= els.strikes[k] * els.initial_price) | ~ki)
                loss = alive & ~full
                pv[full] = els.payoff_at_redemption(k) * dfs[d]
                pv[loss] = els.notional * S[loss] / els.initial_price * dfs[d]
                redeem_k[full] = k
                redeem_k[loss] = k + 1          # k+1 = 낙인 손실 상환
        ys.append(_pair(pv) if antithetic else pv)
        if control:
            ST = obs_S[:, last]
            dig = [(obs_S[:, k] >= els.strikes[k] * els.initial_price) * dfs[els.obs_days[k]]
                   for k in range(last + 1)]
            P0, B = els.initial_price, els.ki_barrier * els.initial_price
            K_T = els.strikes[last] * P0
            Xc = np.column_stack(dig + [dfs[-1] * np.maximum(K_T - ST, 0.0),
                                        dfs[-1] * np.maximum(B - ST, 0.0), dfs[-1] * ST])
            xs.append(_pair(Xc) if antithetic else Xc)
        hist += np.bincount(redeem_k, minlength=last + 2)
        done += n

    y = np.concatenate(ys)
    if control:
        X = np.concatenate(xs)
        T = els.maturity
        r_eq = market.curve.flat_equivalent(T)
        mu = [digital_call(S0, K * els.initial_price, tk, market.curve.flat_equivalent(tk), market.div, market.vol)
              for K, tk in zip(els.strikes, els.obs_times)]
        P0 = els.initial_price
        mu += [bs_price(S0, els.strikes[-1] * P0, T, r_eq, market.div, market.vol, "put"),
               bs_price(S0, els.ki_barrier * P0, T, r_eq, market.div, market.vol, "put"),
               S0 * math.exp(-market.div * T)]
        price, se, extra = _summarize(y, False, X, mu)   # 짝 평균은 묶음 안에서 이미 냄
    else:
        price, se, extra = _summarize(y, False)
    extra["independent_samples"] = len(y)                  # 반대난수법이면 짝 수
    extra["redemption_prob"] = (hist / hist.sum()).tolist()   # [1차..만기 상환, 낙인 손실]
    if return_samples:
        extra["samples"] = y
    return MCResult(price, se, done, time.perf_counter() - t0, extra)


def price_european(S0, K, T, market: Market, kind="put", n_paths=200_000, seed=1, dpy=252,
                   antithetic=False) -> MCResult:
    """유럽형 옵션. 만기 한 번에 뽑아도 되지만, ELS와 같은 경로 생성기를 검증하려고 하루씩 진행합니다."""
    checks.number("S0", S0, positive=True)
    checks.number("행사가", K, positive=True)
    checks.choice("옵션 종류", kind, ("call", "put"))
    checks.boolean("antithetic", antithetic)
    checks.integer("경로 수", n_paths, lo=2)
    checks.integer("시드", seed, lo=0)
    checks.market(market)
    n_days = checks.horizon_days(T, dpy)
    t0 = time.perf_counter()
    if antithetic and n_paths % 2:
        n_paths += 1                      # +Z/−Z 짝을 맞추려고 짝수로 올림
    _, _, dfs, drift, sd = _day_params(market, n_days, dpy)
    rng = np.random.default_rng(seed)
    logS = np.full(n_paths, math.log(S0))
    for d in range(n_days):
        logS += drift[d] + sd * _normals(rng, n_paths, antithetic)
    ST = np.exp(logS)
    pay = np.maximum(ST - K, 0) if kind == "call" else np.maximum(K - ST, 0)
    price, se, _ = _summarize(dfs[-1] * pay, antithetic)
    return MCResult(price, se, n_paths, time.perf_counter() - t0)


def price_down_in_put(S0, K, H, T, market: Market, monitoring="daily_close", n_paths=200_000,
                      seed=1, dpy=252, antithetic=False) -> MCResult:
    """하방 낙인 풋: 기간 중 H 이하로 내려간 적이 있으면 만기에 풋을 받음."""
    checks.choice("낙인 관측 방식", monitoring, ("daily_close", "continuous"))
    checks.number("S0", S0, positive=True)
    checks.number("행사가", K, positive=True)
    checks.number("배리어", H, positive=True)
    checks.boolean("antithetic", antithetic)
    checks.integer("경로 수", n_paths, lo=2)
    checks.integer("시드", seed, lo=0)
    checks.market(market)
    n_days = checks.horizon_days(T, dpy)
    t0 = time.perf_counter()
    if antithetic and n_paths % 2:
        n_paths += 1
    dt, _, dfs, drift, sd = _day_params(market, n_days, dpy)
    rng = np.random.default_rng(seed)
    logH = math.log(H)
    logS = np.full(n_paths, math.log(S0))
    ki = np.zeros(n_paths, bool)
    for d in range(n_days):
        prev = logS
        logS = prev + drift[d] + sd * _normals(rng, n_paths, antithetic)
        hit = logS <= logH
        if monitoring == "continuous":
            a, b = prev - logH, logS - logH
            ok = (a > 0) & (b > 0)
            p = np.zeros(n_paths)
            p[ok] = np.exp(-2.0 * a[ok] * b[ok] / (market.vol**2 * dt))
            hit |= ok & (_uniforms(rng, n_paths, antithetic) < p)
        ki |= hit
    pay = np.where(ki, np.maximum(K - np.exp(logS), 0.0), 0.0)
    price, se, _ = _summarize(dfs[-1] * pay, antithetic)
    return MCResult(price, se, n_paths, time.perf_counter() - t0)
