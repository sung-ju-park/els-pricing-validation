"""해석해(공식) 가격. 수치 엔진을 검증하는 기준으로 씁니다.

금리·배당은 상수(연속복리)로 받습니다. 금리커브가 있을 때 유럽형 옵션은
만기까지의 단일 등가금리를 넣으면 정확히 같은 값이 됩니다.
"""
from __future__ import annotations

import math

from scipy.stats import norm

N = norm.cdf


def bs_price(S, K, T, r, q, sigma, kind="call"):
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sq
    d2 = d1 - sq
    if kind == "call":
        return S * math.exp(-q * T) * N(d1) - K * math.exp(-r * T) * N(d2)
    return K * math.exp(-r * T) * N(-d2) - S * math.exp(-q * T) * N(-d1)


def digital_call(S, K, T, r, q, sigma):
    """만기에 S_T ≥ K 이면 1을 주는 디지털 콜 (현재가치)."""
    d2 = (math.log(S / K) + (r - q - 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return math.exp(-r * T) * N(d2)


def bs_delta(S, K, T, r, q, sigma, kind="call"):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    if kind == "call":
        return math.exp(-q * T) * N(d1)
    return -math.exp(-q * T) * N(-d1)


def bs_gamma(S, K, T, r, q, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return math.exp(-q * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T))


def bs_vega(S, K, T, r, q, sigma):
    """변동성 1.00(=100%p) 당 가격 변화."""
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T)


def down_in_put(S, K, H, T, r, q, sigma):
    """연속 관측 하방 낙인 풋 (H < K, 리베이트 없음). Reiner-Rubinstein(1991) 공식."""
    if S <= H:
        return bs_price(S, K, T, r, q, sigma, "put")
    b = r - q
    sq = sigma * math.sqrt(T)
    mu = (b - 0.5 * sigma**2) / sigma**2
    x2 = math.log(S / H) / sq + (1 + mu) * sq
    y1 = math.log(H * H / (S * K)) / sq + (1 + mu) * sq
    y2 = math.log(H / S) / sq + (1 + mu) * sq
    phi, eta = -1.0, 1.0
    carry = math.exp((b - r) * T)
    disc = math.exp(-r * T)
    B = phi * S * carry * N(phi * x2) - phi * K * disc * N(phi * x2 - phi * sq)
    C = (phi * S * carry * (H / S) ** (2 * (mu + 1)) * N(eta * y1)
         - phi * K * disc * (H / S) ** (2 * mu) * N(eta * y1 - eta * sq))
    D = (phi * S * carry * (H / S) ** (2 * (mu + 1)) * N(eta * y2)
         - phi * K * disc * (H / S) ** (2 * mu) * N(eta * y2 - eta * sq))
    return B - C + D


BGK_BETA = 0.5825971579390106   # -ζ(1/2)/sqrt(2π)


def bgk_shift(H, sigma, dt, direction="down"):
    """Broadie-Glasserman-Kou(1997) 보정: 이산 관측 배리어를 연속 관측 공식으로 근사할 때 배리어를 옮깁니다.
    하방 배리어는 아래로 exp(-β σ √Δt) 만큼 옮깁니다(매일 확인하면 그 사이에 닿은 걸 놓치므로 덜 닿는 효과)."""
    s = BGK_BETA * sigma * math.sqrt(dt)
    return H * math.exp(-s if direction == "down" else s)
