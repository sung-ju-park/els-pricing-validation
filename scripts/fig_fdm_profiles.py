"""FDM 격자에서 바로 나오는 그림: (1) 평가일 직전 감마 — Rannacher 전후, (2) 오늘 가격·델타·감마 곡선."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from plotstyle import C1, C2, C3, SUB, plt  # noqa: E402

from elsval import fdm  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

FIG = ROOT / "reports/figures"
m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
N = e.notional
stop = e.obs_days[0] - 1


def prof(spd, ran, lo=80, hi=100):
    f = fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=spd, stop_day=stop, rannacher=ran)
    S, d, g = f.greeks()
    s = (S > lo) & (S < hi)
    return S[s], g[s]


fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
S, g = prof(1, "none")
ax[0].plot(S, g, color=C2, lw=1)
ax[0].set_title("보정 전: 크랭크-니콜슨만 (하루 1단계)")
S, g = prof(64, "obs")
ax[1].plot(S, g, color=SUB, lw=3, alpha=0.35, label="기준 (하루 64단계)")
S, g = prof(1, "obs")
ax[1].plot(S, g, color=C1, lw=1.2, label="Rannacher, 하루 1단계")
S, g = prof(8, "obs")
ax[1].plot(S, g, color=C3, lw=1.2, ls="--", label="Rannacher, 하루 8단계")
ax[1].set_title("보정 후: 평가일 직후 2단계만 내재 방식으로")
ax[1].legend(fontsize=8)
for x in ax:
    x.axvline(90, color=SUB, lw=0.8, ls="--")
    x.set_xlabel("기초자산 가격 (점선 = 1차 상환조건 90)")
ax[0].set_ylabel("감마 (원 / 지수포인트²)")
fig.suptitle("1차 평가일 하루 전의 감마: 왼쪽 진동은 계산 방식이 만든 가짜", x=0.06, ha="left", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "rannacher_gamma.png")

f0 = fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=8, rannacher="all")
S, dl, gm = f0.greeks()
V = f0.V[1:-1, 0]
s = (S > 40) & (S < 140)
above, below = s & (S > 50.3), s & (S < 49.7)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for part in (above, below):
    ax[0].plot(S[part], V[part] / N * 100, color=C1)
    ax[1].plot(S[part], dl[part], color=C1)
    ax[2].plot(S[part], gm[part], color=C1)
ax[0].set_title("가격 (액면 대비 %)")
ax[1].set_title("델타 (원 / 지수포인트)")
ax[2].set_title("감마 (원 / 지수포인트²)")
ax[2].set_ylim(-6, 3)
ax[0].annotate("낙인선에서 가격 곡선이 꺾임\n(아래로 가면 손실 구조로 바뀜)", xy=(50, 50.5), xytext=(62, 45), fontsize=8,
               arrowprops=dict(arrowstyle="->", color=SUB), color=SUB)
ax[1].annotate("낙인선을 사이에 두고\n델타가 갑자기 바뀜", xy=(50, 150), xytext=(66, 178), fontsize=8,
               arrowprops=dict(arrowstyle="->", color=SUB), color=SUB)
ax[2].annotate("낙인선 바로 위에서\n감마가 크게 튐(그래프 밖)", xy=(51, 2.5), xytext=(70, 1.2), fontsize=8,
               arrowprops=dict(arrowstyle="->", color=SUB), color=SUB)
for x in ax:
    x.axvline(50, color=C2, lw=0.8, ls="--")
    x.axvline(100, color=SUB, lw=0.8, ls=":")
    x.set_xlabel("오늘 기초자산 가격 (낙인 전 기준, 빨간 점선 = 낙인 50)")
fig.suptitle("오늘 기준 가격·델타·감마 (FDM 격자에서 바로 계산, 낙인선 위아래는 따로 그림)", x=0.03, ha="left",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "price_delta_gamma.png")
print("ok")
