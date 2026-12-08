"""reports/els_validation.json 으로 수렴·상환확률 그림을 그립니다."""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plotstyle import C1, C2, C3, C4, SUB, plt  # noqa: E402

FIG = ROOT / "reports/figures"
ev = json.loads((ROOT / "reports/els_validation.json").read_text(encoding="utf-8"))
c = ev["convergence"]
ref = ev["reference"]["fdm"]
won = FuncFormatter(lambda v, _: f"{v:,.1f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
nbs = c["nodes_to_barrier"]
for (label, vals), col in zip(c["space"].items(), [C1, C2]):
    ax[0].plot(nbs, vals, "o-", color=col, label=label)
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(nbs, [str(n) for n in nbs])
ax[0].set_title("① 격자를 촘촘히 할 때 (FDM)")
ax[0].set_xlabel("낙인선(50)~현재가(100) 사이 격자점 수")
ax[0].set_ylabel("ELS 가격 (원, 액면 10,000원)")
spds = c["steps_per_day"]
for (label, vals), col in zip(c["time"].items(), [C1, C3, C2]):
    ax[1].plot(spds, vals, "o-", color=col, label=label)
ax[1].set_xscale("log", base=2)
ax[1].set_xticks(spds, [str(n) for n in spds])
ax[1].set_title("② 시간 간격을 줄일 때 (FDM, 격자 480)")
ax[1].set_xlabel("하루를 몇 단계로 나눴나")
ns = np.array([x[0] for x in c["mc"]])
pv = np.array([x[1] for x in c["mc"]])
se = np.array([x[2] for x in c["mc"]])
ax[2].errorbar(ns, pv, yerr=1.96 * se, fmt="o", color=C4, capsize=3, label="MC (95% 구간)")
ax[2].set_xscale("log")
ax[2].set_title("③ 경로 수를 늘릴 때 (MC)")
ax[2].set_xlabel("경로 수")
for a in ax:
    a.axhline(ref, color=SUB, lw=0.9, ls="--", label="FDM 기준값 (480점·하루 8단계)")
    a.yaxis.set_major_formatter(won)
    a.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "convergence.png")

p = ev["reference"]["redemption_prob"]
labels = ["6개월", "1년", "1.5년", "2년", "2.5년", "만기\n(수익)", "만기\n(낙인 손실)"]
fig, ax = plt.subplots(figsize=(7, 3.2))
bars = ax.bar(labels, np.array(p) * 100, color=[C1] * 6 + [C2])
for b, v in zip(bars, p):
    ax.text(b.get_x() + b.get_width() / 2, v * 100 + 0.8, f"{v*100:.1f}%", ha="center", fontsize=9)
ax.set_ylabel("확률 (%)")
ax.set_ylim(0, 85)
ax.set_title(f"언제 상환될까 (위험중립 확률, MC {ev['reference']['mc_paths']:,}경로)")
ax.grid(axis="x", visible=False)
fig.savefig(FIG / "redemption.png")
print("figures ok")
