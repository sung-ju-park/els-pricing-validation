"""Rannacher 보정이 '부드러워졌다'를 넘어 '정답에 가까워졌다'를 확인합니다.
1차 평가일 하루 전, 기초자산 80~100 구간의 감마를 아주 촘촘한 계산(하루 64단계)과 비교합니다.
기준값 자체가 수렴했는지도 하루 32단계와 비교해 확인합니다. 결과: reports/rannacher_accuracy.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elsval import fdm  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
stop = e.obs_days[0] - 1


def gamma(spd, ran):
    f = fdm.price_els(e, m, nodes_to_barrier=480, steps_per_day=spd, stop_day=stop, rannacher=ran)
    S, _, g = f.greeks()
    sel = (S > 80) & (S < 100)
    return S[sel], g[sel]


S, ref = gamma(64, "obs")
_, ref32 = gamma(32, "obs")
cases = [("크랭크-니콜슨만, 하루 1단계", 1, "none"), ("크랭크-니콜슨만, 하루 8단계", 8, "none"),
         ("Rannacher, 하루 1단계", 1, "obs"), ("Rannacher, 하루 4단계", 4, "obs"), ("Rannacher, 하루 8단계", 8, "obs")]
rows = []
for name, spd, ran in cases:
    _, g = gamma(spd, ran)
    err = g - ref
    rows.append({"case": name, "steps_per_day": spd, "rannacher": ran,
                 "rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
                 "max_abs": float(np.max(np.abs(err)))})
    print(rows[-1])
out = {"window": [80, 100], "nodes": int(len(S)), "reference": "Rannacher, 하루 64단계",
       "reference_gamma_range": [float(ref.min()), float(ref.max())],
       "reference_check_32_vs_64_max_abs": float(np.max(np.abs(ref32 - ref))),
       "rows": rows}
print("ref check", out["reference_check_32_vs_64_max_abs"], out["reference_gamma_range"])
(ROOT / "reports/rannacher_accuracy.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
