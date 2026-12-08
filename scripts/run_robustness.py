"""추가 검증
1) 격자 범위(도메인): 주가 격자의 아래·위 끝을 바꿔도 가격·델타·감마가 그대로인지
2) 독립 시드: MC를 서로 다른 시드로 40번 돌렸을 때 95% 구간이 FDM 기준값을 약 95% 포함하는지
결과: reports/robustness.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elsval import fdm, mc  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
REF = dict(nodes_to_barrier=480, steps_per_day=8, rannacher="all")
out = {}


def at_spot(f):
    S, d, g = f.greeks()
    j = f.grid.j0 - 1
    return {"price": f.price, "delta": float(d[j]), "gamma": float(g[j]), "nodes": f.extra["nodes"]}


dom = []
for lo in (0.002, 0.005, 0.02, 0.1):
    r = at_spot(fdm.price_els(e, m, s_min_ratio=lo, **REF))
    dom.append({"s_min_ratio": lo, "s_max_ratio": 4.0, **r})
    print(dom[-1])
for hi in (2.5, 6.0, 8.0):
    r = at_spot(fdm.price_els(e, m, s_max_ratio=hi, **REF))
    dom.append({"s_min_ratio": 0.005, "s_max_ratio": hi, **r})
    print(dom[-1])
out["domain"] = dom

ref = fdm.price_els(e, m, **REF).price
runs = []
for s in range(40):
    r = mc.price_els(e, m, n_paths=100_000, seed=5000 + s, antithetic=True, control=True)
    runs.append({"seed": 5000 + s, "price": r.price, "stderr": r.stderr,
                 "covers_fdm": abs(r.price - ref) <= 1.96 * r.stderr})
z = np.array([(r["price"] - ref) / r["stderr"] for r in runs])
se = np.array([r["stderr"] for r in runs])
pr = np.array([r["price"] for r in runs])
out["seeds"] = {"fdm_ref": ref, "n_runs": len(runs), "paths_each": 100_000,
                "coverage": float(np.mean([r["covers_fdm"] for r in runs])),
                "z_mean": float(z.mean()), "z_sd": float(z.std(ddof=1)),
                "stderr_mean": float(se.mean()), "price_sd_across_seeds": float(pr.std(ddof=1)),
                "runs": runs}
print({k: v for k, v in out["seeds"].items() if k != "runs"})
(ROOT / "reports/robustness.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
