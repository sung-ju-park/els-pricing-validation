"""낙인선과 겹치는 격자점 처리 방식 비교: 칸 평균(50:50) vs 계약 문구대로 낙인.
기준값은 몬테카를로(매일 종가 관측, 시간 격자 오차 없음). 결과: reports/barrier_node.json"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from elsval import fdm  # noqa: E402
from elsval.market import load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

m = market_from_raw(load_market_raw(ROOT / "data/market_data.json"))
e = els_from_raw(load_termsheet_raw(ROOT / "data/termsheet.json"))
nbs = [60, 120, 240, 480, 960]
out = {"nodes_to_barrier": nbs}
for mode in ("average", "knock_in"):
    out[mode] = [fdm.price_els(e, m, nodes_to_barrier=nb, steps_per_day=8, rannacher="all", barrier_node=mode).price
                 for nb in nbs]
    print(mode, [round(x, 3) for x in out[mode]])
# 비교 기준: ELS 교차검증의 MC 값
ev = json.loads((ROOT / "reports/els_validation.json").read_text(encoding="utf-8"))
out["mc_reference"] = [ev["reference"]["mc"], ev["reference"]["mc_stderr"]]
(ROOT / "reports/barrier_node.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
