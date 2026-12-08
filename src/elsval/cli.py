"""명령줄 실행.

  python -m elsval.cli value                      # 기본 입력으로 평가하고 runs/ 에 기록 저장
  python -m elsval.cli value --ts 계약.json --mk 시장.json
  python -m elsval.cli check --ts 계약.json --mk 시장.json   # 입력 점검만
  python -m elsval.cli reproduce runs/run_xxx.json            # 기록 재현
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import audit, quality

ROOT = Path(__file__).resolve().parents[2]


def _load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="elsval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("value", "check"):
        s = sub.add_parser(name)
        s.add_argument("--ts", default=ROOT / "data/termsheet.json")
        s.add_argument("--mk", default=ROOT / "data/market_data.json")
    r = sub.add_parser("reproduce")
    r.add_argument("record")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        ts, mk = _load(a.ts), _load(a.mk)
        f = quality.check_termsheet(ts) + quality.check_market(mk, ts.get("maturity_years"))
        for x in f:
            print(f"[{x.level:7}] {x.field}: {x.message}")
        print("ERROR 있음 → 평가 불가" if quality.has_error(f) else "평가 가능")
        return 1 if quality.has_error(f) else 0

    if a.cmd == "value":
        try:
            rec = audit.value(_load(a.ts), _load(a.mk), root=ROOT)
        except audit.InputError as e:
            for x in e.findings:
                print(f"[{x.level:7}] {x.field}: {x.message}")
            print("입력 점검에서 ERROR가 나와 평가하지 않았습니다.")
            return 1
        for x in rec["input_findings"]:
            print(f"[{x['level']:7}] {x['field']}: {x['message']}")
        res = rec["results"]
        print(f"FDM  {res['fdm_price']:,.2f}원")
        print(f"MC   {res['mc_price']:,.2f}원 ± {1.96 * res['mc_stderr']:.2f} (95%)")
        print(f"차이 {res['fdm_minus_mc']:+.2f}원 (표준오차의 {res['z_score']:+.2f}배) → {res['cross_check']}")
        print("기록:", audit.save(rec, ROOT / "runs"))
        return 0

    out = audit.reproduce(Path(a.record), ROOT)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
