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


class LoadError(Exception):
    pass


def _load(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LoadError(f"파일이 없습니다: {p}")
    except json.JSONDecodeError as e:
        raise LoadError(f"JSON 형식이 아닙니다: {p} ({e.msg}, {e.lineno}행)")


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

    try:
        if a.cmd in ("check", "value"):
            ts, mk = _load(a.ts), _load(a.mk)
    except LoadError as e:
        print(f"[ERROR  ] input: {e}")
        return 1

    if a.cmd == "check":
        maturity = ts.get("maturity_years") if isinstance(ts, dict) else None
        f = quality.check_termsheet(ts) + quality.check_market(mk, maturity)
        for x in f:
            print(f"[{x.level:7}] {x.field}: {x.message}")
        print("ERROR 있음 → 평가 불가" if quality.has_error(f) else "평가 가능")
        return 1 if quality.has_error(f) else 0

    if a.cmd == "value":
        try:
            rec = audit.value(ts, mk, root=ROOT)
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
        z = res["z_score"]
        z_txt = f"표준오차의 {z:+.2f}배" if z is not None else "표준오차 0"
        print(f"차이 {res['fdm_minus_mc']:+.2f}원 ({z_txt}) → {res['cross_check']}")
        print("기록:", audit.save(rec, ROOT / "runs"))
        return 0

    try:
        out = audit.reproduce(Path(a.record), ROOT)
    except audit.RecordError as e:
        print(f"[ERROR  ] record: {e}")
        return 1
    except audit.InputError as e:
        print(f"[ERROR  ] record: 기록의 입력이 현재 입력 점검을 통과하지 못합니다 — {e}")
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["reproduced"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
