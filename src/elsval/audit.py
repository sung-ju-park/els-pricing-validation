"""입력 불러오기 + 점검 + 평가 기록(재현용).

평가 한 번마다 '무엇을 넣어 어떻게 계산했는지'를 JSON으로 남깁니다.
같은 기록 파일로 다시 돌리면 같은 숫자가 나와야 합니다(난수 시드까지 저장).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import fdm, mc, quality
from .market import market_from_raw
from .termsheet import els_from_raw

MODEL_VERSION = "0.1.0"


def sha256_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def git_dirty(root: Path) -> bool | None:
    """커밋하지 않은 코드 변경이 있으면 True (그 상태의 코드는 커밋 번호만으로 다시 만들 수 없음)."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=root,
                             capture_output=True, text=True, check=True)
        return bool(out.stdout.strip())
    except Exception:
        return None


def source_sha256() -> str:
    """가격 계산에 쓰이는 소스 코드(src/elsval/*.py)만의 지문. 보고서·README만 바뀐 커밋에는 영향받지 않습니다."""
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def dependency_versions() -> dict:
    import scipy
    v = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    try:
        import QuantLib as ql
        v["QuantLib"] = ql.__version__
    except ImportError:
        v["QuantLib"] = None
    return v


class InputError(Exception):
    def __init__(self, findings):
        self.findings = findings
        super().__init__("입력 점검에서 ERROR가 나와 평가를 멈췄습니다: "
                         + "; ".join(f"{f.field}: {f.message}" for f in findings if f.level == "ERROR"))


def load_and_check(ts_raw, mk_raw):
    maturity = ts_raw.get("maturity_years") if isinstance(ts_raw, dict) else None
    f = quality.check_termsheet(ts_raw)
    f += quality.check_market(mk_raw, maturity)
    if quality.has_error(f):
        raise InputError(f)
    return els_from_raw(ts_raw), market_from_raw(mk_raw), f


DEFAULT_SETTINGS = {
    "fdm": {"nodes_to_barrier": 480, "steps_per_day": 8, "theta": 0.5, "rannacher": "all", "cell_avg": True},
    "mc": {"n_paths": 1_000_000, "seed": 20261208, "antithetic": True, "control": True},
}


def value(ts_raw: dict, mk_raw: dict, settings: dict | None = None, root: Path | None = None) -> dict:
    """ELS 한 건을 FDM·MC 두 엔진으로 평가하고 기록(dict)을 만듭니다."""
    settings = settings or DEFAULT_SETTINGS
    els, market, findings = load_and_check(ts_raw, mk_raw)
    f = fdm.price_els(els, market, **settings["fdm"])
    m = mc.price_els(els, market, **settings["mc"])
    diff = f.price - m.price
    if m.stderr > 0:
        z = diff / m.stderr
        cross = "PASS" if abs(z) <= 3 else "REVIEW"
    else:
        # 모든 경로의 지급액이 같아 표준오차가 0인 경우(결정론적 상품·극한 조건): 두 값이 같아야 PASS
        z = 0.0 if abs(diff) <= 1e-6 * max(1.0, abs(f.price)) else float("inf")
        cross = "PASS" if z == 0.0 else "REVIEW"
    _, delta, gamma = f.greeks()
    j = f.grid.j0 - 1
    now = datetime.now(timezone.utc)
    rec = {
        "run_id": now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6],
        "run_at": now.isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION,
        "code_commit": git_commit(root or Path.cwd()),
        "source_sha256": source_sha256(),
        "code_dirty": git_dirty(root or Path.cwd()),
        "versions": dependency_versions(),
        "inputs": {"termsheet": ts_raw, "market": mk_raw,
                   "termsheet_sha256": sha256_of(ts_raw), "market_sha256": sha256_of(mk_raw)},
        "settings": settings,
        "settings_sha256": sha256_of(settings),
        "input_findings": quality.as_dicts(findings),
        "results": {
            "fdm_price": f.price, "fdm_seconds": round(f.seconds, 2),
            "mc_price": m.price, "mc_stderr": m.stderr, "mc_seconds": round(m.seconds, 2),
            "fdm_minus_mc": diff, "z_score": z if math.isfinite(z) else None,
            "cross_check": cross,
            "fdm_delta": float(delta[j]), "fdm_gamma": float(gamma[j]),
            "redemption_prob": m.extra["redemption_prob"],
        },
    }
    return rec


def save(rec: dict, out_dir: Path) -> Path:
    """실행마다 새 파일. 같은 입력을 다시 평가해도 예전 기록을 덮어쓰지 않습니다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"run_{rec['run_id']}.json"
    with open(p, "x", encoding="utf-8") as f:          # 'x': 이미 있으면 에러 (덮어쓰기 방지)
        f.write(json.dumps(rec, ensure_ascii=False, indent=2))
    return p


class RecordError(Exception):
    """재현할 기록 파일을 읽을 수 없거나 내용이 손상된 경우."""


REQUIRED_RECORD_KEYS = ("inputs", "settings", "results", "model_version")


def load_record(path: Path) -> dict:
    try:
        old = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RecordError(f"기록 파일이 없습니다: {path}")
    except json.JSONDecodeError as e:
        raise RecordError(f"기록 파일이 JSON 형식이 아닙니다: {path} ({e.msg}, {e.lineno}행)")
    if not isinstance(old, dict):
        raise RecordError("기록 파일의 최상위가 JSON 객체가 아닙니다.")
    missing = [k for k in REQUIRED_RECORD_KEYS if k not in old]
    if missing:
        raise RecordError(f"기록에 필요한 항목이 없습니다: {missing}")
    inp = old["inputs"]
    if not isinstance(inp, dict) or not all(k in inp for k in ("termsheet", "market", "termsheet_sha256", "market_sha256")):
        raise RecordError("기록의 inputs에 계약·시장 데이터 또는 그 해시가 없습니다.")
    if not isinstance(old["results"], dict) or not old["results"]:
        raise RecordError("기록의 results가 비어 있거나 객체가 아닙니다.")
    if sha256_of(inp["termsheet"]) != inp["termsheet_sha256"] or sha256_of(inp["market"]) != inp["market_sha256"]:
        raise RecordError("기록에 저장된 입력과 그 해시가 맞지 않습니다. 기록이 수정·손상됐을 수 있어 재현을 진행하지 않습니다.")
    if "settings_sha256" in old and sha256_of(old["settings"]) != old["settings_sha256"]:
        raise RecordError("기록에 저장된 계산 설정과 그 해시가 맞지 않습니다.")
    return old


def reproduce(path: Path, root: Path | None = None) -> dict:
    """저장된 기록의 입력·설정으로 다시 평가해 숫자가 같은지 확인합니다."""
    old = load_record(path)
    new = value(old["inputs"]["termsheet"], old["inputs"]["market"], old["settings"], root)
    def flat(d, prefix=""):
        out = {}
        for k, v in d.items():
            if isinstance(v, (list, tuple)):
                for i, x in enumerate(v):
                    out[f"{prefix}{k}[{i}]"] = x
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[prefix + k] = v
        return out

    # 실행 시간은 컴퓨터 상태에 따라 달라지므로 비교에서 뺌. 나머지 숫자 결과는 전부 비교.
    skip = {"fdm_seconds", "mc_seconds"}
    o, n = flat(old["results"]), flat(new["results"])
    keys = sorted((set(o) | set(n)) - skip)
    diffs = {k: (n.get(k, float("nan")) - o.get(k, float("nan"))) for k in keys}
    labels_same = all(old["results"].get(k) == new["results"].get(k)
                      for k in old["results"] if isinstance(old["results"][k], str))
    same_inputs = (sha256_of(old["inputs"]["termsheet"]) == old["inputs"]["termsheet_sha256"]
                   and sha256_of(old["inputs"]["market"]) == old["inputs"]["market_sha256"]
                   and sha256_of(old["settings"]) == old.get("settings_sha256", sha256_of(old["settings"])))
    numbers_match = labels_same and all(abs(v) < 1e-9 for v in diffs.values())   # NaN이면 False
    same_code = (old.get("source_sha256") is not None and old.get("source_sha256") == new.get("source_sha256")
                 and old["model_version"] == new["model_version"])
    same_versions = old.get("versions") == new.get("versions")
    if same_inputs and numbers_match and same_code and same_versions:
        verdict = "REPRODUCED"            # 같은 입력·코드·라이브러리로 같은 숫자
    elif same_inputs and numbers_match:
        verdict = "SAME_NUMBERS_DIFFERENT_ENV"   # 숫자는 같지만 코드나 라이브러리 버전이 다름
    else:
        verdict = "NOT_REPRODUCED"
    return {"verdict": verdict, "reproduced": verdict == "REPRODUCED",
            "inputs_unchanged": same_inputs, "numbers_match": numbers_match,
            "compared_results": len(keys),
            "differences": {k: v for k, v in diffs.items() if not abs(v) < 1e-9},
            "max_abs_diff": max((abs(v) for v in diffs.values()), default=0.0),
            "same_code": same_code, "same_versions": same_versions,
            "old": {"run_id": old.get("run_id"), "commit": old["code_commit"],
                    "source_sha256": old.get("source_sha256"), "versions": old.get("versions")},
            "new": {"commit": new["code_commit"], "source_sha256": new.get("source_sha256"),
                    "versions": new.get("versions")}}
