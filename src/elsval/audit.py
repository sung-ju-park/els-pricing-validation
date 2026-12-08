"""입력 불러오기 + 점검 + 평가 기록(재현용).

평가 한 번마다 '무엇을 넣어 어떻게 계산했는지'를 JSON으로 남깁니다.
같은 기록 파일로 다시 돌리면 같은 숫자가 나와야 합니다(난수 시드까지 저장).
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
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


class InputError(Exception):
    def __init__(self, findings):
        self.findings = findings
        super().__init__("입력 점검에서 ERROR가 나와 평가를 멈췄습니다: "
                         + "; ".join(f"{f.field}: {f.message}" for f in findings if f.level == "ERROR"))


def load_and_check(ts_raw: dict, mk_raw: dict):
    f = quality.check_termsheet(ts_raw)
    f += quality.check_market(mk_raw, ts_raw.get("maturity_years"))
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
    z = (f.price - m.price) / m.stderr
    _, delta, gamma = f.greeks()
    j = f.grid.j0 - 1
    rec = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION,
        "code_commit": git_commit(root or Path.cwd()),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "inputs": {"termsheet": ts_raw, "market": mk_raw,
                   "termsheet_sha256": sha256_of(ts_raw), "market_sha256": sha256_of(mk_raw)},
        "settings": settings,
        "input_findings": quality.as_dicts(findings),
        "results": {
            "fdm_price": f.price, "fdm_seconds": round(f.seconds, 2),
            "mc_price": m.price, "mc_stderr": m.stderr, "mc_seconds": round(m.seconds, 2),
            "fdm_minus_mc": f.price - m.price, "z_score": z,
            "cross_check": "PASS" if abs(z) <= 3 else "REVIEW",
            "fdm_delta": float(delta[j]), "fdm_gamma": float(gamma[j]),
            "redemption_prob": m.extra["redemption_prob"],
        },
    }
    return rec


def save(rec: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"run_{rec['inputs']['termsheet_sha256'][:8]}_{rec['inputs']['market_sha256'][:8]}.json"
    p = out_dir / name
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def reproduce(path: Path, root: Path | None = None) -> dict:
    """저장된 기록의 입력·설정으로 다시 평가해 숫자가 같은지 확인합니다."""
    old = json.loads(Path(path).read_text(encoding="utf-8"))
    new = value(old["inputs"]["termsheet"], old["inputs"]["market"], old["settings"], root)
    keys = ["fdm_price", "mc_price", "mc_stderr"]
    diffs = {k: new["results"][k] - old["results"][k] for k in keys}
    same_inputs = (sha256_of(old["inputs"]["termsheet"]) == old["inputs"]["termsheet_sha256"]
                   and sha256_of(old["inputs"]["market"]) == old["inputs"]["market_sha256"])
    return {"inputs_unchanged": same_inputs, "diffs": diffs,
            "reproduced": same_inputs and all(abs(v) < 1e-9 for v in diffs.values()),
            "old_commit": old["code_commit"], "new_commit": new["code_commit"]}
