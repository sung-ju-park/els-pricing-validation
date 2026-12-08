import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elsval import analytic, audit, fdm, mc, quality  # noqa: E402
from elsval.market import Market, ZeroCurve, load_market_raw, market_from_raw  # noqa: E402
from elsval.termsheet import els_from_raw, load_termsheet_raw  # noqa: E402

TS = load_termsheet_raw(ROOT / "data/termsheet.json")
MK = load_market_raw(ROOT / "data/market_data.json")
E = els_from_raw(TS)
M = market_from_raw(MK)
FAST = dict(nodes_to_barrier=120, steps_per_day=2, rannacher="all")


# ------------------------------------------------ 입력 점검
def test_default_inputs_have_no_error():
    f = quality.check_termsheet(TS) + quality.check_market(MK, TS["maturity_years"])
    assert not quality.has_error(f)
    assert any(x.field == "data_type" for x in f)      # 합성 데이터 경고는 꼭 나와야 함


@pytest.mark.parametrize("patch,field", [
    ({"knock_in_barrier": 0.95}, "knock_in_barrier"),          # 낙인이 상환조건보다 높음
    ({"observation_times": [0.5, 0.5, 1.5, 2.0, 2.5, 3.0]}, "observation_times"),
    ({"autocall_strikes": [0.9, 0.9, 0.85]}, "autocall_strikes"),
])
def test_termsheet_errors(patch, field):
    f = quality.check_termsheet({**TS, **patch})
    assert any(x.level == "ERROR" and x.field == field for x in f)


def test_market_errors_and_reviews():
    bad = json.loads(json.dumps(MK))
    bad["volatility"] = 22            # % 로 잘못 넣음
    bad["zero_curve"]["tenors"] = [0.25, 0.5, 0.5, 2.0, 3.0, 5.0]
    f = quality.check_market(bad, 3.0)
    assert any(x.level == "ERROR" and x.field == "volatility" for x in f)
    assert any(x.level == "ERROR" and "tenors" in x.field for x in f)
    odd = json.loads(json.dumps(MK))
    odd["zero_curve"]["zero_rates"][3] = 0.0568     # 한 점만 3%p 튐
    f = quality.check_market(odd, 3.0)
    assert any(x.level == "REVIEW" and x.field == "zero_curve" for x in f)


def test_value_stops_on_error():
    with pytest.raises(audit.InputError):
        audit.load_and_check({**TS, "knock_in_barrier": 0.95}, MK)


# ------------------------------------------------ 부품 검증
def test_bs_put_call_parity():
    r, T = M.curve.flat_equivalent(3.0), 3.0
    c = analytic.bs_price(100, 95, T, r, M.div, M.vol, "call")
    p = analytic.bs_price(100, 95, T, r, M.div, M.vol, "put")
    assert c - p == pytest.approx(100 * math.exp(-M.div * T) - 95 * math.exp(-r * T), abs=1e-12)


def test_fdm_european_matches_formula():
    r = M.curve.flat_equivalent(1.0)
    ref = analytic.bs_price(100, 100, 1.0, r, M.div, M.vol, "put")
    assert fdm.price_european(100, 100, 1.0, M, "put").price == pytest.approx(ref, abs=1e-3)


def test_fdm_continuous_barrier_matches_formula():
    r = M.curve.flat_equivalent(1.0)
    flat = Market(100, ZeroCurve((1.0,), (r,)), M.vol, M.div)
    ref = analytic.down_in_put(100, 100, 70, 1.0, r, M.div, M.vol)
    assert fdm.price_down_in_put(100, 100, 70, 1.0, flat).price == pytest.approx(ref, abs=5e-4)


def test_quantlib_barrier_formula_agrees():
    ql = pytest.importorskip("QuantLib")  # noqa: F841
    from elsval import qlref
    r = M.curve.flat_equivalent(1.0)
    qlref.setup(M)
    q = qlref.down_in_put(M, 100, 70, 1.0, qlref.flat_handle(r)).NPV()
    assert analytic.down_in_put(100, 100, 70, 1.0, r, M.div, M.vol) == pytest.approx(q, abs=1e-10)


# ------------------------------------------------ ELS 극한 사례
def test_els_no_autocall_no_ki_is_bond():
    e1 = E.with_(strikes=(50.0,) * 6, ki_barrier=0.02)
    ans = E.notional * (1 + E.coupons[-1]) * float(M.curve.df(3.0))
    assert fdm.price_els(e1, M, **FAST).price == pytest.approx(ans, abs=0.05)
    assert mc.price_els(e1, M, n_paths=20_000).price == pytest.approx(ans, abs=1e-6)


def test_els_without_autocall_equals_bond_minus_down_in_put():
    e2 = E.with_(strikes=(50.0,) * 5 + (1.0,), coupon_per_year=0.0)
    dip = fdm.price_down_in_put(100, 100, 50, 3.0, M, "daily_close", nodes_to_barrier=120, steps_per_day=2).price
    ans = E.notional * float(M.curve.df(3.0)) - E.notional / 100 * dip
    # 거친 격자에서는 두 함수의 만기 지급 처리(셀 평균 여부)가 달라 1원 안팎 차이. 촘촘한 격자에서는 0.03원(리포트 참고)
    assert fdm.price_els(e2, M, **FAST).price == pytest.approx(ans, abs=1.0)


def test_els_mc_and_fdm_agree():
    f = fdm.price_els(E, M, **FAST).price
    r = mc.price_els(E, M, n_paths=200_000, seed=4, antithetic=True, control=True)
    assert abs(f - r.price) <= 3 * r.stderr + 1.0     # FDM 거친 격자 오차 1원 허용


def test_els_price_falls_when_vol_rises():
    lo = fdm.price_els(E, M.bumped(vol=0.18), **FAST).price
    hi = fdm.price_els(E, M.bumped(vol=0.26), **FAST).price
    assert hi < lo            # ELS 투자자는 변동성을 판 것과 같음


# ------------------------------------------------ 재현성·회귀
def test_mc_same_seed_same_price():
    a = mc.price_els(E, M, n_paths=30_000, seed=99, antithetic=True, control=True)
    b = mc.price_els(E, M, n_paths=30_000, seed=99, antithetic=True, control=True)
    assert a.price == b.price and a.stderr == b.stderr


REGRESSION_FAST_FDM = 10002.408241  # 이 설정으로 처음 확정한 값. 코드를 고친 뒤 바뀌면 이유를 확인해야 함


def test_regression_fdm_price():
    assert fdm.price_els(E, M, nodes_to_barrier=60, steps_per_day=2, rannacher="all").price == pytest.approx(
        REGRESSION_FAST_FDM, abs=1e-5)


def test_antithetic_pairs_stay_within_chunk():
    """반대난수법 짝은 같은 묶음 안의 +Z/−Z끼리 지어야 함 (짝짓기 버그 회귀 방지).
    지급액이 만기 주가에 비례하는 경우(첫날 낙인·조기상환 불가)는 +Z/−Z가 서로 크게 상쇄되므로,
    여러 묶음으로 나눠도 표준오차가 기본 방식보다 확실히 작아야 한다. 짝을 잘못 지으면 거의 같아진다."""
    e3 = E.with_(strikes=(50.0,) * 6, ki_barrier=1.5)
    plain = mc.price_els(e3, M, n_paths=40_000, seed=21, chunk=10_000)
    anti = mc.price_els(e3, M, n_paths=40_000, seed=21, antithetic=True, chunk=10_000)
    assert anti.n_paths == 40_000 and anti.extra["independent_samples"] == 20_000
    assert anti.stderr < 0.5 * plain.stderr


def test_audit_save_never_overwrites(tmp_path):
    rec = {"run_id": "TEST-1", "inputs": {}}
    p = audit.save(rec, tmp_path)
    assert p.exists()
    with pytest.raises(FileExistsError):
        audit.save(rec, tmp_path)


# ------------------------------------------------ 엔진 직접 호출 시 잘못된 입력 차단
@pytest.mark.parametrize("engine", ["fdm", "mc"])
def test_engines_reject_unknown_monitoring(engine):
    with pytest.raises(ValueError):
        if engine == "fdm":
            fdm.price_els(E, M, monitoring="daily")          # 오타: daily_close가 아님
        else:
            mc.price_els(E, M, n_paths=1000, monitoring="daily")


def test_engines_reject_off_grid_observation_dates():
    off = E.with_(obs_times=(0.5, 1.0, 1.5, 2.0, 2.5, 3.001))
    with pytest.raises(ValueError):
        fdm.price_els(off, M, nodes_to_barrier=60)
    with pytest.raises(ValueError):
        mc.price_els(off, M, n_paths=1000)
    f = quality.check_termsheet({**TS, "observation_times": [0.5, 1.0, 1.5, 2.0, 2.5, 3.001], "maturity_years": 3.001})
    assert any(x.level == "ERROR" and x.field == "observation_times" for x in f)


def test_odd_paths_with_antithetic():
    r = mc.price_european(100, 100, 1.0, M, "put", n_paths=10_001, antithetic=True)
    assert r.n_paths == 10_002
    r = mc.price_down_in_put(100, 100, 70, 1.0, M, n_paths=10_001, antithetic=True)
    assert r.n_paths == 10_002


@pytest.mark.parametrize("field,value", [
    ("volatility", float("nan")), ("spot", float("inf")), ("dividend_yield", "1.8%"),
])
def test_market_fuzz_rejects_non_numbers(field, value):
    bad = {**MK, field: value}
    assert quality.has_error(quality.check_market(bad, 3.0))


@pytest.mark.parametrize("patch", [
    {"maturity_years": -3.0}, {"coupon_per_year": float("nan")}, {"trading_days_per_year": 0},
    {"autocall_strikes": [0.9, None, 0.85, 0.85, 0.8, 0.75]}, {"observation_times": []},
])
def test_termsheet_fuzz_rejects_bad_values(patch):
    assert quality.has_error(quality.check_termsheet({**TS, **patch}))


def test_fdm_rejects_grid_not_covering_barrier():
    with pytest.raises(ValueError):
        fdm.price_els(E, M, s_min_ratio=0.6)              # 아래 끝이 낙인선(0.5)보다 위


# ------------------------------------------------ 3차 리뷰: 입력 방어, 커브 설정, 재현 판정
@pytest.mark.parametrize("patch", [
    {"valuation_date": None}, {"valuation_date": 20261208}, {"zero_curve": None},
    {"zero_curve": {"tenors": "1,2,3", "zero_rates": [0.02]}},
])
def test_market_bad_types_return_error_not_crash(patch):
    f = quality.check_market({**MK, **patch}, 3.0)       # 예외 없이 ERROR로 돌려줘야 함
    assert quality.has_error(f)


@pytest.mark.parametrize("key,value", [("compounding", "annual"), ("interpolation", "cubic_spline")])
def test_unsupported_curve_settings_rejected(key, value):
    bad = json.loads(json.dumps(MK))
    bad["zero_curve"][key] = value
    assert quality.has_error(quality.check_market(bad, 3.0))
    with pytest.raises(ValueError):
        market_from_raw(bad)


def test_reproduce_detects_change_in_any_result(tmp_path):
    small = {"fdm": {"nodes_to_barrier": 60, "steps_per_day": 1, "theta": 0.5, "rannacher": "all", "cell_avg": True},
             "mc": {"n_paths": 20_000, "seed": 3, "antithetic": True, "control": True}}
    rec = audit.value(TS, MK, small, ROOT)
    p = audit.save(rec, tmp_path)
    assert audit.reproduce(p, ROOT)["verdict"] == "REPRODUCED"
    tampered = json.loads(p.read_text(encoding="utf-8"))
    tampered["results"]["fdm_gamma"] += 0.01               # 가격은 그대로, 감마만 다르게
    p2 = tmp_path / "tampered.json"
    p2.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    out = audit.reproduce(p2, ROOT)
    assert out["verdict"] == "NOT_REPRODUCED" and "fdm_gamma" in out["differences"]


# ------------------------------------------------ 4차 리뷰: 상위 함수 방어, 엔진 입력 통일, 표준오차 0
@pytest.mark.parametrize("ts_raw", [[1, 2, 3], "termsheet", None])
def test_load_and_check_bad_termsheet_types(ts_raw):
    with pytest.raises(audit.InputError) as e:
        audit.load_and_check(ts_raw, MK)
    assert any(f.level == "ERROR" for f in e.value.findings)


def test_cli_check_bad_files(tmp_path):
    from elsval import cli
    p = tmp_path / "ts.json"
    for content in ("[1, 2, 3]", "null", "\"x\"", "{not json"):
        p.write_text(content, encoding="utf-8")
        assert cli.main(["check", "--ts", str(p)]) == 1          # 예외 없이 ERROR로 끝나야 함
    assert cli.main(["check", "--ts", str(tmp_path / "없는파일.json")]) == 1


@pytest.mark.parametrize("kw", [
    {"steps_per_day": 2.5}, {"nodes_to_barrier": 10.0}, {"stop_day": -1}, {"stop_day": 756},
    {"theta": 1.5}, {"s_max_ratio": float("nan")}, {"cell_avg": "yes"},
])
def test_fdm_els_rejects_bad_settings(kw):
    with pytest.raises(ValueError):
        fdm.price_els(E, M, **{"nodes_to_barrier": 60, **kw})


@pytest.mark.parametrize("call", [
    lambda: fdm.price_european(100, 100, 1.0, M, "putt"),
    lambda: fdm.price_european(100, -1, 1.0, M),
    lambda: fdm.price_european(100, 100, 0.3, M),               # 0.3년 = 75.6거래일 → 격자에 안 맞음
    lambda: fdm.price_down_in_put(100, 100, 120, 1.0, M),       # 배리어가 현재가보다 위
    lambda: fdm.price_down_in_put(100, 100, 70, 1.0, M, nodes_to_barrier=1.5),
    lambda: mc.price_european(100, 100, 1.0, M, n_paths=1),
    lambda: mc.price_european(100, 100, float("inf"), M),
    lambda: mc.price_down_in_put(100, 100, 70, 1.0, M, n_paths=1000.0),
    lambda: mc.price_els(E, M, n_paths=10_000, chunk=5_000.5),
    lambda: mc.price_els(E, M.bumped(vol=float("nan")), n_paths=1000),
])
def test_engines_raise_clear_value_errors(call):
    with pytest.raises(ValueError):
        call()


def test_value_handles_zero_mc_stderr():
    """모든 경로의 지급액이 같아 MC 표준오차가 0이 되는 경우에도 0으로 나누지 않고 판정해야 함."""
    from unittest import mock
    small = {"fdm": {"nodes_to_barrier": 60, "steps_per_day": 1, "theta": 0.5, "rannacher": "all", "cell_avg": True},
             "mc": {"n_paths": 2_000, "seed": 1, "antithetic": False, "control": False}}
    f_price = fdm.price_els(E, M, **small["fdm"]).price
    for mc_price, expect in [(f_price, "PASS"), (f_price + 1.0, "REVIEW")]:
        fake = mc.MCResult(mc_price, 0.0, 2_000, 0.0, {"redemption_prob": [1.0] + [0.0] * 6})
        with mock.patch.object(mc, "price_els", return_value=fake):
            rec = audit.value(TS, MK, small, ROOT)
        assert rec["results"]["cross_check"] == expect
        assert (rec["results"]["z_score"] == 0.0) if expect == "PASS" else (rec["results"]["z_score"] is None)


# ------------------------------------------------ 5차 리뷰: 커브 구조, U/1−U 짝, Boolean, reproduce 예외
@pytest.mark.parametrize("curve", [
    ZeroCurve((0.5, 1.0, 2.0), (0.02, 0.025)),          # 개수 다름
    ZeroCurve((1.0, 0.5, 2.0), (0.02, 0.025, 0.03)),    # 순서 뒤죽박죽
    ZeroCurve((), ()),                                   # 비어 있음
    ZeroCurve((0.5, 0.5, 2.0), (0.02, 0.025, 0.03)),    # 중복 만기
])
def test_engines_reject_broken_curve_objects(curve):
    bad = Market(100.0, curve, 0.22, 0.018)
    with pytest.raises(ValueError):
        fdm.price_els(E, bad, nodes_to_barrier=60)
    with pytest.raises(ValueError):
        mc.price_els(E, bad, n_paths=1000)


def test_continuous_antithetic_uniforms_are_paired():
    rng = np.random.default_rng(0)
    u = mc._uniforms(rng, 10, True)
    assert np.allclose(u[:5] + u[5:], 1.0)


@pytest.mark.parametrize("call", [
    lambda: fdm.price_european(100, 100, 1.0, M, rannacher="false"),
    lambda: fdm.price_european(100, 100, 1.0, M, cell_avg=1),
    lambda: fdm.price_down_in_put(100, 100, 70, 1.0, M, rannacher="false"),
    lambda: mc.price_els(E, M, n_paths=1000, antithetic="yes"),
    lambda: mc.price_european(100, 100, 1.0, M, antithetic=1),
])
def test_boolean_settings_must_be_bool(call):
    with pytest.raises(ValueError):
        call()


def test_cli_reproduce_bad_records(tmp_path):
    from elsval import cli
    good = audit.value(TS, MK, {"fdm": {"nodes_to_barrier": 60, "steps_per_day": 1, "theta": 0.5, "rannacher": "all",
                                       "cell_avg": True},
                                "mc": {"n_paths": 2_000, "seed": 1, "antithetic": False, "control": False}}, ROOT)
    cases = {"missing": None, "broken.json": "{not json", "list.json": "[1, 2]"}
    no_results = {k: v for k, v in good.items() if k != "results"}
    bad_hash = json.loads(json.dumps(good)); bad_hash["inputs"]["market"]["volatility"] = 0.30
    for name, content in cases.items():
        p = tmp_path / name
        if content is not None:
            p.write_text(content, encoding="utf-8")
        assert cli.main(["reproduce", str(p)]) == 1
    for name, rec in {"no_results.json": no_results, "bad_hash.json": bad_hash}.items():
        p = tmp_path / name
        p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        assert cli.main(["reproduce", str(p)]) == 1
