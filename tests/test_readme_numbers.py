"""README에 적은 숫자가 실제 계산 결과 파일(reports/*.json)과 같은지 확인합니다.
결과를 다시 계산했는데 README를 안 고치면 이 테스트가 실패합니다."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def j(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def has(text):
    assert text in README, f"README에 '{text}'가 없습니다"


def test_reference_prices():
    r = j("els_validation.json")["reference"]
    has(f"{r['fdm']:,.2f}원")
    has(f"{r['mc']:,.2f}원")
    has(f"{abs(r['diff']):.2f}원")
    has(f"±{1.96 * r['mc_stderr']:.2f}원")
    p = r["redemption_prob"]
    has(f"약 {p[0]*100:.1f}%가 6개월 시점에 조기상환")
    has(f"약 {p[-1]*100:.1f}%가 낙인 손실")


def test_validation_counts():
    v = j("validation.json")
    has(f"기초 옵션 {len(v['rows'])}문제")
    has(f"{v['n_pass']}개 바로 일치, {v['n_review']}개는 원인")
    limits = j("els_validation.json")["limits"]
    assert all(x["status"] == "PASS" for x in limits)
    has(f"FDM·MC로 {len(limits)}건")


def test_numerics():
    n = j("numerics.json")
    b = [x for x in n["bgk"]["fdm"] if abs(x["vol"] - 0.22) < 1e-9][0]
    has(f"{abs(b['err_before']):.2f}원 오차")
    has(f"**{b['err_after']:.2f}원**")
    vr = n["variance_reduction"]
    has(f"오차 ±{vr[0]['stderr']:.2f}원")
    has(f"**±{vr[2]['stderr']:.2f}원**")
    g = {(x["spot"], x["crn"], x["bump"]): x for x in n["greeks"]}
    a = g[(100.0, False, 0.01)]
    has(f"+{a['gamma_mean']:.2f} ± {a['gamma_sd']:.2f}")
    c = g[(100.0, True, 0.05)]
    has(f"−{abs(c['gamma_mean']):.2f} ± {c['gamma_sd']:.2f}")
    sc = {x["scenario"]: x["change"] for x in n["scenarios"]}
    for name, label in [("기초자산 -10%", "지수 10% 하락"), ("기초자산 -30%", "지수 30% 하락"),
                        ("기초자산 -40%", "지수 40% 하락")]:
        has(f"| {label} | −{abs(sc[name]):,.0f}원 |")


def test_rannacher_and_seeds():
    ra = j("rannacher_accuracy.json")["rows"]
    rows = {r["case"]: r["rmse"] for r in ra}
    has(f"{rows['크랭크-니콜슨만, 하루 1단계']:.0f}")
    has(f"**{rows['Rannacher, 하루 1단계']:.1f}** (하루 1단계)")
    has(f"**{rows['Rannacher, 하루 8단계']:.2f}** (하루 8단계)")
    sd = j("robustness.json")["seeds"]
    has(f"포함한 비율 {sd['coverage']*100:.0f}%")
    has(f"평균 {sd['stderr_mean']:.2f}원")
    has(f"({sd['price_sd_across_seeds']:.2f}원)")


def test_test_count_in_readme():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=ROOT).stdout
    n = int(re.search(r"(\d+) tests? collected", out).group(1))
    has(f"{n}개 통과")
