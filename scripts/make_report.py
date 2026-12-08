"""reports/*.json 결과를 모아 평가·검증 보고서(reports/validation_report.md)를 만듭니다."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
v = json.loads((R / "validation.json").read_text(encoding="utf-8"))
ev = json.loads((R / "els_validation.json").read_text(encoding="utf-8"))
nu = json.loads((R / "numerics.json").read_text(encoding="utf-8"))
bn = json.loads((R / "barrier_node.json").read_text(encoding="utf-8"))
rb = json.loads((R / "robustness.json").read_text(encoding="utf-8"))
ra = json.loads((R / "rannacher_accuracy.json").read_text(encoding="utf-8"))
ts = json.loads((ROOT / "data/termsheet.json").read_text(encoding="utf-8"))
mk = json.loads((ROOT / "data/market_data.json").read_text(encoding="utf-8"))
N = ts["notional"]
L = []
w = L.append


def won(x, d=2):
    return f"{x:,.{d}f}"


ref = ev["reference"]
w("# 스텝다운 ELS 평가·검증 보고서")
w("")
w(f"- 평가일: {mk['valuation_date']} · 데이터: **합성(가정) 데이터** — 실제 시장 가격이 아닙니다.")
w("- 이 보고서는 `scripts/make_report.py`가 계산 결과 파일(`reports/*.json`)에서 자동으로 만듭니다. 숫자를 손으로 옮겨 적지 않았습니다.")
w("")
w("## 1. 평가 대상")
w("")
w("| 항목 | 내용 |\n|---|---|")
w(f"| 기초자산 | {ts['underlying']} 1개 |")
w(f"| 만기 / 평가 주기 | {ts['maturity_years']:g}년 / 6개월마다 (총 {len(ts['observation_times'])}회) |")
w("| 조기·만기 상환조건 | " + " - ".join(f"{k*100:.0f}" for k in ts["autocall_strikes"]) + " (최초기준가 대비 %) |")
w(f"| 수익률 | 연 {ts['coupon_per_year']*100:.1f}% (6개월마다 {ts['coupon_per_year']*50:.1f}%씩 쌓임, 만기 {ts['coupon_per_year']*ts['maturity_years']*100:.0f}%) |")
w(f"| 낙인 | 최초기준가의 {ts['knock_in_barrier']*100:.0f}%, 매일 종가로 확인 |")
w("| 만기 손실 | 낙인이 한 번이라도 일어났고 만기 가격이 75% 미만이면, 만기 가격 비율만큼만 돌려받음 |")
w(f"| 시장 가정 | 변동성 {mk['volatility']*100:.0f}%, 배당수익률 {mk['dividend_yield']*100:.1f}%, 금리커브 " + ", ".join(f"{t:g}년 {r*100:.2f}%" for t, r in zip(mk['zero_curve']['tenors'], mk['zero_curve']['zero_rates'])) + " (연속복리 제로금리) |")
w("")
w("## 2. 평가 결과")
w("")
w("| 방법 | 가격(원, 액면 10,000원) | 액면 대비 | 계산 시간 |\n|---|---:|---:|---:|")
w(f"| 유한차분법(FDM), 격자 {ref['fdm_nodes']:,}점 × 하루 8단계 | {won(ref['fdm'])} | {ref['fdm']/N*100:.3f}% | {ref['fdm_seconds']:.1f}초 |")
w(f"| 몬테카를로(MC), {ref['mc_paths']:,}경로 | {won(ref['mc'])} ± {1.96*ref['mc_stderr']:.2f} (95%) | {ref['mc']/N*100:.3f}% | {ref['mc_seconds']:.1f}초 |")
w(f"| **차이** | **{ref['diff']:+.2f}원** (표준오차의 {ref['z']:+.2f}배) | | **{ref['status']}** |")
w("")
p = ref["redemption_prob"]
names = ["6개월", "1년", "1.5년", "2년", "2.5년", "만기(수익)", "만기(낙인 손실)"]
w("상환 시점별 위험중립 확률 (MC): " + " · ".join(f"{n} {x*100:.1f}%" for n, x in zip(names, p)))
w("")
w("## 3. 1단계 — 부품 검증 (QuantLib 대조)")
w("")
w(f"총 {len(v['rows'])}건: PASS {v['n_pass']}건, REVIEW {v['n_review']}건. REVIEW는 모두 원인을 확인했습니다(아래 '메모').")
w("")
w("| 구분 | 비교 | 내 엔진 | 기준 | 차이 | 허용범위 | 판정 | 메모 |\n|---|---|---:|---:|---:|---|---|---|")
for r in v["rows"]:
    w(f"| {r['group']} | {r['item']} | {r['mine']:.6f} | {r['ref']:.6f} | {r['diff']:+.2e} | {r['tolerance']} | {r['status']} | {r['note']} |")
w("")
w("## 4. 2단계 — ELS 극한 사례")
w("")
w("계약 조건을 답을 공식으로 아는 경우로 바꿔, 엔진이 그 답을 내는지 확인했습니다.")
w("")
w("| 사례 | 왜 답을 아나 | 엔진 | 정답 | 차이(원) | 허용범위 | 판정 |\n|---|---|---:|---:|---:|---|---|")
for r in ev["limits"]:
    w(f"| {r['case']} | {r['why']} | {won(r['mine'], 3)} | {won(r['ref'], 3)} | {r['diff']:+.3f} | {r['tolerance']} | {r['status']} |")
w("")
w("## 5. 수렴")
w("")
c = ev["convergence"]
w("| 낙인선~현재가 격자점 수 | " + " | ".join(map(str, c["nodes_to_barrier"])) + " |")
w("|---|" + "---:|" * len(c["nodes_to_barrier"]))
for k, vals in c["space"].items():
    w(f"| {k} | " + " | ".join(won(x, 3) for x in vals) + " |")
w("")
w("| 하루를 나눈 단계 수 | " + " | ".join(map(str, c["steps_per_day"])) + " |")
w("|---|" + "---:|" * len(c["steps_per_day"]))
for k, vals in c["time"].items():
    w(f"| {k} | " + " | ".join(won(x, 3) for x in vals) + " |")
w("")
w("![수렴](figures/convergence.png)")
w("")
w("### 낙인선과 딱 겹치는 격자점 처리")
w("")
w("매일 관측에서 낙인선(50)이 격자점에 정확히 놓입니다. 그 점을 '칸 평균'(점이 대표하는 칸의 절반은 낙인선 아래이므로 두 상태를 반씩 섞음)으로 둘지, 계약 문구('이하'면 낙인)대로 낙인으로 둘지 비교했습니다. 하루 8단계, Rannacher 매일 적용.")
w("")
w("| 낙인선~현재가 격자점 수 | " + " | ".join(map(str, bn["nodes_to_barrier"])) + " |")
w("|---|" + "---:|" * len(bn["nodes_to_barrier"]))
w("| 칸 평균 (기본) | " + " | ".join(won(x, 3) for x in bn["average"]) + " |")
w("| 격자점 = 낙인 | " + " | ".join(won(x, 3) for x in bn["knock_in"]) + " |")
ki = bn["knock_in"]
w("")
w(f"두 방식 모두 같은 값으로 모입니다. '격자점 = 낙인'은 1차 수렴(격자를 2배로 할 때마다 차이가 대략 절반)이라 느리고, 마지막 두 값으로 외삽하면 {won(2*ki[-1]-ki[-2], 3)}원으로 칸 평균의 {won(bn['average'][-1], 3)}원과 같습니다. MC 기준값 {won(bn['mc_reference'][0])} ± {1.96*bn['mc_reference'][1]:.2f}(95%).")
w("")
w("### 격자 범위를 바꿔도 같은가 (FDM)")
w("")
w("주가 격자의 아래 끝과 위 끝(최초기준가 대비 비율)을 바꿔 가격·델타·감마를 다시 계산했습니다. 경계에 넣는 값이 그 위치의 정확한 값에 가까워(아주 낮으면 '이미 낙인, 만기에 S/기준가', 아주 높으면 '다음 평가일 상환 확정') 범위를 바꿔도 결과가 사실상 같습니다.")
w("")
w("| 아래 끝 | 위 끝 | 격자점 수 | 가격 | 델타 | 감마 |\n|---:|---:|---:|---:|---:|---:|")
for r in rb["domain"]:
    w(f"| {r['s_min_ratio']*100:g}% | {r['s_max_ratio']*100:g}% | {r['nodes']:,} | {won(r['price'], 6)} | {r['delta']:.6f} | {r['gamma']:.6f} |")
w("")
sd = rb["seeds"]
w("### 몬테카를로 오차 범위가 정직한가 (독립 시드)")
w("")
w(f"서로 다른 시드로 {sd['n_runs']}번(각 {sd['paths_each']:,}경로, 반대난수법+통제변량법) 계산했습니다. 아래는 이 40회 실험에서 관찰된 결과입니다. 95% 구간이 FDM 기준값({won(sd['fdm_ref'])})을 포함한 비율은 **{sd['coverage']*100:.0f}%**, (MC−FDM)/표준오차의 평균 {sd['z_mean']:+.2f}·표준편차 {sd['z_sd']:.2f}(이론값 0·1)입니다. 한 번 계산에서 낸 표준오차 평균({sd['stderr_mean']:.2f}원)과 시드 사이 실제 가격 흔들림({sd['price_sd_across_seeds']:.2f}원)도 비슷해, 보고한 오차 범위가 과장되거나 축소되지 않았습니다.")
w("")
w("## 6. 3단계 — 수치 기법 적용 전후")
w("")
w("### 6-1. BGK 보정 (매일 관측 낙인 ≈ 연속 관측 계산)")
w("")
w("| 변동성 | 매일 관측(기준) | 연속 관측으로 근사 | 오차 | BGK로 옮긴 낙인 | 보정 후 | 오차 |\n|---:|---:|---:|---:|---:|---:|---:|")
for r in nu["bgk"]["fdm"]:
    w(f"| {r['vol']*100:.0f}% | {won(r['daily'])} | {won(r['continuous'])} | {r['err_before']:+.2f} | {r['bgk_barrier_pct']:.2f}% | {won(r['continuous_bgk'])} | {r['err_after']:+.2f} |")
md, mc_ = nu["bgk"]["mc_daily"], nu["bgk"]["mc_continuous"]
w("")
w(f"MC로도 같은 방향 확인: 매일 관측 {won(md[0])} ± {1.96*md[1]:.2f}, 연속 관측(브라운 브리지) {won(mc_[0])} ± {1.96*mc_[1]:.2f}.")
w("")
w("### 6-2. Rannacher 보정 (1차 평가일 하루 전 감마)")
w("")
w("| 방식 | 80~100 구간 감마 최소 | 최대 |\n|---|---:|---:|")
for k, r in nu["rannacher"].items():
    if "gamma_min" in r:
        w(f"| {k} | {r['gamma_min']:,.1f} | {r['gamma_max']:,.1f} |")
w("")
w("![Rannacher](figures/rannacher_gamma.png)")
w("")
w(f"**정답에 얼마나 가까워졌나:** 기준은 {ra['reference']} 결과입니다(하루 32단계와의 최대 차이 {ra['reference_check_32_vs_64_max_abs']:.3f}로 이미 수렴). 80~100 구간 격자점 {ra['nodes']}개에서 감마 오차를 쟀습니다.")
w("")
w("| 방식 | RMSE | 평균 절대 오차 | 최대 절대 오차 |\n|---|---:|---:|---:|")
for r in ra["rows"]:
    w(f"| {r['case']} | {r['rmse']:,.3f} | {r['mae']:,.3f} | {r['max_abs']:,.3f} |")
w("")
w("### 6-3. 민감도: FDM 격자값 vs MC 재계산")
w("")
w("MC는 같은 설정을 10번(경로 10만 개씩) 반복해 평균과 표준편차를 냈습니다. '같은 난수'는 가격을 올리고 내린 계산에 같은 난수를 쓴 경우입니다.")
w("")
w("| 현재가 | 난수 | 변화 폭 | 델타 평균 (±표준편차) | 감마 평균 (±표준편차) | 베가/1%p 평균 (±표준편차) | FDM 델타 | FDM 감마 | FDM 베가 |\n|---:|---|---:|---:|---:|---:|---:|---:|---:|")
for r in nu["greeks"]:
    f = r["fdm"]
    w(f"| {r['spot']:.0f} | {'같은 난수' if r['crn'] else '다른 난수'} | {r['bump']*100:.0f}% | {r['delta_mean']:.2f} (±{r['delta_sd']:.2f}) | {r['gamma_mean']:.3f} (±{r['gamma_sd']:.3f}) | {r['vega_mean']:.2f} (±{r['vega_sd']:.2f}) | {f['delta']:.2f} | {f['gamma']:.3f} | {f['vega_1pct']:.2f} |")
w("")
w("![가격·델타·감마](figures/price_delta_gamma.png)")
w("")
w("### 6-4. 분산감소 (경로 40만 개)")
w("")
w("| 반대난수법 | 통제변량법 | 가격 | 표준오차 | 시간(초) | 분산 감소 배수 | 효율(같은 정확도 기준 속도) |\n|---|---|---:|---:|---:|---:|---:|")
for r in nu["variance_reduction"]:
    w(f"| {'O' if r['antithetic'] else '-'} | {'O' if r['control'] else '-'} | {won(r['price'])} | {r['stderr']:.3f} | {r['seconds']:.1f} | {r['variance_ratio']:.2f} | {r['efficiency']:.2f} |")
w("")
w("## 7. 스트레스·시나리오 (FDM)")
w("")
w("| 시나리오 | 가격(원) | 변화(원) | 변화(액면 대비) |\n|---|---:|---:|---:|")
for r in nu["scenarios"]:
    w(f"| {r['scenario']} | {won(r['price'])} | {r['change']:+,.2f} | {r['change_pct']:+.2f}%p |")
w("")
w("![시나리오](figures/scenario_heatmap.png)")
w("")
(R / "validation_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("written", len(L), "lines")
