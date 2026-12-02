"""Write an evidence summary of whichever binary cohort has actually arrived."""
import argparse
import json
from pathlib import Path

import pandas as pd

from paths import HERE


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",nargs="?",type=Path,default=HERE/"historical_38")
    out=parser.parse_args().output.resolve()
    facts=json.loads((out/"checks.json").read_bytes())
    checked=json.loads((out/"independent_check.json").read_bytes())
    assert checked["passed"]
    def read(n):
        return pd.read_csv(out/n,dtype={"digits":str})
    paths=read("path_endpoints.csv")
    paths=paths[paths.split.eq("validation")]
    cond=read("endpoint_conditions.csv")
    scores=read("fit_scores.csv")
    contrasts=read("bias_contrasts_condition.csv")
    direction=read("direction_conditions.csv")
    pairs=sorted(paths.digits.unique())
    lines=["# 숫자쌍 회복곡선 분석","",
      f"분석에는 고유 이진 경로 {facts['path_count']}개, validation {facts['validation']:,}관측, test {facts['test']:,}관측이 있다. "
      f"0~5 epoch는 {facts['path_count']}경로, 20 epoch까지의 공통 시점 외삽 검증과 후기 변동은 {facts['complete20']}경로에서 계산했다. "
      f"수집된 숫자쌍은 {', '.join('·'.join(p) for p in pairs)}이다. [경로별 범위](path_coverage.csv) · [근거 파일과 해시](source_segments.csv)",
      "","## 초기 변화와 후기 변동","",
      "아래 예시는 사전에 고정한 노출 4 epoch와 p=.99이다. 평균과 표본 표준편차의 반복 단위는 각 조건의 seed 42·43·44이다. "
      "후기 폭은 (10,20] 매 epoch 안에서 모든 step의 선형 추세를 제거한 잔차의 P95−P5이다.","",
      "| 숫자쌍 | 데이터셋 | Q0 (%) | 첫 회복 epoch Q 변화 (pp) | 20 epoch Q (%) | 후기 폭 (pp) |",
      "|---|---|---:|---:|---:|---:|"]
    show=cond[(cond.split=="validation")&(cond.exposure==4)&(cond.p==.99)]
    def cell(df,metric):
        r=df[df.metric.eq(metric)]
        if len(r)!=1 or r.effective_n.iat[0]==0:return "미관측"
        return f"{r['mean'].iat[0]:.3f} ± {r.sample_sd.iat[0]:.3f} (n={r.effective_n.iat[0]})"
    for (pair,ds),g in show.groupby(["digits","dataset"]):
        lines.append("| "+" | ".join(["·".join(pair),ds,*(cell(g,m) for m in ("Q0_pct","delta_Q1_pp","Q20_pct","late_width_pp"))])+" |")
    lines.extend(["","같은 예시 조건의 편향군에서 중립군을 뺀 seed 대응 차이도 아래에 제시한다. 초기 Q 수준과 회복량은 별도로 비교한다.","",
      "| 숫자쌍 | 데이터셋 | 편향−중립의 Q0 차이 (pp) | 첫 epoch 회복량 차이 (pp) | 후기 폭 차이 (pp) |",
      "|---|---|---:|---:|---:|"])
    for (pair,ds),g in contrasts[(contrasts.split=="validation")&(contrasts.exposure==4)&(contrasts.p==.99)].groupby(["digits","dataset"]):
        lines.append("| "+" | ".join(["·".join(pair),ds,*(cell(g,"biased_minus_neutral_"+m) for m in ("Q0_pct","delta_Q1_pp","late_width_pp"))])+" |")
    lines.extend(["","[개별 seed와 조건 요약](endpoint_conditions.csv) · [중립과 대응한 모든 조건](bias_contrasts_condition.csv) · "
      "[공통 제시 수의 초기 변화](early_common_samples_conditions.csv) · [추세 제거 전후 폭](path_endpoints.csv)","","## 곡선 적합과 외삽","",
      "후보식은 0~5 epoch의 21개 관측으로 적합했다. 외삽 오차는 5 epoch 이후 20 epoch까지 60개의 별도 관측에서 계산했다. "
      "아래는 경로별 최소 RMSE와의 차이가 0.01 pp 이내인 경로 수이다. 한 경로가 여러 후보에 포함될 수 있다. "
      "경로 수는 서술적 집계이며 독립적인 seed 수로 사용하지 않는다.","",
      "| 구간 | 숫자쌍 | 검산 경로 수 | 상수 | 로그 | 역수 포화 | 지수 포화 | 후보 2개 이상 동률 |",
      "|---|---|---:|---:|---:|---:|---:|---:|"])
    for part in ("train","forecast"):
        for pair,d in scores.groupby("digits"):
            valid=d[d[f"{part}_rmse_pp"].notna()]
            tab=valid.pivot(index=["dataset","seed","p","exposure"],columns="model",values=f"{part}_tied_best").fillna(False)
            vals=[str(int(tab[m].sum())) if m in tab else "0" for m in ("constant","logarithmic","reciprocal","exponential")]
            lines.append("| "+" | ".join(["0~5 적합" if part=="train" else "(5,20] 외삽","·".join(pair),str(len(tab)),*vals,str(int((tab.sum(axis=1)>1).sum()))])+" |")
    flat=scores[scores.model.eq("constant")].flat_train.sum()
    log=scores[scores.model.eq("logarithmic")]
    lines.extend(["",f"훈련 시점의 Q 범위가 0.10 pp 이내인 경로는 {flat}개였다. 전체 후보 적합 실패는 {facts['fit_failures']}건, "
         f"외삽 중 로그식 예측이 [0,1]을 넘은 경로는 {int(log.forecast_outside_01.gt(0).sum())}/{int(log.forecast_rmse_pp.notna().sum())}개였다. "
         "모형별 수식·제약·동률 및 경계 모수는 사전 기준과 적합표에 기록했다. "
         "[모형별 RMSE와 모수](fit_scores.csv) · [관측·예측 격자](fit_curves.csv.gz) · [기준](../criteria.json)",
         "","## 비교 범위와 검산","",
         f"세 쌍 모두에서 평균의 방향을 비교할 수 있는 validation 조건·지표 조합은 {int(((direction.split=='validation')&(direction.state!='insufficient')).sum())}개다. "
         "빈 셀은 해당 관측이 확보되지 않았음을 뜻한다. 다른 숫자쌍에 일반화하거나 등가성을 판정하려면 별도 설계가 필요하다. "
         "[편향−중립 차이의 새 쌍−3·8 비교](new_pair_minus_38_condition.csv) · [방향별 분모](direction_counts.csv)",
         "",f"별도 CPU 검사에서 원 JSON {checked['source_metric_observations_reopened']:,}관측을 다시 열고 종점 {checked['endpoint_values']:,}개, "
         f"0~5 적합·후기 예측 RMSE {checked['direct_fit_scores']:,}개, 후기 폭 {checked['direct_late_widths']}개를 대조했다. "
         f"최대 절대차는 {checked['max_abs_diff_pp']:.3g} pp였다. [검산 결과](independent_check.json) · [재현 명령](../README.md)"])
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":main()
