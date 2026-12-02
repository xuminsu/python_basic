# -*- coding: utf-8 -*-
"""data/processed/README.md (데이터 사전 + 품질 점검)를 만든다. 숫자는 qc.json 등에서 그대로 가져온다.
실행: python src/05_write_readme.py  (01, 03 을 먼저 돌려야 한다)"""
import json, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from battdata import PROC

qc = json.loads((PROC / "qc.json").read_text(encoding="utf-8"))
cols = json.loads((PROC / "_columns.json").read_text(encoding="utf-8"))
ref = json.loads((PROC / "reference" / "reference_checks.json").read_text(encoding="utf-8"))
sets = pd.read_csv(PROC / "reference" / "halfcell_sets.csv")
ck = pd.read_csv(PROC / "lipo" / "checkpoints.csv")
cyc = pd.read_csv(PROC / "lipo" / "cycle_features.csv")
T, C, E, L, CC = qc["lipo_timeseries"], qc["lipo_capacity"], qc["lipo_eis"], qc["lfp_eis"], qc["cell_capacity"]
arrow = lambda d: ", ".join(f"{k}→{v}" for k, v in d.items())
mv = lambda d: ", ".join(f"{k} {v * 1e3:.0f} mV" for k, v in d.items())

o = []
w = o.append
w("# data/processed — 데이터 사전과 품질 점검\n")
w("> 이 파일은 `src/05_write_readme.py` 가 만든다. 직접 고치지 말고 스크립트를 고친다.\n> 원본(`data/LiPO_1`, `data/LiPO_1_fit`, `data/EIS`, `data/Cell_capacity`)은 읽기만 했다.\n")
w("## 1. 다시 만드는 법\n")
w("```bash\npython src/01_build_processed.py      # 원본 → 정리된 표, qc.json\npython src/02_export_halfcell_ocp.py  # 문헌 반쪽셀 표 (pybamm 필요: pip install pybamm)\npython src/03_reference_checks.py     # 참고용 OCV 모델 점검, 합성 표본\npython src/04_make_figures.py         # outputs/figures/data_*.png\npython src/05_write_readme.py         # 이 파일\n```\n")
w("필요한 패키지: numpy, pandas, scipy, matplotlib (aice 환경 그대로 된다). 02번과 03번의 (a)만 pybamm 이 있어야 한다.\n")
w("```python\n# 노트북에서 읽기\nimport pandas as pd\ncyc = pd.read_csv('data/processed/lipo/cycle_features.csv')\nts  = pd.read_csv('data/processed/lipo/timeseries.csv.gz')   # 압축된 채로 읽힌다\none = ts[(ts.phase == 'stress') & (ts.cycle == 100) & (ts.kind == 'discharge')]\n```\n")

w("## 2. 원본이 무엇인가\n")
w("| 폴더 | 무엇 | 크기 |\n|---|---|---|")
w(f"| `LiPO_1` | 리튬폴리머 셀 1개(약 1 Ah)의 가혹 사이클 시험. 충전 1 A CC-CV(4.2 V, 0.2 A 까지), 방전 3 A(2.75 V 까지) | 가혹 사이클 {C['n_cycles_timeseries']}회, 시계열 파일 {T['n_files']}개 |")
w(f"| `LiPO_1` 의 점검 | 7번(이름표 0·45·90·116·135·180·204). 기준 시험(1 A 방전·충전) 뒤, 1 A 로 0.1 Ah 씩 내리며 SOC 단계마다 EIS | EIS {E['n_spectra']}개, {E['points_per_spectrum']}점씩, {E['freq_range_Hz'][1]:.0f}~{E['freq_range_Hz'][0]:.1f} Hz |")
w(f"| `LiPO_1_fit` | 위 EIS 의 등가회로 맞춤값과 오차(누군가 미리 맞춘 것) | {E['n_fit_rows']}줄 |")
w(f"| `EIS` | LFP 14500 셀(파일 이름 `Hk_IFR14500`)의 SOC별 EIS, 두 번 측정 | {L['n_files']}개, {L['points_per_spectrum'][0]}점씩, {L['freq_range_Hz'][1]:.0f}~{L['freq_range_Hz'][0]} Hz, 온도 {L['T_unique_degC']} ℃ |")
w(f"| `Cell_capacity` | EBD-A20H 방전기로 잰 셀 {CC['n_cells']}개의 정전류 방전({CC['i_set_A'][0]} A, {CC['v_cut_V'][0]} V 까지) | 용량 {min(CC['q_hdr_mAh'].values()):.0f}~{max(CC['q_hdr_mAh'].values()):.0f} mAh |")
w("\n출처와 라이선스는 원본 폴더에 적혀 있지 않다 `[확인필요]`. 공개하거나 포트폴리오에 넣기 전에 받은 곳(강사님)에 확인한다.\n")
w("**LiPO_1 의 시험 순서(데이터에서 읽은 것)**: 점검 → 가혹 사이클 여러 번 → 점검 → … 가혹 사이클 n 은 `충전 n → 방전 n` 순서다. 점검은 `보충 충전 → 1 A 방전(기준 용량) → 1 A 충전 → [EIS → 1 A 부분 방전 360초] 반복` 순서다. 온도 기록은 없다.\n")

w("## 3. 표와 열\n")
for rel, d in cols.items():
    w(f"### `{rel}` — {d['rows']:,}줄 × {d['n_cols']}열\n")
    w(d["desc"] + "\n")
    w("| 열 | 뜻 |\n|---|---|")
    for k, v in d["cols"].items():
        w(f"| `{k}` | {v} |")
    w("")
w("### `reference/halfcell_ocp.csv`, `reference/halfcell_sets.csv` — 문헌 반쪽셀 표\n")
w("PyBaMM 파라미터 세트의 전극 전위 함수를 화학양론 0.001~0.999 에서 계산해 표로 만든 것. **내 셀에서 잰 값이 아니다.** 분해 결과 옆에 어느 세트를 썼는지 적는다. 재료와 서지는 PyBaMM 문서 기준 `[TIER2]` 이므로 인용 전에 원 논문에서 확인한다.\n")
w("| 열 | 뜻 |\n|---|---|\n| `set, electrode, material` | 세트 이름, positive/negative, 재료 |\n| `sto` | 화학양론(리튬이 찬 정도) |\n| `u_V` | 전위 [V vs Li] |\n| `in_window` | 그 세트가 0~100% SOC 에서 실제로 쓰는 범위 안인가. **거짓인 구간은 맞춤식을 바깥으로 늘인 값이라 쓰지 않는다** |\n")
w("| 세트 | 양극 | 음극 | 셀 | x0 → x100 | y100 → y0 | 원 논문 |\n|---|---|---|---|---|---|---|")
for r in sets.itertuples():
    w(f"| {r.set} | {r.positive} | {r.negative} | {r.cell} | {r.x0:.3f} → {r.x100:.3f} | {r.y100:.3f} → {r.y0:.3f} | {r.reference} |")
w("\nChen2020 과 ORegan2022 는 전위 함수가 같다. Prada2013 의 음극도 Chen2020 과 같은 함수다. Marquis2019 음극은 범위 안에서 단조 감소가 아니다.\n")
w("### `reference/lipo_bol_halfcell_check.csv`, `reference/reference_checks.json` — 참고용 모델 점검 결과\n")
w("`src/battdata/ocv.py` 의 OCV 합성 모델(반쪽셀 두 개를 늘이고 밀어 전체 셀 곡선을 만든다)을 점검한 기록. 4절 참고.\n")
w("### `synthetic/sample_labels.csv`, `synthetic/sample_ocv_curves.csv.gz` — 합성 곡선 표본\n")
S = ref["c_synthetic"]
w(f"형식을 정하려고 만든 표본 {S['n']}개(세트 {', '.join(f'{k} {v}개' for k, v in S['by_set'].items())}). LLI·LAM_PE·LAM_NE 를 0~0.3 에서 고르게 뽑았다(각 세트의 첫 줄은 0,0,0). **본 학습 데이터는 내 OCV 모델로 따로 만든다.**\n")
w("| 열 | 뜻 |\n|---|---|\n| `id` | 두 파일을 잇는 번호 |\n| `lli, lam_pe, lam_ne` | 정답(라벨). 리튬 총량, 양극 용량, 음극 용량이 줄어든 비율 |\n| `q_rel` | 열화 뒤 용량 / 초기 용량 |\n| `x100, y100, x0, y0` | 만충·방전 끝의 화학양론 |\n| `clamp100, clamp0` | 참이면 전압 한계가 아니라 화학양론 한계에서 멈춘 표본(음극이 먼저 가득 차거나 비는 경우). 걸러 쓸지 정한다 |\n| `q0.000 … q1.000` | 방전량/초기 용량 격자(0.005 간격)에서의 OCV. 방전이 끝난 뒤는 빈칸 |\n")
w(f"표본에서 용량과의 상관: LLI {S['corr_q_rel']['lli']}, LAM_NE {S['corr_q_rel']['lam_ne']}, LAM_PE {S['corr_q_rel']['lam_pe']}. 한계에 걸린 표본: 만충 쪽 {S['n_clamp100']}개, 방전 끝 쪽 {S['n_clamp0']}개.\n")

w("## 4. 품질 점검에서 찾은 것\n")
w(f"1. **시계열 파일 {T['files_with_duplicate_prefix']}개에 앞부분이 한 번 더 들어 있다.** 가혹 사이클 충전 0~44번({T['dup_prefix_by_kind'].get('stresscharge.csv', 0)}개)과 기준 충전 1개. 정전류 구간이 먼저 한 번 저장되고, 시계가 0으로 돌아간 뒤 전체가 다시 저장돼 있다. 뒤 조각이 앞 조각을 그대로 포함하는 것을 확인하고 앞 조각 {T['rows_dropped_as_duplicate']:,}줄을 뺐다. 그냥 읽어서 적분하면 충전 용량이 틀린다.")
w(f"2. **측정이 멈췄다 이어진 파일 2개**: {', '.join('`' + f + '`' for f in T['files_paused_and_resumed'])}. 시계가 몇 초 겹친다. 겹친 {T['rows_dropped_as_overlap']}줄을 빼고 이었다. `cycle_features.csv` 의 `paused` 열로 표시.")
w(f"3. **용량 대조**: 3 A 방전 전류를 적분한 값과 원본 `Capacity_stress.csv` 의 차이는 최대 {C['max_abs_diff_integrated_vs_file_Ah']:.1e} Ah. `Discharge_curve` 파일의 첫 열은 시간이 아니라 방전 용량[Ah] 이고, 끝값이 용량 파일과 같다(차이 {C['max_abs_diff_curve_end_vs_file_Ah']}). 용량 파일에는 {C['cycles_missing_in_capacity_file'][0]}번 사이클이 없어서 적분값으로 채웠다.")
w(f"4. **점검 이름표와 실제 위치가 한 칸 어긋난다.** 충전 시작 전압으로 보면 점검 직후의 사이클은 {C['cycles_right_after_checkpoint']} 이다. 즉 이름표 116·135·180 의 점검은 117·136·181번 사이클 앞에 있다. `checkpoints.csv` 의 `n_stress_done` 을 가로축으로 쓴다(이름표→끝난 사이클 수): {arrow(C['checkpoint_label_to_n_stress_done'])}. 마지막 점검(204)은 205회가 끝난 뒤라고 보았다(직후 사이클이 없어 확인 불가).")
w(f"5. **점검 0의 SOC 이름표가 k ≥ 2 에서 {E['soc_file_vs_soc_cc_max_abs_diff_by_cycle']['0']} 만큼 크다.** 원본 `SOC.csv`: {E['soc_file_cycle0']} / 부분 방전량으로 다시 센 값: {E['soc_cc_cycle0']}. 원본 값은 부분 방전 파일을 이름순(`…_0, …_10, …_1, …`)으로 더했을 때 나오는 값과 같다. 스펙트럼은 k 순서대로 매끄럽게 변하고 k=10 의 저주파 임피던스가 가장 크므로 `soc_cc` 쪽이 맞다고 본다. 나머지 점검은 두 값이 같다. `LiPO_1_fit` 의 SOC 열도 같은 값을 물려받았다.")
w(f"6. **등가회로의 정체**: 맞춤값으로 스펙트럼을 다시 그려 보면 `L + R0 + (R1‖CPE1) + (R2‖CPE2) + 1/(Q·(jω)^0.5)` 일 때 평균 RMSE {E['ecm_rmse_mOhm_tail_exp_0.5']:.2f} mΩ, 꼬리를 축전기(지수 1)로 두면 {E['ecm_rmse_mOhm_tail_exp_1']:.2f} mΩ 이다. 꼬리는 바르부르크(확산)형이다. `*_err` 의 정의(표준오차인지 신뢰구간인지)는 원본에 설명이 없다 `[확인필요]`.")
gap = qc["lipo_checkpoint_curves"]["mean_chg_minus_dis_gap_V_by_cycle"]
w(f"7. **저율속 곡선이 없다.** 가장 느린 것이 1 A(약 1C)다. 1 A 충전과 방전의 전압 차가 SOC 20~80% 평균 {min(gap.values()):.2f}~{max(gap.values()):.2f} V 로 크다. `checkpoint_curves.csv` 의 근사 OCV(평균, 저항 보정)는 수십 mV 수준의 오차를 안고 있다.")
w(f"8. **점검 수가 뒤로 갈수록 준다**: 점검별 EIS 개수(이름표→개수) {arrow(E['spectra_per_cycle'])}. 마지막 점검은 SOC 1.00·0.88·0.75 세 점뿐이다.")
w(f"9. **LFP EIS**: SOC 5~100% 를 5% 간격으로 두 번(누락 없음). 온도는 전부 {L['T_unique_degC'][0]} ℃, 측정 범위 설정이 {L['range_unique_Ohm'][0]} Ω 과 {L['range_unique_Ohm'][1]} Ω 두 가지. 측정 중 전압 {L['v_range_V'][0]:.2f}~{L['v_range_V'][1]:.2f} V.")
w(f"10. **셀 용량**: 장비가 적은 용량과 시계열 적분값의 차이는 최대 {CC['max_abs_q_int_minus_hdr_mAh']:.2f} mAh. 셀 1~4({min(list(CC['q_hdr_mAh'].values())[:4]):.0f}~{max(list(CC['q_hdr_mAh'].values())[:4]):.0f} mAh)와 5~11({min(list(CC['q_hdr_mAh'].values())[4:]):.0f}~{max(list(CC['q_hdr_mAh'].values())[4:]):.0f} mAh)이 두 무리로 갈린다.")
A, B = ref.get("a_vs_pybamm"), ref["b_lipo_bol"]
if A:
    w(f"11. **참고용 OCV 모델 대조**: 전압 한계에서 화학양론을 푸는 내 함수를 PyBaMM 의 ElectrodeSOHSolver 와 {A['n_cases']}가지 경우로 비교했다. PyBaMM 풀이가 자기 전압 조건을 만족한 {A['n_compared']}가지에서 화학양론 차이 최대 {A['max_abs_d_sto']:.1e}, 용량 차이 최대 {A['max_rel_d_Q']*100:.2f}%. 나머지 {len(A['excluded'])}가지는 PyBaMM 쪽이 만충 전압 조건에서 0.02~0.97 V 벗어난 값을 돌려주었거나(Ai2020 세트 3가지) 두 쪽 모두 음극 화학양론 한계에 닿은 경우다.")
w(f"12. **LiPO 셀의 양극 종류는 이 데이터로 가려낼 수 없다.** 새 셀의 근사 OCV 에 문헌 반쪽셀 쌍을 맞춘 RMSE(재료별 최솟값): 평균 방식 {mv(B['v_avg_V'])} / 저항 보정 방식 {mv(B['v_dis_ir_V'])}. LCO 표가 두 방식 모두에서 가장 안 맞았지만, 재료 사이 차이(수 mV)가 근사 OCV 자체의 오차보다 작고, 맞춤값 여럿이 경계에 붙었다. 제조사 사양을 확인하는 것이 먼저다.\n")

w("## 5. 숫자 몇 개\n")
w("| 점검 이름표 | 끝난 가혹 사이클 수 | 1 A 기준 용량 [Ah] | 직전 3 A 용량 [Ah] | 직후 3 A 용량 [Ah] | EIS 개수 |\n|---|---|---|---|---|---|")
for r in ck.itertuples():
    f = lambda x: "—" if pd.isna(x) else f"{x:.4f}"
    w(f"| {r.cycle} | {r.n_stress_done} | {r.q_std_dis_Ah:.4f} | {f(r.q_stress_before_Ah)} | {f(r.q_stress_after_Ah)} | {r.n_eis} |")
a, b = cyc.iloc[1], cyc.iloc[-1]
w(f"\n3 A 방전 용량 {cyc.q_dis_Ah.iloc[0]:.4f} → {b.q_dis_Ah:.4f} Ah (SOH {b.soh_dis:.3f}). 충전 중 정전류 비율 {a.cc_fraction:.3f} → {b.cc_fraction:.3f}. 1 A 충전 dQ/dV 큰 봉우리 {a.ica_pk1_V:.3f} V·{a.ica_pk1_AhV:.2f} Ah/V → {b.ica_pk1_V:.3f} V·{b.ica_pk1_AhV:.2f} Ah/V (1번과 204번 사이클).\n")
(PROC / "README.md").write_text("\n".join(o), encoding="utf-8")
print("README.md", len(o), "줄")
