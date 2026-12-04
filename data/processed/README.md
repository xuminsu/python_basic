x# data/processed — 데이터 사전과 품질 점검

> 이 파일은 `src/05_write_readme.py` 가 만든다. 직접 고치지 말고 스크립트를 고친다.
> 원본(`data/LiPO_1`, `data/LiPO_1_fit`, `data/EIS`, `data/Cell_capacity`)은 읽기만 했다.

## 1. 다시 만드는 법

```bash
python src/01_build_processed.py      # 원본 → 정리된 표, qc.json
python src/02_export_halfcell_ocp.py  # 문헌 반쪽셀 표 (pybamm 필요: pip install pybamm)
python src/03_reference_checks.py     # 참고용 OCV 모델 점검, 합성 표본
python src/04_make_figures.py         # outputs/figures/data_*.png
python src/05_write_readme.py         # 이 파일
```

필요한 패키지: numpy, pandas, scipy, matplotlib (aice 환경 그대로 된다). 02번과 03번의 (a)만 pybamm 이 있어야 한다.

```python
# 노트북에서 읽기
import pandas as pd
cyc = pd.read_csv('data/processed/lipo/cycle_features.csv')
ts  = pd.read_csv('data/processed/lipo/timeseries.csv.gz')   # 압축된 채로 읽힌다
one = ts[(ts.phase == 'stress') & (ts.cycle == 100) & (ts.kind == 'discharge')]
```

## 2. 원본이 무엇인가

| 폴더 | 무엇 | 크기 |
|---|---|---|
| `LiPO_1` | 리튬폴리머 셀 1개(약 1 Ah)의 가혹 사이클 시험. 충전 1 A CC-CV(4.2 V, 0.2 A 까지), 방전 3 A(2.75 V 까지) | 가혹 사이클 205회, 시계열 파일 494개 |
| `LiPO_1` 의 점검 | 7번(이름표 0·45·90·116·135·180·204). 기준 시험(1 A 방전·충전) 뒤, 1 A 로 0.1 Ah 씩 내리며 SOC 단계마다 EIS | EIS 63개, 45점씩, 4998~0.2 Hz |
| `LiPO_1_fit` | 위 EIS 의 등가회로 맞춤값과 오차(누군가 미리 맞춘 것) | 63줄 |
| `EIS` | LFP 14500 셀(파일 이름 `Hk_IFR14500`)의 SOC별 EIS, 두 번 측정 | 40개, 28점씩, 1000~0.01 Hz, 온도 [20] ℃ |
| `Cell_capacity` | EBD-A20H 방전기로 잰 셀 11개의 정전류 방전(0.12 A, 2.0 V 까지) | 용량 633~683 mAh |

출처와 라이선스는 원본 폴더에 적혀 있지 않다 `[확인필요]`. 공개하거나 포트폴리오에 넣기 전에 받은 곳(강사님)에 확인한다.

**LiPO_1 의 시험 순서(데이터에서 읽은 것)**: 점검 → 가혹 사이클 여러 번 → 점검 → … 가혹 사이클 n 은 `충전 n → 방전 n` 순서다. 점검은 `보충 충전 → 1 A 방전(기준 용량) → 1 A 충전 → [EIS → 1 A 부분 방전 360초] 반복` 순서다. 온도 기록은 없다.

## 3. 표와 열

### `lipo/timeseries.csv.gz` — 1,088,955줄 × 8열

LiPO_1 의 모든 충전·방전 시계열(1초 간격). 중복 저장된 앞 조각은 뺐다.

| 열 | 뜻 |
|---|---|
| `phase` | std=기준 시험(1 A), par=EIS 사이 부분 방전(1 A), stress=가혹 사이클(충전 1 A, 방전 3 A) |
| `cycle` | 가혹 사이클 번호(0~204). std·par 는 점검 시점 번호(0,45,90,116,135,180,204) |
| `step` | std: 0 보충 충전, 1 방전, 2 충전 / par: 부분 방전 순서 k / stress: 0 |
| `kind` | charge 또는 discharge |
| `t_s` | 그 파일 안에서의 시간[s] |
| `i_A` | 전류[A], 충전 +, 방전 - |
| `v_V` | 단자 전압[V] |
| `q_Ah` | 전류를 적분한 전하량[Ah], 파일 시작에서 0, 충전 + |

### `lipo/cycle_features.csv` — 205줄 × 28열

가혹 사이클마다 한 줄. 사이클 n = 충전 n(1 A CC-CV) 다음 방전 n(3 A). ML 의 기본 표.

| 열 | 뜻 |
|---|---|
| `cycle` | 가혹 사이클 번호 |
| `after_checkpoint` | 바로 앞에 점검(기준 시험+EIS)이 있었나. 충전 시작 전압 3.3 V 미만으로 판정 |
| `paused` | 측정이 멈췄다 이어진 사이클(79 충전, 196 방전) |
| `q_dis_Ah` | 3 A 방전 용량(전류 적분) |
| `q_chg_Ah` | 1 A CC-CV 충전 용량 |
| `q_chg_cc_Ah / q_chg_cv_Ah` | 정전류 / 정전압 구간 용량 |
| `cc_fraction` | 충전 용량 중 정전류 비율(저항이 커지면 줄어든다) |
| `t_chg_cc_s / t_chg_cv_s / t_dis_s` | 구간 시간 |
| `ce` | 방전 용량 / 충전 용량. ce_valid 가 참일 때만 쿨롱 효율로 읽는다 |
| `v_mean_chg_V / v_mean_dis_V` | 에너지/용량 = 평균 전압 |
| `e_chg_Wh / e_dis_Wh / energy_eff` | 에너지와 에너지 효율 |
| `v_start_chg_V` | 충전 첫 점 전압(직전 방전 뒤 쉬고 난 값에 가깝다) |
| `v_start_dis_V / v_dis_10s_V` | 3 A 방전 0.3초·10초 전압 |
| `dv_chg_dis_soc50_V / r_proxy_soc50_Ohm` | SOC 50% 에서 충전·방전 전압 차, 그것을 4 A 로 나눈 저항 대용값(확산 분극 포함) |
| `ica_pk1_V, ica_pk1_AhV` | 1 A 충전 dQ/dV 의 가장 큰 봉우리의 위치와 높이(1 A 에서는 봉우리가 하나만 뚜렷하다) |
| `ica_3p70V_AhV` | 3.70 V(낮은 전압 쪽 어깨)에서의 dQ/dV |
| `q_stress_file_Ah` | 원본 Capacity_stress.csv 값(204번은 없음) |
| `soh_dis` | q_dis / 첫 사이클 q_dis |
| `ce_valid` | after_checkpoint 의 반대 |

### `lipo/ica_charge_wide.csv` — 205줄 × 130열

사이클 x 전압 격자(3.55~4.19 V, 5 mV)의 dQ/dV [Ah/V]. 1 A 정전류 충전 구간, Savitzky-Golay 31 mV·3차.

| 열 | 뜻 |
|---|---|
| `cycle` | 가혹 사이클 번호 |
| `V3.550 …` | 그 전압에서의 dQ/dV. 곡선이 닿지 않은 곳은 빈칸 |

### `lipo/qv_charge_wide.csv` — 205줄 × 130열

사이클 x 전압 격자의 충전 전하량 Q(V) [Ah]. 1 A 정전류 충전 구간.

| 열 | 뜻 |
|---|---|
| `cycle` | 가혹 사이클 번호 |
| `V3.550 …` | 그 전압에 닿을 때까지 충전된 전하량 |

### `lipo/vq_discharge_wide.csv` — 205줄 × 210열

사이클 x 용량 격자(0~1.04 Ah, 5 mAh)의 3 A 방전 전압 V(Q) [V].

| 열 | 뜻 |
|---|---|
| `cycle` | 가혹 사이클 번호 |
| `Q0.000 …` | 그만큼 방전했을 때의 전압. 방전이 끝난 뒤는 빈칸 |

### `lipo/eis_spectra.csv` — 2,835줄 × 7열

점검 시점 7개 x SOC 단계별 EIS(45점, 5 kHz~0.2 Hz).

| 열 | 뜻 |
|---|---|
| `cycle` | 점검 시점 |
| `k` | 측정 순서(0 = 만충) |
| `soc_file` | 원본 SOC.csv 값 |
| `soc_cc` | 부분 방전 전하량으로 다시 센 SOC = 1 - (k번째 EIS 전까지 방전량)/기준 용량 |
| `freq_Hz` | 주파수 |
| `zre_Ohm` | Z' |
| `zim_Ohm` | Z'' (음수가 용량성. 나이퀴스트는 -zim 을 그린다) |

### `lipo/ecm_fit.csv` — 63줄 × 24열

원본 LiPO_1_fit 의 등가회로 맞춤값과 오차를 한 표로. 회로: L + R0 + (R1||CPE1) + (R2||CPE2) + 바르부르크 꼬리 1/(Q (jw)^0.5).

| 열 | 뜻 |
|---|---|
| `cycle, k, soc_file, soc_cc` | eis_spectra 와 같다 |
| `R0` | 옴 저항[Ohm] (원본 열 이름 RO) |
| `R1, Q1, a1` | 첫째 호: 저항, CPE 계수, CPE 지수 |
| `R2, Q2, a2` | 둘째 호 |
| `Q` | 저주파 꼬리(확산)의 계수. 지수를 0.5 로 두어야 원본 스펙트럼이 재현된다(qc.json 참고) |
| `L` | 인덕턴스[H] |
| `*_err` | 원본 model_fit_err 파일의 값(맞춤 오차. 정의는 원본 설명 확인 필요) |
| `R_sum` | R0+R1+R2 |
| `model_rmse_Ohm` | 이 맞춤값으로 그린 스펙트럼과 측정의 RMSE |

### `lipo/eis_features.csv` — 63줄 × 18열

스펙트럼에서 모델 없이 읽은 값. 스펙트럼마다 한 줄.

| 열 | 뜻 |
|---|---|
| `r_hf_Ohm` | 실수축과 만나는 점의 Z' |
| `arc_top_freq_Hz / arc_top_negzim_Ohm` | 호 꼭대기의 주파수와 -Z'' |
| `zre_lf_Ohm / negzim_lf_Ohm / f_lf_Hz` | 가장 낮은 주파수에서의 값 |
| `zre_{f}Hz_Ohm / negzim_{f}Hz_Ohm` | 1000·100·10·1 Hz 로 보간한 값 |

### `lipo/checkpoints.csv` — 7줄 × 13열

점검 시점마다 한 줄: 기준 용량과 EIS 개수.

| 열 | 뜻 |
|---|---|
| `cycle` | 원본의 점검 이름표(EIS_cycles.csv) |
| `n_stress_done` | 그 점검 전에 끝난 가혹 사이클 수(충전 시작 전압으로 판정). 그림의 가로축은 이것을 쓴다 |
| `q_std_dis_Ah` | 1 A 방전 용량(적분) |
| `q_std_file_Ah` | 원본 Capacity_std.csv |
| `q_std_chg_Ah / q_std_chg_cc_Ah` | 뒤따르는 1 A CC-CV 충전 용량 / 그중 정전류 구간 |
| `q_topup_Ah / v_topup_start_V` | 기준 방전 전 보충 충전량과 그 시작 전압 |
| `n_eis / n_pardisch` | EIS 개수 / 부분 방전 개수 |
| `q_par_sum_Ah` | 부분 방전 합(쉬는 시간이 있어 기준 용량보다 클 수 있다) |
| `q_stress_before_Ah / q_stress_after_Ah` | 점검 바로 앞 / 바로 뒤 가혹 사이클의 3 A 방전 용량 |

### `lipo/pardisch.csv` — 63줄 × 5열

EIS 사이 부분 방전마다 한 줄.

| 열 | 뜻 |
|---|---|
| `k` | k번째 EIS 다음의 부분 방전 |
| `soc_cc` | 그 EIS 를 잴 때의 SOC |
| `q_par_Ah` | 부분 방전량 |
| `v_par_start_V` | 부분 방전 첫 점(0.3초, 부하 걸린) 전압 |

### `lipo/checkpoint_curves.csv` — 1,407줄 × 9열

점검 시점의 1 A 방전·충전 곡선을 SOC 격자(0.005 간격)에 올린 것과 근사 OCV 두 가지. 저율속 곡선이 없어서 만든 대용품이다.

| 열 | 뜻 |
|---|---|
| `cycle` | 점검 시점 |
| `soc` | 각 곡선 자신의 용량으로 정한 SOC |
| `q_dis_Ah` | 만충에서부터의 방전량 |
| `v_dis_V` | 1 A 방전 전압 |
| `v_chg_V` | 1 A 정전류 충전 전압(정전압 구간은 빈칸) |
| `v_avg_V` | 근사 OCV ①: 충전과 방전의 평균(대칭인 과전압이 상쇄된다고 가정) |
| `r_sum_Ohm` | ECM 의 R0+R1+R2 를 soc_cc 로 보간(범위 밖은 빈칸) |
| `v_dis_ir_V / v_chg_ir_V` | 근사 OCV ②: 저항 강하만 보정(확산 분극은 남는다) |

### `lfp_eis/spectra.csv` — 1,120줄 × 10열

IFR14500(LFP) 셀의 SOC별 EIS. 두 번 잰 묶음(run 1 = 2023-06-07~08, run 2 = 2023-07-03~04).

| 열 | 뜻 |
|---|---|
| `file` | 원본 파일 이름 |
| `run` | 측정 묶음 |
| `start` | 파일 이름의 날짜·시각 |
| `soc_pct` | SOC[%] |
| `freq_Hz` | 주파수 |
| `zre_Ohm` | R(ohm) 열 |
| `zim_Ohm` | X(ohm) 열(음수가 용량성) |
| `v_V` | 측정 중 전압 |
| `T_degC` | 온도(전부 20) |
| `range_Ohm` | 측정 범위 |

### `lfp_eis/features.csv` — 40줄 × 20열

LFP EIS 스펙트럼마다 한 줄.

| 열 | 뜻 |
|---|---|
| `v_mean_V / v_drift_V` | 측정 중 평균 전압과 처음~끝 변화 |
| `나머지` | lipo/eis_features 와 같은 정의 |

### `cell_capacity/summary.csv` — 11줄 × 21열

EBD-A20H 방전기로 잰 셀 11개의 정전류 방전. 셀마다 한 줄.

| 열 | 뜻 |
|---|---|
| `mode, i_set_A, v_cut_set_V` | 머리 정보의 방전 방식(D-CC), 설정 전류, 종지 전압 |
| `q_hdr_mAh / e_hdr_mWh / v_avg_hdr_V` | 장비가 적은 용량·에너지·평균 전압 |
| `q_int_mAh / e_int_mWh` | 시계열을 적분한 값 |
| `q_diff_mAh` | 적분값 - 장비값 |
| `v_first_load_V / v_at_50pct_V / v_end_V` | 부하 첫 점, 방전 시간 절반, 마지막 전압 |

### `cell_capacity/timeseries.csv.gz` — 109,374줄 × 5열

위 방전의 시계열(2초 간격).

| 열 | 뜻 |
|---|---|
| `cell` | BATT 번호 |
| `t_s` | 시간 |
| `i_A` | 방전 전류(양수) |
| `v_V` | 전압 |
| `q_mAh` | 적분한 방전량 |

### `reference/halfcell_ocp.csv`, `reference/halfcell_sets.csv` — 문헌 반쪽셀 표

PyBaMM 파라미터 세트의 전극 전위 함수를 화학양론 0.001~0.999 에서 계산해 표로 만든 것. **내 셀에서 잰 값이 아니다.** 분해 결과 옆에 어느 세트를 썼는지 적는다. 재료와 서지는 PyBaMM 문서 기준 `[TIER2]` 이므로 인용 전에 원 논문에서 확인한다.

| 열 | 뜻 |
|---|---|
| `set, electrode, material` | 세트 이름, positive/negative, 재료 |
| `sto` | 화학양론(리튬이 찬 정도) |
| `u_V` | 전위 [V vs Li] |
| `in_window` | 그 세트가 0~100% SOC 에서 실제로 쓰는 범위 안인가. **거짓인 구간은 맞춤식을 바깥으로 늘인 값이라 쓰지 않는다** |

| 세트 | 양극 | 음극 | 셀 | x0 → x100 | y100 → y0 | 원 논문 |
|---|---|---|---|---|---|---|
| Ai2020 | LCO | graphite | Enertech 파우치 | 0.005 → 0.848 | 0.430 → 0.966 | Ai et al., J. Electrochem. Soc. 167 (2020) 013512 |
| Marquis2019 | LCO | graphite | Kokam SLPB78205130H | 0.183 → 0.949 | 0.513 → 0.961 | Marquis et al., J. Electrochem. Soc. 166 (2019) A3693 |
| Ramadass2004 | LCO | graphite | Sony 18650 | 0.038 → 0.869 | 0.430 → 0.880 | Ramadass et al., J. Electrochem. Soc. 151 (2004) A196 |
| Ecker2015 | Li(Ni0.4Co0.6)O2 | graphite | Kokam SLPB75106100 7.5 Ah | 0.004 → 0.848 | 0.235 → 0.929 | Ecker et al., J. Electrochem. Soc. 162 (2015) A1836, A1849 |
| Chen2020 | NMC811 | graphite-SiOx | LG M50 21700 | 0.026 → 0.911 | 0.264 → 0.854 | Chen et al., J. Electrochem. Soc. 167 (2020) 080534 |
| ORegan2022 | NMC811 | graphite-SiOx | LG M50 21700 | 0.030 → 1.000 | 0.253 → 0.957 | O'Regan et al., Electrochim. Acta 425 (2022) 140700 |
| Mohtat2020 | NMC532 | graphite | UMBL 파우치 | 0.001 → 0.833 | 0.034 → 0.891 | Mohtat et al., J. Electrochem. Soc. 167 (2020) 110561 |
| NCA_Kim2011 | NCA | graphite | 원통형 | 0.068 → 0.697 | 0.342 → 0.983 | Kim et al., J. Electrochem. Soc. 158 (2011) A955 |
| Prada2013 | LFP | graphite | A123 26650 | 0.018 → 0.810 | 0.004 → 0.704 | Prada et al., J. Electrochem. Soc. 160 (2013) A616 |

Chen2020 과 ORegan2022 는 전위 함수가 같다. Prada2013 의 음극도 Chen2020 과 같은 함수다. Marquis2019 음극은 범위 안에서 단조 감소가 아니다.

### `reference/lipo_bol_halfcell_check.csv`, `reference/reference_checks.json` — 참고용 모델 점검 결과

`src/battdata/ocv.py` 의 OCV 합성 모델(반쪽셀 두 개를 늘이고 밀어 전체 셀 곡선을 만든다)을 점검한 기록. 4절 참고.

### `synthetic/sample_labels.csv`, `synthetic/sample_ocv_curves.csv.gz` — 합성 곡선 표본

형식을 정하려고 만든 표본 2000개(세트 Ai2020 1000개, Ecker2015 1000개). LLI·LAM_PE·LAM_NE 를 0~0.3 에서 고르게 뽑았다(각 세트의 첫 줄은 0,0,0). **본 학습 데이터는 내 OCV 모델로 따로 만든다.**

| 열 | 뜻 |
|---|---|
| `id` | 두 파일을 잇는 번호 |
| `lli, lam_pe, lam_ne` | 정답(라벨). 리튬 총량, 양극 용량, 음극 용량이 줄어든 비율 |
| `q_rel` | 열화 뒤 용량 / 초기 용량 |
| `x100, y100, x0, y0` | 만충·방전 끝의 화학양론 |
| `clamp100, clamp0` | 참이면 전압 한계가 아니라 화학양론 한계에서 멈춘 표본(음극이 먼저 가득 차거나 비는 경우). 걸러 쓸지 정한다 |
| `q0.000 … q1.000` | 방전량/초기 용량 격자(0.005 간격)에서의 OCV. 방전이 끝난 뒤는 빈칸 |

표본에서 용량과의 상관: LLI -0.56, LAM_NE -0.242, LAM_PE -0.156. 한계에 걸린 표본: 만충 쪽 342개, 방전 끝 쪽 754개.

## 4. 품질 점검에서 찾은 것

1. **시계열 파일 46개에 앞부분이 한 번 더 들어 있다.** 가혹 사이클 충전 0~44번(45개)과 기준 충전 1개. 정전류 구간이 먼저 한 번 저장되고, 시계가 0으로 돌아간 뒤 전체가 다시 저장돼 있다. 뒤 조각이 앞 조각을 그대로 포함하는 것을 확인하고 앞 조각 126,885줄을 뺐다. 그냥 읽어서 적분하면 충전 용량이 틀린다.
2. **측정이 멈췄다 이어진 파일 2개**: `2_79_stresscharge.csv`, `2_196_stressdischarge.csv`. 시계가 몇 초 겹친다. 겹친 8줄을 빼고 이었다. `cycle_features.csv` 의 `paused` 열로 표시.
3. **용량 대조**: 3 A 방전 전류를 적분한 값과 원본 `Capacity_stress.csv` 의 차이는 최대 2.9e-08 Ah. `Discharge_curve` 파일의 첫 열은 시간이 아니라 방전 용량[Ah] 이고, 끝값이 용량 파일과 같다(차이 0.0). 용량 파일에는 204번 사이클이 없어서 적분값으로 채웠다.
4. **점검 이름표와 실제 위치가 한 칸 어긋난다.** 충전 시작 전압으로 보면 점검 직후의 사이클은 [0, 45, 90, 117, 136, 181] 이다. 즉 이름표 116·135·180 의 점검은 117·136·181번 사이클 앞에 있다. `checkpoints.csv` 의 `n_stress_done` 을 가로축으로 쓴다(이름표→끝난 사이클 수): 0→0, 45→45, 90→90, 116→117, 135→136, 180→181, 204→205. 마지막 점검(204)은 205회가 끝난 뒤라고 보았다(직후 사이클이 없어 확인 불가).
5. **점검 0의 SOC 이름표가 k ≥ 2 에서 0.0782 만큼 크다.** 원본 `SOC.csv`: [1.0, 0.9026, 0.8831, 0.7854, 0.6878, 0.5901, 0.4924, 0.395, 0.2974, 0.1997, 0.102] / 부분 방전량으로 다시 센 값: [1.0, 0.9026, 0.8049, 0.7073, 0.6096, 0.5119, 0.4145, 0.3168, 0.2192, 0.1215, 0.0241]. 원본 값은 부분 방전 파일을 이름순(`…_0, …_10, …_1, …`)으로 더했을 때 나오는 값과 같다. 스펙트럼은 k 순서대로 매끄럽게 변하고 k=10 의 저주파 임피던스가 가장 크므로 `soc_cc` 쪽이 맞다고 본다. 나머지 점검은 두 값이 같다. `LiPO_1_fit` 의 SOC 열도 같은 값을 물려받았다.
6. **등가회로의 정체**: 맞춤값으로 스펙트럼을 다시 그려 보면 `L + R0 + (R1‖CPE1) + (R2‖CPE2) + 1/(Q·(jω)^0.5)` 일 때 평균 RMSE 0.15 mΩ, 꼬리를 축전기(지수 1)로 두면 1.69 mΩ 이다. 꼬리는 바르부르크(확산)형이다. `*_err` 의 정의(표준오차인지 신뢰구간인지)는 원본에 설명이 없다 `[확인필요]`.
7. **저율속 곡선이 없다.** 가장 느린 것이 1 A(약 1C)다. 1 A 충전과 방전의 전압 차가 SOC 20~80% 평균 0.44~0.58 V 로 크다. `checkpoint_curves.csv` 의 근사 OCV(평균, 저항 보정)는 수십 mV 수준의 오차를 안고 있다.
8. **점검 수가 뒤로 갈수록 준다**: 점검별 EIS 개수(이름표→개수) 0→11, 45→10, 90→10, 116→10, 135→10, 180→9, 204→3. 마지막 점검은 SOC 1.00·0.88·0.75 세 점뿐이다.
9. **LFP EIS**: SOC 5~100% 를 5% 간격으로 두 번(누락 없음). 온도는 전부 20 ℃, 측정 범위 설정이 0.3 Ω 과 3.0 Ω 두 가지. 측정 중 전압 2.99~3.45 V.
10. **셀 용량**: 장비가 적은 용량과 시계열 적분값의 차이는 최대 0.52 mAh. 셀 1~4(633~648 mAh)와 5~11(668~683 mAh)이 두 무리로 갈린다.
11. **참고용 OCV 모델 대조**: 전압 한계에서 화학양론을 푸는 내 함수를 PyBaMM 의 ElectrodeSOHSolver 와 10가지 경우로 비교했다. PyBaMM 풀이가 자기 전압 조건을 만족한 6가지에서 화학양론 차이 최대 1.2e-04, 용량 차이 최대 0.02%. 나머지 4가지는 PyBaMM 쪽이 만충 전압 조건에서 0.02~0.97 V 벗어난 값을 돌려주었거나(Ai2020 세트 3가지) 두 쪽 모두 음극 화학양론 한계에 닿은 경우다.
12. **LiPO 셀의 양극 종류는 이 데이터로 가려낼 수 없다.** 새 셀의 근사 OCV 에 문헌 반쪽셀 쌍을 맞춘 RMSE(재료별 최솟값): 평균 방식 Li(Ni0.4Co0.6)O2 13 mV, NMC811 14 mV, NMC532 17 mV, LCO 19 mV / 저항 보정 방식 NMC532 15 mV, Li(Ni0.4Co0.6)O2 17 mV, NMC811 21 mV, LCO 41 mV. LCO 표가 두 방식 모두에서 가장 안 맞았지만, 재료 사이 차이(수 mV)가 근사 OCV 자체의 오차보다 작고, 맞춤값 여럿이 경계에 붙었다. 제조사 사양을 확인하는 것이 먼저다.

## 5. 숫자 몇 개

| 점검 이름표 | 끝난 가혹 사이클 수 | 1 A 기준 용량 [Ah] | 직전 3 A 용량 [Ah] | 직후 3 A 용량 [Ah] | EIS 개수 |
|---|---|---|---|---|---|
| 0 | 0 | 1.0266 | — | 0.9666 | 11 |
| 45 | 45 | 0.9946 | 0.9249 | 0.9282 | 10 |
| 90 | 90 | 0.9568 | 0.8724 | 0.8741 | 10 |
| 116 | 117 | 0.9402 | 0.8416 | 0.8507 | 10 |
| 135 | 136 | 0.9221 | 0.8257 | 0.8282 | 10 |
| 180 | 181 | 0.8354 | 0.6941 | 0.7207 | 9 |
| 204 | 205 | 0.8110 | 0.6641 | — | 3 |

3 A 방전 용량 0.9666 → 0.6641 Ah (SOH 0.687). 충전 중 정전류 비율 0.832 → 0.685. 1 A 충전 dQ/dV 큰 봉우리 4.000 V·2.92 Ah/V → 4.060 V·1.46 Ah/V (1번과 204번 사이클).
