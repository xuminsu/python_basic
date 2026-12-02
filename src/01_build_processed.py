# -*- coding: utf-8 -*-
"""원본 → data/processed/ 정리. 실행: python src/01_build_processed.py

원본은 읽기만 한다. 만들어지는 표와 열 설명은 data/processed/README.md 에 자동으로 적힌다.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from battdata import PROC, raw, trapz
from battdata import features as F

QC = {}          # 품질 점검 결과 (qc.json)
DESC = {}        # 파일별 설명 (README.md)


def save(df, rel, desc, cols, fmt="%.8g"):
    p = PROC / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, float_format=fmt)
    DESC[rel] = {"desc": desc, "rows": len(df), "cols": cols, "n_cols": df.shape[1]}
    print(f"{rel:45s} {len(df):>9,d} 행 x {df.shape[1]} 열")


# ----------------------------------------------------------------------------- LiPO_1
files = raw.list_lipo_timeseries()
ts_all, info_rows, TS = [], [], {}
for r in files.itertuples():
    ts, info = raw.read_timeseries(r.path)
    TS[(r.phase, r.cycle, r.step, r.kind)] = ts
    info_rows.append({"file": r.path.name, **info})
    t = ts.copy()
    for c, v in (("kind", r.kind), ("step", r.step), ("cycle", r.cycle), ("phase", r.phase)):
        t.insert(0, c, v)
    ts_all.append(t)
ts_all = pd.concat(ts_all, ignore_index=True)
info = pd.DataFrame(info_rows)
QC["lipo_timeseries"] = {
    "n_files": len(files),
    "n_rows_raw": int(info.n_raw.sum()),
    "n_rows_kept": len(ts_all),
    "files_with_duplicate_prefix": int((info.n_dropped > 0).sum()),
    "rows_dropped_as_duplicate": int(info.n_dropped.sum()),
    "files_paused_and_resumed": info.loc[info.joined, "file"].tolist(),
    "rows_dropped_as_overlap": int(info.n_overlap_dropped.sum()),
    "dup_prefix_by_kind": info[info.n_dropped > 0].file.str.replace(r"^\d_\d+_(\d+_)?", "", regex=True).value_counts().to_dict(),
}
save(ts_all, "lipo/timeseries.csv.gz",
     "LiPO_1 의 모든 충전·방전 시계열(1초 간격). 중복 저장된 앞 조각은 뺐다.",
     {"phase": "std=기준 시험(1 A), par=EIS 사이 부분 방전(1 A), stress=가혹 사이클(충전 1 A, 방전 3 A)",
      "cycle": "가혹 사이클 번호(0~204). std·par 는 점검 시점 번호(0,45,90,116,135,180,204)",
      "step": "std: 0 보충 충전, 1 방전, 2 충전 / par: 부분 방전 순서 k / stress: 0",
      "kind": "charge 또는 discharge", "t_s": "그 파일 안에서의 시간[s]", "i_A": "전류[A], 충전 +, 방전 -",
      "v_V": "단자 전압[V]", "q_Ah": "전류를 적분한 전하량[Ah], 파일 시작에서 0, 충전 +"}, fmt="%.7g")

std_file, stress_file = raw.read_capacity()

# --- 사이클별 표 + 격자 곡선
rows, ica_w, qv_w, vq_w = [], [], [], []
for n in sorted(files.loc[files.phase == "stress", "cycle"].unique()):
    ch, di = TS[("stress", n, 0, "charge")], TS[("stress", n, 0, "discharge")]
    cc, cv = F.split_cc_cv(ch)
    vm_c, e_c = F.mean_voltage(ch)
    vm_d, e_d = F.mean_voltage(di)
    qd = -di.q_Ah.values
    dq = F.ica(cc)
    soc_c = cc.q_Ah.values / ch.q_Ah.iloc[-1]
    soc_d = 1 - qd / qd[-1]
    v_c50 = np.interp(0.5, soc_c, cc.v_V.values) if soc_c[-1] > 0.5 else np.nan
    v_d50 = np.interp(0.5, soc_d[::-1], di.v_V.values[::-1])
    rows.append({
        "cycle": n,
        "q_dis_Ah": qd[-1], "q_chg_Ah": ch.q_Ah.iloc[-1], "q_chg_cc_Ah": cc.q_Ah.iloc[-1],
        "q_chg_cv_Ah": ch.q_Ah.iloc[-1] - cc.q_Ah.iloc[-1], "cc_fraction": cc.q_Ah.iloc[-1] / ch.q_Ah.iloc[-1],
        "t_chg_cc_s": cc.t_s.iloc[-1] - cc.t_s.iloc[0], "t_chg_cv_s": ch.t_s.iloc[-1] - cc.t_s.iloc[-1],
        "t_dis_s": di.t_s.iloc[-1] - di.t_s.iloc[0],
        "ce": qd[-1] / ch.q_Ah.iloc[-1], "v_mean_chg_V": vm_c, "v_mean_dis_V": vm_d,
        "e_chg_Wh": e_c, "e_dis_Wh": e_d, "energy_eff": e_d / e_c,
        "v_start_chg_V": ch.v_V.iloc[0], "v_start_dis_V": di.v_V.iloc[0], "v_dis_10s_V": np.interp(10, di.t_s, di.v_V),
        "dv_chg_dis_soc50_V": v_c50 - v_d50, "r_proxy_soc50_Ohm": (v_c50 - v_d50) / (1.0 + 3.0),
        **dict(zip(["ica_pk1_V", "ica_pk1_AhV"], F.ica_peaks(dq, n=1))),
        "ica_3p70V_AhV": float(dq[np.argmin(np.abs(F.V_GRID - 3.70))]),
    })
    ica_w.append(dq); qv_w.append(F.q_of_v(cc)); vq_w.append(F.v_of_q(qd, di.v_V.values))
cyc = pd.DataFrame(rows).merge(stress_file, on="cycle", how="left")
cyc["soh_dis"] = cyc.q_dis_Ah / cyc.q_dis_Ah.iloc[0]
# 점검(기준 시험 + EIS) 직후의 충전은 1 A 로 비운 상태에서 시작한다 → 시작 전압이 3.3 V 아래. 이 사이클은 CE·충전 특징을 다른 사이클과 비교할 수 없다
cyc.insert(1, "after_checkpoint", cyc.v_start_chg_V < 3.3)
AFTER = cyc.loc[cyc.after_checkpoint, "cycle"].tolist()             # 점검 직후 사이클 번호 = 그 점검 전에 끝난 가혹 사이클 수
N_DONE = dict(zip(raw.CHECKPOINTS, AFTER + [int(cyc.cycle.max()) + 1]))  # 마지막 점검(204)은 모든 사이클이 끝난 뒤
cyc.insert(2, "paused", cyc.cycle.isin([int(f.split("_")[1]) for f in info.loc[info.joined, "file"]]))
cyc["ce_valid"] = ~cyc.after_checkpoint
end_curve = np.array([raw.read_discharge_curve(n).q_Ah.iloc[-1] for n in stress_file.cycle])
QC["lipo_capacity"] = {
    "n_cycles_timeseries": len(cyc), "n_cycles_capacity_file": len(stress_file),
    "cycles_missing_in_capacity_file": cyc.loc[cyc.q_stress_file_Ah.isna(), "cycle"].tolist(),
    "max_abs_diff_integrated_vs_file_Ah": float((cyc.q_dis_Ah - cyc.q_stress_file_Ah).abs().max()),
    "max_abs_diff_curve_end_vs_file_Ah": float(np.abs(end_curve - stress_file.q_stress_file_Ah).max()),
    "q_dis_first_last_Ah": [float(cyc.q_dis_Ah.iloc[0]), float(cyc.q_dis_Ah.iloc[-1])],
    "cycles_right_after_checkpoint": AFTER, "checkpoint_label_to_n_stress_done": N_DONE,
}
save(cyc, "lipo/cycle_features.csv",
     "가혹 사이클마다 한 줄. 사이클 n = 충전 n(1 A CC-CV) 다음 방전 n(3 A). ML 의 기본 표.",
     {"cycle": "가혹 사이클 번호", "after_checkpoint": "바로 앞에 점검(기준 시험+EIS)이 있었나. 충전 시작 전압 3.3 V 미만으로 판정", "paused": "측정이 멈췄다 이어진 사이클(79 충전, 196 방전)",
      "q_dis_Ah": "3 A 방전 용량(전류 적분)", "q_chg_Ah": "1 A CC-CV 충전 용량", "q_chg_cc_Ah / q_chg_cv_Ah": "정전류 / 정전압 구간 용량",
      "cc_fraction": "충전 용량 중 정전류 비율(저항이 커지면 줄어든다)", "t_chg_cc_s / t_chg_cv_s / t_dis_s": "구간 시간",
      "ce": "방전 용량 / 충전 용량. ce_valid 가 참일 때만 쿨롱 효율로 읽는다",
      "v_mean_chg_V / v_mean_dis_V": "에너지/용량 = 평균 전압", "e_chg_Wh / e_dis_Wh / energy_eff": "에너지와 에너지 효율",
      "v_start_chg_V": "충전 첫 점 전압(직전 방전 뒤 쉬고 난 값에 가깝다)", "v_start_dis_V / v_dis_10s_V": "3 A 방전 0.3초·10초 전압",
      "dv_chg_dis_soc50_V / r_proxy_soc50_Ohm": "SOC 50% 에서 충전·방전 전압 차, 그것을 4 A 로 나눈 저항 대용값(확산 분극 포함)",
      "ica_pk1_V, ica_pk1_AhV": "1 A 충전 dQ/dV 의 가장 큰 봉우리의 위치와 높이(1 A 에서는 봉우리가 하나만 뚜렷하다)", "ica_3p70V_AhV": "3.70 V(낮은 전압 쪽 어깨)에서의 dQ/dV",
      "q_stress_file_Ah": "원본 Capacity_stress.csv 값(204번은 없음)",
      "soh_dis": "q_dis / 첫 사이클 q_dis", "ce_valid": "after_checkpoint 의 반대"})


def wide(mat, grid, prefix):
    d = pd.DataFrame(np.array(mat), columns=[f"{prefix}{g:.3f}" for g in grid])
    d.insert(0, "cycle", cyc.cycle.values)
    return d


save(wide(ica_w, F.V_GRID, "V"), "lipo/ica_charge_wide.csv", "사이클 x 전압 격자(3.55~4.19 V, 5 mV)의 dQ/dV [Ah/V]. 1 A 정전류 충전 구간, Savitzky-Golay 31 mV·3차.", {"cycle": "가혹 사이클 번호", "V3.550 …": "그 전압에서의 dQ/dV. 곡선이 닿지 않은 곳은 빈칸"}, fmt="%.6g")
save(wide(qv_w, F.V_GRID, "V"), "lipo/qv_charge_wide.csv", "사이클 x 전압 격자의 충전 전하량 Q(V) [Ah]. 1 A 정전류 충전 구간.", {"cycle": "가혹 사이클 번호", "V3.550 …": "그 전압에 닿을 때까지 충전된 전하량"}, fmt="%.6g")
save(wide(vq_w, F.Q_GRID, "Q"), "lipo/vq_discharge_wide.csv", "사이클 x 용량 격자(0~1.04 Ah, 5 mAh)의 3 A 방전 전압 V(Q) [V].", {"cycle": "가혹 사이클 번호", "Q0.000 …": "그만큼 방전했을 때의 전압. 방전이 끝난 뒤는 빈칸"}, fmt="%.6g")

# --- EIS, 등가회로 맞춤값, SOC 재계산
eis = pd.concat([raw.read_eis(c) for c in raw.CHECKPOINTS], ignore_index=True)
fit = pd.concat([raw.read_ecm_fit(c) for c in raw.CHECKPOINTS], ignore_index=True)
soc_rows, std_rows = [], []
for c in raw.CHECKPOINTS:
    q_std = -TS[("std", c, 1, "discharge")].q_Ah.iloc[-1]
    ks = sorted(files[(files.phase == "par") & (files.cycle == c)].step)
    q_par = np.array([-TS[("par", c, k, "discharge")].q_Ah.iloc[-1] for k in ks])
    v_ld = [TS[("par", c, k, "discharge")].v_V.iloc[0] for k in ks]
    soc_cc = 1 - np.concatenate([[0], np.cumsum(q_par)[:-1]]) / q_std
    for k in ks:
        soc_rows.append({"cycle": c, "k": k, "soc_cc": soc_cc[k], "q_par_Ah": q_par[k], "v_par_start_V": v_ld[k]})
    s0, s1, s2 = TS[("std", c, 0, "charge")], TS[("std", c, 1, "discharge")], TS[("std", c, 2, "charge")]
    cc2, _ = F.split_cc_cv(s2)
    std_rows.append({"cycle": c, "n_stress_done": N_DONE[c], "q_std_dis_Ah": q_std, "q_std_file_Ah": float(std_file.set_index("cycle").q_std_file_Ah[c]),
                     "q_std_chg_Ah": s2.q_Ah.iloc[-1], "q_std_chg_cc_Ah": cc2.q_Ah.iloc[-1], "q_topup_Ah": s0.q_Ah.iloc[-1],
                     "v_topup_start_V": s0.v_V.iloc[0], "n_eis": int((eis[eis.cycle == c].k.nunique())), "n_pardisch": len(ks),
                     "q_par_sum_Ah": q_par.sum(), "q_stress_before_Ah": float(cyc.set_index("cycle").q_dis_Ah.get(N_DONE[c] - 1, np.nan)),
                     "q_stress_after_Ah": float(cyc.set_index("cycle").q_dis_Ah.get(N_DONE[c], np.nan))})
soc = pd.DataFrame(soc_rows)
eis = eis.merge(soc[["cycle", "k", "soc_cc"]], on=["cycle", "k"], how="left")
fit = fit.merge(soc[["cycle", "k", "soc_cc"]], on=["cycle", "k"], how="left")
eis = eis[["cycle", "k", "soc_file", "soc_cc", "freq_Hz", "zre_Ohm", "zim_Ohm"]]
fit.insert(3, "soc_cc", fit.pop("soc_cc"))
fit["R_sum"] = fit.R0 + fit.R1 + fit.R2

feat = []
for (c, k), g in eis.groupby(["cycle", "k"]):
    feat.append({"cycle": c, "k": k, "soc_file": g.soc_file.iloc[0], "soc_cc": g.soc_cc.iloc[0], **F.eis_features(g.freq_Hz.values, g.zre_Ohm.values, g.zim_Ohm.values)})
feat = pd.DataFrame(feat)

# 등가회로 식 확인: 저주파 꼬리의 지수 1(축전기) 과 0.5(바르부르크) 중 어느 쪽이 맞춤값을 재현하는가
P = ["R0", "R1", "Q1", "a1", "R2", "Q2", "a2", "Q", "L"]
res = {1.0: [], 0.5: []}
for r in fit.itertuples():
    g = eis[(eis.cycle == r.cycle) & (eis.k == r.k)]
    z = g.zre_Ohm.values + 1j * g.zim_Ohm.values
    for a in res:
        zm = F.ecm_impedance(g.freq_Hz.values, *[getattr(r, p) for p in P], tail_exp=a)
        res[a].append(np.sqrt(np.mean(np.abs(zm - z) ** 2)))
fit["model_rmse_Ohm"] = res[0.5]
d = (fit.soc_file - fit.soc_cc).abs()
QC["lipo_eis"] = {
    "n_spectra": int(eis.groupby(["cycle", "k"]).ngroups), "n_fit_rows": len(fit),
    "spectra_per_cycle": eis.groupby("cycle").k.nunique().to_dict(),
    "freq_range_Hz": [float(eis.freq_Hz.min()), float(eis.freq_Hz.max())], "points_per_spectrum": int(eis.groupby(["cycle", "k"]).size().iloc[0]),
    "ecm_rmse_mOhm_tail_exp_1": float(np.mean(res[1.0]) * 1e3), "ecm_rmse_mOhm_tail_exp_0.5": float(np.mean(res[0.5]) * 1e3),
    "soc_file_vs_soc_cc_max_abs_diff_by_cycle": d.groupby(fit.cycle).max().round(4).to_dict(),
    "soc_file_cycle0": fit.loc[fit.cycle == 0, "soc_file"].round(4).tolist(),
    "soc_cc_cycle0": fit.loc[fit.cycle == 0, "soc_cc"].round(4).tolist(),
}
save(eis, "lipo/eis_spectra.csv", "점검 시점 7개 x SOC 단계별 EIS(45점, 5 kHz~0.2 Hz).",
     {"cycle": "점검 시점", "k": "측정 순서(0 = 만충)", "soc_file": "원본 SOC.csv 값", "soc_cc": "부분 방전 전하량으로 다시 센 SOC = 1 - (k번째 EIS 전까지 방전량)/기준 용량",
      "freq_Hz": "주파수", "zre_Ohm": "Z'", "zim_Ohm": "Z'' (음수가 용량성. 나이퀴스트는 -zim 을 그린다)"})
save(fit, "lipo/ecm_fit.csv", "원본 LiPO_1_fit 의 등가회로 맞춤값과 오차를 한 표로. 회로: L + R0 + (R1||CPE1) + (R2||CPE2) + 바르부르크 꼬리 1/(Q (jw)^0.5).",
     {"cycle, k, soc_file, soc_cc": "eis_spectra 와 같다", "R0": "옴 저항[Ohm] (원본 열 이름 RO)", "R1, Q1, a1": "첫째 호: 저항, CPE 계수, CPE 지수",
      "R2, Q2, a2": "둘째 호", "Q": "저주파 꼬리(확산)의 계수. 지수를 0.5 로 두어야 원본 스펙트럼이 재현된다(qc.json 참고)", "L": "인덕턴스[H]",
      "*_err": "원본 model_fit_err 파일의 값(맞춤 오차. 정의는 원본 설명 확인 필요)", "R_sum": "R0+R1+R2", "model_rmse_Ohm": "이 맞춤값으로 그린 스펙트럼과 측정의 RMSE"})
save(feat, "lipo/eis_features.csv", "스펙트럼에서 모델 없이 읽은 값. 스펙트럼마다 한 줄.",
     {"r_hf_Ohm": "실수축과 만나는 점의 Z'", "arc_top_freq_Hz / arc_top_negzim_Ohm": "호 꼭대기의 주파수와 -Z''",
      "zre_lf_Ohm / negzim_lf_Ohm / f_lf_Hz": "가장 낮은 주파수에서의 값", "zre_{f}Hz_Ohm / negzim_{f}Hz_Ohm": "1000·100·10·1 Hz 로 보간한 값"})
save(pd.DataFrame(std_rows), "lipo/checkpoints.csv", "점검 시점마다 한 줄: 기준 용량과 EIS 개수.",
     {"cycle": "원본의 점검 이름표(EIS_cycles.csv)", "n_stress_done": "그 점검 전에 끝난 가혹 사이클 수(충전 시작 전압으로 판정). 그림의 가로축은 이것을 쓴다",
      "q_std_dis_Ah": "1 A 방전 용량(적분)", "q_std_file_Ah": "원본 Capacity_std.csv", "q_std_chg_Ah / q_std_chg_cc_Ah": "뒤따르는 1 A CC-CV 충전 용량 / 그중 정전류 구간",
      "q_topup_Ah / v_topup_start_V": "기준 방전 전 보충 충전량과 그 시작 전압", "n_eis / n_pardisch": "EIS 개수 / 부분 방전 개수",
      "q_par_sum_Ah": "부분 방전 합(쉬는 시간이 있어 기준 용량보다 클 수 있다)", "q_stress_before_Ah / q_stress_after_Ah": "점검 바로 앞 / 바로 뒤 가혹 사이클의 3 A 방전 용량"})
save(soc, "lipo/pardisch.csv", "EIS 사이 부분 방전마다 한 줄.", {"k": "k번째 EIS 다음의 부분 방전", "soc_cc": "그 EIS 를 잴 때의 SOC", "q_par_Ah": "부분 방전량", "v_par_start_V": "부분 방전 첫 점(0.3초, 부하 걸린) 전압"})

# --- 점검 시점의 1 A 충전·방전 곡선과 근사 OCV
pocv = []
for c in raw.CHECKPOINTS:
    di, ch = TS[("std", c, 1, "discharge")], TS[("std", c, 2, "charge")]
    cc, _ = F.split_cc_cv(ch)
    qd, qc = -di.q_Ah.values, ch.q_Ah.iloc[-1]
    g = F.SOC_GRID
    v_d = np.interp(g, (1 - qd / qd[-1])[::-1], di.v_V.values[::-1])
    v_c = np.interp(g, cc.q_Ah.values / qc, cc.v_V.values, left=np.nan, right=np.nan)
    f = fit[fit.cycle == c].sort_values("soc_cc")
    r = np.interp(g, f.soc_cc, f.R_sum, left=np.nan, right=np.nan) if len(f) >= 2 else np.full(len(g), np.nan)
    pocv.append(pd.DataFrame({"cycle": c, "soc": g, "q_dis_Ah": (1 - g) * qd[-1], "v_dis_V": v_d, "v_chg_V": v_c,
                              "v_avg_V": (v_d + v_c) / 2, "r_sum_Ohm": r, "v_dis_ir_V": v_d + 1.0 * r, "v_chg_ir_V": v_c - 1.0 * r}))
pocv = pd.concat(pocv, ignore_index=True)
d0 = raw.read_discharge_curve(0, "std")
QC["lipo_checkpoint_curves"] = {
    "std_curve_file_vs_timeseries_max_dV": float(np.abs(d0.v_V.values - TS[("std", 0, 1, "discharge")].v_V.values).max()),
    "mean_chg_minus_dis_gap_V_by_cycle": pocv.assign(gap=pocv.v_chg_V - pocv.v_dis_V).query("0.2<=soc<=0.8").groupby("cycle").gap.mean().round(4).to_dict(),
}
save(pocv, "lipo/checkpoint_curves.csv", "점검 시점의 1 A 방전·충전 곡선을 SOC 격자(0.005 간격)에 올린 것과 근사 OCV 두 가지. 저율속 곡선이 없어서 만든 대용품이다.",
     {"cycle": "점검 시점", "soc": "각 곡선 자신의 용량으로 정한 SOC", "q_dis_Ah": "만충에서부터의 방전량", "v_dis_V": "1 A 방전 전압", "v_chg_V": "1 A 정전류 충전 전압(정전압 구간은 빈칸)",
      "v_avg_V": "근사 OCV ①: 충전과 방전의 평균(대칭인 과전압이 상쇄된다고 가정)", "r_sum_Ohm": "ECM 의 R0+R1+R2 를 soc_cc 로 보간(범위 밖은 빈칸)",
      "v_dis_ir_V / v_chg_ir_V": "근사 OCV ②: 저항 강하만 보정(확산 분극은 남는다)"})

# ----------------------------------------------------------------------------- LFP EIS (data/EIS)
lfp = raw.read_lfp_eis()
lf = []
for (run, s), g in lfp.groupby(["run", "soc_pct"]):
    g = g.sort_values("freq_Hz", ascending=False)
    lf.append({"run": run, "soc_pct": s, "start": g.start.iloc[0], "v_mean_V": g.v_V.mean(), "v_drift_V": g.v_V.iloc[-1] - g.v_V.iloc[0], "T_degC": g.T_degC.mean(),
               **F.eis_features(g.freq_Hz.values, g.zre_Ohm.values, g.zim_Ohm.values)})
lf = pd.DataFrame(lf)
QC["lfp_eis"] = {"n_files": int(lfp.file.nunique()), "soc_levels_by_run": lfp.groupby("run").soc_pct.nunique().to_dict(),
                 "soc_missing_by_run": {int(r): sorted(set(range(5, 101, 5)) - set(g.soc_pct)) for r, g in lfp.groupby("run")},
                 "points_per_spectrum": sorted(lfp.groupby("file").size().unique().tolist()), "freq_range_Hz": [float(lfp.freq_Hz.min()), float(lfp.freq_Hz.max())],
                 "T_unique_degC": sorted(lfp.T_degC.unique().tolist()), "range_unique_Ohm": sorted(lfp.range_Ohm.unique().tolist()),
                 "v_range_V": [float(lfp.v_V.min()), float(lfp.v_V.max())]}
save(lfp, "lfp_eis/spectra.csv", "IFR14500(LFP) 셀의 SOC별 EIS. 두 번 잰 묶음(run 1 = 2023-06-07~08, run 2 = 2023-07-03~04).",
     {"file": "원본 파일 이름", "run": "측정 묶음", "start": "파일 이름의 날짜·시각", "soc_pct": "SOC[%]", "freq_Hz": "주파수", "zre_Ohm": "R(ohm) 열", "zim_Ohm": "X(ohm) 열(음수가 용량성)",
      "v_V": "측정 중 전압", "T_degC": "온도(전부 20)", "range_Ohm": "측정 범위"})
save(lf, "lfp_eis/features.csv", "LFP EIS 스펙트럼마다 한 줄.", {"v_mean_V / v_drift_V": "측정 중 평균 전압과 처음~끝 변화", "나머지": "lipo/eis_features 와 같은 정의"})

# ----------------------------------------------------------------------------- Cell_capacity
meta, cts = raw.read_cell_capacity()
add = []
for c, g in cts.groupby("cell"):
    on = g[g.i_A > 0]
    q = trapz(g.i_A.values, g.t_s.values) / 3.6
    e = trapz(g.i_A.values * g.v_V.values, g.t_s.values) / 3.6
    add.append({"cell": c, "n_rows": len(g), "t_end_s": g.t_s.iloc[-1], "dt_median_s": float(np.median(np.diff(g.t_s))), "q_int_mAh": q, "e_int_mWh": e,
                "v_first_load_V": on.v_V.iloc[0], "v_end_V": g.v_V.iloc[-1], "v_at_50pct_V": np.interp(0.5 * on.t_s.iloc[-1], on.t_s, on.v_V), "i_mean_A": on.i_A.mean()})
meta = meta.merge(pd.DataFrame(add), on="cell")
meta["q_diff_mAh"] = meta.q_int_mAh - meta.q_hdr_mAh
QC["cell_capacity"] = {"n_cells": len(meta), "q_hdr_mAh": meta.set_index("cell").q_hdr_mAh.to_dict(), "max_abs_q_int_minus_hdr_mAh": float(meta.q_diff_mAh.abs().max()),
                       "modes": meta["mode"].unique().tolist(), "i_set_A": meta.i_set_A.unique().tolist(), "v_cut_V": meta.v_cut_set_V.unique().tolist()}
save(meta, "cell_capacity/summary.csv", "EBD-A20H 방전기로 잰 셀 11개의 정전류 방전. 셀마다 한 줄.",
     {"mode, i_set_A, v_cut_set_V": "머리 정보의 방전 방식(D-CC), 설정 전류, 종지 전압", "q_hdr_mAh / e_hdr_mWh / v_avg_hdr_V": "장비가 적은 용량·에너지·평균 전압",
      "q_int_mAh / e_int_mWh": "시계열을 적분한 값", "q_diff_mAh": "적분값 - 장비값", "v_first_load_V / v_at_50pct_V / v_end_V": "부하 첫 점, 방전 시간 절반, 마지막 전압"})
cts["q_mAh"] = cts.groupby("cell", group_keys=False).apply(lambda g: pd.Series(np.concatenate([[0], np.cumsum(np.diff(g.t_s) * (g.i_A.values[1:] + g.i_A.values[:-1]) / 2)]) / 3.6, index=g.index))
save(cts, "cell_capacity/timeseries.csv.gz", "위 방전의 시계열(2초 간격).", {"cell": "BATT 번호", "t_s": "시간", "i_A": "방전 전류(양수)", "v_V": "전압", "q_mAh": "적분한 방전량"}, fmt="%.6g")

# ----------------------------------------------------------------------------- 기록
(PROC / "qc.json").write_text(json.dumps(QC, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
(PROC / "_columns.json").write_text(json.dumps(DESC, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(QC, ensure_ascii=False, indent=1, default=str))
