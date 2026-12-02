# -*- coding: utf-8 -*-
"""정리된 표로 개요 그림 3장을 그린다. 실행: python src/04_make_figures.py → outputs/figures/data_*.png"""
import platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from battdata import PROC, FIG
from battdata import ocv as O

_c = {"Darwin": ["AppleGothic"], "Windows": ["Malgun Gothic"]}.get(platform.system(), []) + ["NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]
_h = {f.name for f in fm.fontManager.ttflist}
plt.rc("font", family=next((c for c in _c if c in _h), "sans-serif"), size=9)
plt.rcParams["axes.unicode_minus"] = False
FIG.mkdir(parents=True, exist_ok=True)
L = PROC / "lipo"
cyc, ck = pd.read_csv(L / "cycle_features.csv"), pd.read_csv(L / "checkpoints.csv")
cm = plt.cm.viridis


def cbar(fig, ax, vmax, label):
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=ax, pad=0.01).set_label(label)


# ------------------------------------------------------------------ 그림 1: LiPO_1
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
a = ax[0, 0]
a.plot(cyc.cycle, cyc.q_dis_Ah, lw=1.3, label="3 A 방전 (가혹 사이클마다)")
a.plot(ck.n_stress_done, ck.q_std_dis_Ah, "o-", c="C3", ms=5, label="1 A 방전 (점검 7회)")
for n in ck.n_stress_done:
    a.axvline(n, c="0.85", lw=0.8, zorder=0)
a.set(xlabel="끝난 가혹 사이클 수", ylabel="방전 용량 [Ah]", title="(a) 용량 감소. 세로선 = 점검(기준 시험 + EIS)")
a.legend(frameon=False)

a = ax[0, 1]
vq = pd.read_csv(L / "vq_discharge_wide.csv").set_index("cycle")
q = np.array([float(c[1:]) for c in vq.columns])
for n in range(0, 205, 12):
    a.plot(q, vq.loc[n], c=cm(n / 204), lw=1)
a.set(xlabel="방전량 [Ah]", ylabel="전압 [V]", title="(b) 3 A 방전 곡선", ylim=(2.7, 3.9))
cbar(fig, a, 204, "사이클")

a = ax[0, 2]
ica = pd.read_csv(L / "ica_charge_wide.csv").set_index("cycle")
v = np.array([float(c[1:]) for c in ica.columns])
for n in cyc.cycle[cyc.ce_valid].iloc[::12]:
    a.plot(v, ica.loc[n], c=cm(n / 204), lw=1)
a.set(xlabel="전압 [V]", ylabel="dQ/dV [Ah/V]", title="(c) 1 A 충전의 dQ/dV (점검 직후 사이클 제외)", xlim=(3.6, 4.2))
cbar(fig, a, 204, "사이클")

a = ax[1, 0]
eis, fit = pd.read_csv(L / "eis_spectra.csv"), pd.read_csv(L / "ecm_fit.csv")
pick = fit.loc[(fit.soc_cc - 0.78).abs().groupby(fit.cycle).idxmin()]
for r in pick.itertuples():
    g = eis[(eis.cycle == r.cycle) & (eis.k == r.k)]
    n = ck.set_index("cycle").n_stress_done[r.cycle]
    a.plot(g.zre_Ohm * 1e3, -g.zim_Ohm * 1e3, "o-", ms=2.5, lw=1, c=cm(n / 205), label=f"{n}회 (SOC {r.soc_cc:.2f})")
a.set(xlabel="Z' [mΩ]", ylabel="−Z'' [mΩ]", title="(d) 나이퀴스트, SOC 0.75~0.80 부근")
a.set_aspect("equal", adjustable="datalim")
a.legend(frameon=False, fontsize=7.5, title="끝난 사이클 수")

a = ax[1, 1]
x = pick.cycle.map(ck.set_index("cycle").n_stress_done)
for col, lab in (("R0", "R0 (옴 저항)"), ("R1", "R1 (첫째 호)"), ("R2", "R2 (둘째 호)")):
    a.errorbar(x, pick[col] * 1e3, yerr=pick[col + "_err"] * 1e3, marker="o", ms=4, capsize=2, label=lab)
a.plot(cyc.cycle[cyc.ce_valid], cyc.r_proxy_soc50_Ohm[cyc.ce_valid] * 1e3, c="0.6", lw=1, label="충전·방전 전압 차 / 4 A (SOC 50%)")
a.set(xlabel="끝난 가혹 사이클 수", ylabel="저항 [mΩ]", title="(e) 등가회로 맞춤값(같은 SOC)과 저항 대용값")
a.legend(frameon=False, fontsize=7.5)

a = ax[1, 2]
f0 = fit[fit.cycle == 0]
a.plot(f0.k, f0.soc_file, "s-", c="C3", label="원본 SOC.csv")
a.plot(f0.k, f0.soc_cc, "o-", c="C0", label="부분 방전량으로 다시 센 값")
a.set(xlabel="EIS 측정 순서 k (점검 0)", ylabel="SOC", title="(f) 점검 0의 SOC 이름표: k ≥ 2 에서 0.078 어긋남")
a.legend(frameon=False)
fig.suptitle("LiPO_1 — 1 Ah 리튬폴리머 셀 1개, 가혹 사이클 205회(충전 1 A CC-CV, 방전 3 A) + 점검 7회", fontsize=12)
fig.tight_layout()
fig.savefig(FIG / "data_1_lipo_overview.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 그림 2: 근사 OCV, LFP EIS, 셀 용량
fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
a = ax[0]
cp = pd.read_csv(L / "checkpoint_curves.csv")
for c, ls in ((0, "-"), (204, "--")):
    g = cp[cp.cycle == c]
    a.plot(g.q_dis_Ah, g.v_chg_V, ls, c="C3", lw=1, label=f"점검 {c}: 1 A 충전")
    a.plot(g.q_dis_Ah, g.v_dis_V, ls, c="C0", lw=1, label=f"점검 {c}: 1 A 방전")
    a.plot(g.q_dis_Ah, g.v_avg_V, ls, c="k", lw=1.6, label=f"점검 {c}: 평균(근사 OCV)")
a.set(xlabel="만충에서부터의 방전량 [Ah]", ylabel="전압 [V]", title="(a) LiPO 근사 OCV: 충전과 방전의 평균")
a.legend(frameon=False, fontsize=7)

lfp, lf = pd.read_csv(PROC / "lfp_eis" / "spectra.csv"), pd.read_csv(PROC / "lfp_eis" / "features.csv")
a = ax[1]
for s in range(10, 101, 10):
    g = lfp[(lfp.run == 1) & (lfp.soc_pct == s)]
    a.plot(g.zre_Ohm * 1e3, -g.zim_Ohm * 1e3, "o-", ms=2, lw=0.9, c=cm(s / 100))
a.set(xlabel="Z' [mΩ]", ylabel="−Z'' [mΩ]", title="(b) LFP 14500 EIS, run 1 (1 kHz~0.01 Hz, 20 ℃)")
cbar(fig, a, 100, "SOC [%]")
a = ax[2]
for r, m in ((1, "o-"), (2, "s--")):
    g = lf[lf.run == r].sort_values("soc_pct")
    a.plot(g.soc_pct, g.zre_lf_Ohm * 1e3, m, ms=3.5, label=f"run {r}: Z' (0.01 Hz)")
    a.plot(g.soc_pct, g.zre_1000Hz_Ohm * 1e3, m, ms=3.5, alpha=0.6, label=f"run {r}: Z' (1 kHz)")
a.set(xlabel="SOC [%]", ylabel="Z' [mΩ]", title="(c) LFP: 두 번 잰 값의 재현성")
a.legend(frameon=False, fontsize=7.5)
a = ax[3]
ct, cs = pd.read_csv(PROC / "cell_capacity" / "timeseries.csv.gz"), pd.read_csv(PROC / "cell_capacity" / "summary.csv")
for c, g in ct.groupby("cell"):
    a.plot(g.q_mAh, g.v_V, lw=1, c=plt.cm.tab20(c / 12), label=f"{c}: {cs.set_index('cell').q_hdr_mAh[c]:.0f}")
a.set(xlabel="방전량 [mAh]", ylabel="전압 [V]", title="(d) 셀 11개, 0.12 A 방전 (2.0 V 까지)", ylim=(1.95, 3.4))
a.legend(frameon=False, fontsize=6.5, ncol=2, title="셀: 용량[mAh]")
fig.tight_layout()
fig.savefig(FIG / "data_2_pocv_lfp_cells.png", dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 그림 3: 반쪽셀 표, 합성 표본, 새 셀 맞춤
fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
t = pd.read_csv(PROC / "reference" / "halfcell_ocp.csv")
t = t[t.in_window]
for a, el, ttl in ((ax[0], "positive", "(a) 양극 전위 (문헌, 각 세트가 쓰는 범위만)"), (ax[1], "negative", "(b) 음극 전위 (문헌)")):
    for (s, m), g in t[t.electrode == el].groupby(["set", "material"]):
        a.plot(g.sto, g.u_V, lw=1.2, label=f"{s} · {m}")
    a.set(xlabel="화학양론", ylabel="전위 [V vs Li]", title=ttl)
    a.legend(frameon=False, fontsize=6.8)
ax[0].set_ylim(3.0, 4.6)
ax[1].set_ylim(0, 1.0)
a = ax[2]
lab, cur = pd.read_csv(PROC / "synthetic" / "sample_labels.csv"), pd.read_csv(PROC / "synthetic" / "sample_ocv_curves.csv.gz")
qn = np.array([float(c[1:]) for c in cur.columns[1:]])
sub = lab[(lab["set"] == "Ecker2015") & ~lab.clamp100].iloc[:150]
for r in sub.itertuples():
    a.plot(qn, cur.iloc[r.id, 1:], lw=0.6, c=cm(r.lli / 0.3), alpha=0.8)
a.set(xlabel="방전량 / 초기 용량", ylabel="OCV [V]", title="(c) 합성 곡선 표본 150개 (Ecker2015 표, 한계에 걸린 것 제외)")
cbar(fig, a, 0.3, "LLI")
a = ax[3]
bf = pd.read_csv(PROC / "reference" / "lipo_bol_halfcell_check.csv")
c0 = cp[cp.cycle == 0].sort_values("q_dis_Ah")
a.plot(c0.q_dis_Ah, c0.v_avg_V, "k", lw=2, label="LiPO 점검 0 근사 OCV")
b = bf[bf.target == "v_avg_V"]
for mat, c in (("Li(Ni0.4Co0.6)O2", "C0"), ("NMC811", "C2"), ("LCO", "C3")):
    r = b[b.pos_material == mat].iloc[0]
    v = O.curve_from_start(O.HalfCells(r.pos_set, r.neg_set), r.Cn, r.Cp, r.x100, r.y100, c0.q_dis_Ah.values)
    a.plot(c0.q_dis_Ah, v, c=c, lw=1, label=f"{mat} ({r.pos_set}+{r.neg_set} 흑연), RMSE {r.rmse_V*1e3:.0f} mV")
a.set(xlabel="만충에서부터의 방전량 [Ah]", ylabel="전압 [V]", title="(d) 새 셀에 문헌 반쪽셀 쌍 맞춰 보기")
a.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "data_3_halfcell_synthetic.png", dpi=130)
plt.close(fig)
print("그림 3장 →", FIG)
