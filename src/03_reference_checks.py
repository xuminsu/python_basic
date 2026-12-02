# -*- coding: utf-8 -*-
"""참고용 OCV 모델 점검 세 가지. 실행: python src/03_reference_checks.py

(a) battdata.ocv 의 전압 한계 풀이를 PyBaMM ElectrodeSOHSolver 와 대조 (pybamm 이 있을 때만)
(b) LiPO 새 셀(점검 0)의 근사 OCV 에 문헌 반쪽셀 쌍을 맞춰 보고, 어느 양극이 그럴듯한지 본다
(c) 합성 곡선 표본을 만든다 (형식 확인용. 본 학습 데이터는 따로 만든다)

분해(사이클별 LLI·LAM 추정)는 여기서 하지 않는다.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from battdata import PROC
from battdata import ocv as O

REF = PROC / "reference"
sets = pd.read_csv(REF / "halfcell_sets.csv").set_index("set")
out = {}

# ---------------------------------------------------------------- (a) PyBaMM 과 대조
try:
    import pybamm
    chk = []
    for name in ("Ai2020", "Chen2020"):
        pv = pybamm.ParameterValues(name)
        par = pybamm.LithiumIonParameters()
        Qn, Qp, QLi = (float(pv.evaluate(s)) for s in (par.n.Q_init, par.p.Q_init, par.Q_Li_particles_init))
        hc = O.HalfCells(name)
        vmax, vmin = pv["Open-circuit voltage at 100% SOC [V]"], pv["Open-circuit voltage at 0% SOC [V]"]
        for lam_ne, lam_pe, lli in ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.15), (0.1, 0.05, 0.2)):
            inp = {"Q_n": Qn * (1 - lam_ne), "Q_p": Qp * (1 - lam_pe), "Q_Li": QLi * (1 - lli)}
            ref = pybamm.lithium_ion.ElectrodeSOHSolver(pv, par).solve(inp)
            mine = O.solve_limits(hc, inp["Q_n"], inp["Q_p"], inp["Q_Li"], vmax, vmin)
            chk.append({"set": name, "lam_ne": lam_ne, "lam_pe": lam_pe, "lli": lli,
                        **{f"d_{k}": float(mine[k] - float(np.ravel(ref[r])[0])) for k, r in (("x100", "x_100"), ("y100", "y_100"), ("x0", "x_0"), ("y0", "y_0"), ("Q", "Q"))},
                        "Q_pybamm": float(np.ravel(ref["Q"])[0]), "x100_pybamm": float(np.ravel(ref["x_100"])[0]), "y100_pybamm": float(np.ravel(ref["y_100"])[0]),
                        # 내 풀이가 두 식(리튬 총량, 상한 전압)을 실제로 만족하는지
                        "my_v_resid": float(hc.Up(mine["y100"]) - hc.Un(mine["x100"]) - vmax),
                        "pybamm_v_resid": float(pv.evaluate(pv["Positive electrode OCP [V]"](pybamm.Scalar(float(np.ravel(ref["y_100"])[0]))))
                                                - pv.evaluate(pv["Negative electrode OCP [V]"](pybamm.Scalar(float(np.ravel(ref["x_100"])[0])))) - vmax),
                        "my_li_resid": float(inp["Q_n"] * mine["x100"] + inp["Q_p"] * mine["y100"] - inp["Q_Li"])})
    chk = pd.DataFrame(chk)
    # PyBaMM 풀이가 자기 전압 조건(만충 전압 = v_max)을 만족하지 못한 경우가 있다(수렴 실패). 그런 경우와,
    # 내 풀이가 표 끝(x = 0.994)에 닿아 멈춘 경우는 비교에서 뺀다.
    chk["pybamm_in_range"] = (chk.pybamm_v_resid.abs() < 1e-3) & (chk.my_v_resid.abs() < 1e-3)
    print(chk.round(5).to_string())
    ok = chk[chk.pybamm_in_range]
    out["a_vs_pybamm"] = {"n_cases": len(chk), "n_compared": len(ok), "max_abs_d_sto": float(ok[["d_x100", "d_y100", "d_x0", "d_y0"]].abs().max().max()),
                          "max_rel_d_Q": float((ok.d_Q.abs() / ok.Q_pybamm).max()),
                          "excluded": chk.loc[~chk.pybamm_in_range, ["set", "lam_ne", "lam_pe", "lli", "pybamm_v_resid", "my_v_resid"]].round(4).to_dict("records"),
                          "my_max_abs_v_resid_V": float(chk.my_v_resid.abs().max()), "my_max_abs_li_resid_Ah": float(chk.my_li_resid.abs().max())}
except ImportError:
    print("pybamm 없음 → (a) 건너뜀 (전에 저장한 결과가 있으면 그대로 둔다)")
    old = REF / "reference_checks.json"
    if old.exists() and "a_vs_pybamm" in json.loads(old.read_text(encoding="utf-8")):
        out["a_vs_pybamm"] = json.loads(old.read_text(encoding="utf-8"))["a_vs_pybamm"]

# ---------------------------------------------------------------- (b) LiPO 새 셀에 어느 반쪽셀 쌍이 맞나
cp = pd.read_csv(PROC / "lipo" / "checkpoint_curves.csv")
c0 = cp[cp.cycle == 0].sort_values("q_dis_Ah")
fits = []
for target in ("v_avg_V", "v_dis_ir_V"):
    for pos in ("Ai2020", "Marquis2019", "Ecker2015", "Chen2020", "Mohtat2020"):
        for neg in dict.fromkeys((pos, "Ai2020", "Ecker2015")):
            r = O.fit_start_form(O.HalfCells(pos, neg), c0.q_dis_Ah.values, c0[target].values, q_scale=c0.q_dis_Ah.max())
            fits.append({"target": target, "pos_set": pos, "pos_material": sets.positive[pos], "neg_set": neg, **r})
fits = pd.DataFrame(fits).sort_values(["target", "rmse_V"])
fits.to_csv(REF / "lipo_bol_halfcell_check.csv", index=False, float_format="%.5g")
print(fits.round(4).to_string())
out["b_lipo_bol"] = {t: g.groupby("pos_material").rmse_V.min().round(4).sort_values().to_dict() for t, g in fits.groupby("target")}

# ---------------------------------------------------------------- (c) 합성 곡선 표본
rng = np.random.default_rng(20261202)
QN = np.round(np.linspace(0, 1, 201), 3)           # BOL 용량으로 나눈 방전량
lab, cur = [], []
for name in ("Ai2020", "Ecker2015"):
    hc = O.HalfCells(name)
    s = sets.loc[name]
    bol = O.bol_from_windows(hc, s.x0, s.x100, s.y100, s.y0, q0=1.0)
    draws = np.vstack([[0, 0, 0], rng.uniform(0, 0.3, size=(999, 3))])
    for lli, lam_pe, lam_ne in draws:
        q, v, lim = O.degraded_curve(hc, bol, lli, lam_pe, lam_ne)
        if q is None:
            continue
        lab.append({"id": len(lab), "set": name, "positive": s.positive, "lli": lli, "lam_pe": lam_pe, "lam_ne": lam_ne, "q_rel": lim["Q"],
                    "x100": lim["x100"], "y100": lim["y100"], "x0": lim["x0"], "y0": lim["y0"], "v_max": bol["v_max"], "v_min": bol["v_min"],
                    "clamp100": lim["clamp100"], "clamp0": lim["clamp0"]})
        cur.append(np.interp(QN, q, v, right=np.nan))
lab = pd.DataFrame(lab)
cur = pd.DataFrame(np.array(cur), columns=[f"q{g:.3f}" for g in QN])
cur.insert(0, "id", lab.id)
(PROC / "synthetic").mkdir(exist_ok=True)
lab.to_csv(PROC / "synthetic" / "sample_labels.csv", index=False, float_format="%.6g")
cur.to_csv(PROC / "synthetic" / "sample_ocv_curves.csv.gz", index=False, float_format="%.5f")
out["c_synthetic"] = {"n": len(lab), "by_set": lab["set"].value_counts().to_dict(), "q_rel_range": [float(lab.q_rel.min()), float(lab.q_rel.max())],
                      "q_rel_bol": lab.loc[(lab.lli == 0) & (lab.lam_pe == 0) & (lab.lam_ne == 0), "q_rel"].round(5).tolist(),
                      "corr_q_rel": lab[["lli", "lam_pe", "lam_ne"]].corrwith(lab.q_rel).round(3).to_dict(),
                      "n_clamp100": int(lab.clamp100.sum()), "n_clamp0": int(lab.clamp0.sum())}
(REF / "reference_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
