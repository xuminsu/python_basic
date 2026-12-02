# -*- coding: utf-8 -*-
"""PyBaMM 파라미터 세트에 들어 있는 반쪽셀 OCP(전극 전위) 함수를 표로 꺼낸다.

실행: pip install pybamm  뒤  python src/02_export_halfcell_ocp.py
출력: data/processed/reference/halfcell_ocp.csv, halfcell_sets.csv

주의: 이 표는 '다른 셀'에서 잰 문헌 곡선이다. 내 셀의 반쪽셀 곡선이 아니다.
      분해 결과 옆에는 어떤 세트를 썼는지 반드시 적는다.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pybamm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from battdata import PROC

# 세트 이름: (양극 재료, 음극 재료, 셀, 원 논문) — 재료·서지는 PyBaMM 문서 기준 [TIER2]. 쓰기 전에 원 논문에서 확인할 것
SETS = {
    "Ai2020":      ("LCO", "graphite", "Enertech 파우치", "Ai et al., J. Electrochem. Soc. 167 (2020) 013512"),
    "Marquis2019": ("LCO", "graphite", "Kokam SLPB78205130H", "Marquis et al., J. Electrochem. Soc. 166 (2019) A3693"),
    "Ramadass2004": ("LCO", "graphite", "Sony 18650", "Ramadass et al., J. Electrochem. Soc. 151 (2004) A196"),
    "Ecker2015":   ("Li(Ni0.4Co0.6)O2", "graphite", "Kokam SLPB75106100 7.5 Ah", "Ecker et al., J. Electrochem. Soc. 162 (2015) A1836, A1849"),
    "Chen2020":    ("NMC811", "graphite-SiOx", "LG M50 21700", "Chen et al., J. Electrochem. Soc. 167 (2020) 080534"),
    "ORegan2022":  ("NMC811", "graphite-SiOx", "LG M50 21700", "O'Regan et al., Electrochim. Acta 425 (2022) 140700"),
    "Mohtat2020":  ("NMC532", "graphite", "UMBL 파우치", "Mohtat et al., J. Electrochem. Soc. 167 (2020) 110561"),
    "NCA_Kim2011": ("NCA", "graphite", "원통형", "Kim et al., J. Electrochem. Soc. 158 (2011) A955"),
    "Prada2013":   ("LFP", "graphite", "A123 26650", "Prada et al., J. Electrochem. Soc. 160 (2013) A616"),
}
# 양 끝(전위가 급하게 변하는 곳)은 촘촘하게
STO = np.unique(np.round(np.concatenate([np.linspace(0.001, 0.02, 39), np.linspace(0.02, 0.98, 193), np.linspace(0.98, 0.999, 39)]), 5))


def evaluate(pv, key):
    f = pv[key]
    out = []
    for s in STO:
        try:
            out.append(float(pv.evaluate(f(pybamm.Scalar(float(s))))))
        except Exception:
            out.append(np.nan)
    return np.array(out)


rows, meta = [], []
for name, (pos, neg, cell, ref) in SETS.items():
    try:
        pv = pybamm.ParameterValues(name)
        un, up = evaluate(pv, "Negative electrode OCP [V]"), evaluate(pv, "Positive electrode OCP [V]")
    except Exception as e:
        print("건너뜀", name, type(e).__name__, str(e)[:80])
        continue
    m = {"set": name, "positive": pos, "negative": neg, "cell": cell, "reference": ref,
         "v_min_V": pv["Lower voltage cut-off [V]"], "v_max_V": pv["Upper voltage cut-off [V]"],
         "q_nominal_Ah": pv["Nominal cell capacity [A.h]"]}
    try:
        x0, x100, y100, y0 = pybamm.lithium_ion.get_min_max_stoichiometries(pv)
        m.update(x0=x0, x100=x100, y100=y100, y0=y0)
    except Exception as e:
        print("  화학양론 창 계산 실패", name, type(e).__name__)
    # in_window: 그 세트가 실제로 쓰는 화학양론 범위 안인가. 범위 밖은 맞춤식을 바깥으로 늘인 값이라 믿을 수 없다
    wn = (STO >= m.get("x0", 0)) & (STO <= m.get("x100", 1))
    wp = (STO >= m.get("y100", 0)) & (STO <= m.get("y0", 1))
    for el, mat, u, w in (("negative", neg, un, wn), ("positive", pos, up, wp)):
        rows.append(pd.DataFrame({"set": name, "electrode": el, "material": mat, "sto": STO, "u_V": u, "in_window": w}))
    m["neg_monotonic"] = bool(np.all(np.diff(un[~np.isnan(un)]) <= 1e-9))
    m["pos_monotonic"] = bool(np.all(np.diff(up[~np.isnan(up)]) <= 1e-9))
    m["n_nan"] = int(np.isnan(un).sum() + np.isnan(up).sum())
    meta.append(m)
    print(f"{name:13s} U_n {np.nanmax(un):.3f}->{np.nanmin(un):.3f}  U_p {np.nanmax(up):.3f}->{np.nanmin(up):.3f}  ", {k: round(v, 4) for k, v in m.items() if k in ("x0", "x100", "y100", "y0")})

out = PROC / "reference"
out.mkdir(parents=True, exist_ok=True)
pd.concat(rows, ignore_index=True).to_csv(out / "halfcell_ocp.csv", index=False, float_format="%.6g")
pd.DataFrame(meta).to_csv(out / "halfcell_sets.csv", index=False, float_format="%.6g")
print("pybamm", pybamm.__version__, "→", out)
