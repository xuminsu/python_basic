"""반쪽셀 두 개로 전체 셀 OCV 를 합성하는 참고용 모델 (초안).

    V(q) = U_p(y) - U_n(x)

x: 음극(흑연) 화학양론, y: 양극 화학양론. 만충에서 q [Ah] 만큼 방전하면
    x = x100 - q / Cn,    y = y100 + q / Cp
Cn, Cp: 전극 용량 [Ah].  nLi = Cn*x + Cp*y: 두 전극에 든 리튬 총량 [Ah] (방전 중 일정).

열화 세 가지는 이 세 숫자를 줄이는 것으로 정의한다.
    Cn  = Cn0  * (1 - LAM_NE)      음극 활물질 손실
    Cp  = Cp0  * (1 - LAM_PE)      양극 활물질 손실
    nLi = nLi0 * (1 - LLI)         리튬 손실
(가정: 활물질이 사라질 때 그 안의 리튬은 따로 세지 않는다. 리튬이 든 채로 떨어져 나가는 경우는 LLI 에 얹어서 표현한다.)

같은 형식의 모델: Dubarry et al. (2012), Birkl et al. (2017), Mohtat et al. (2019). PyBaMM 의 ElectrodeSOHSolver 와 같은 식이다.

이 파일은 데이터 형식을 정하고 반쪽셀 표를 점검하려고 만든 초안이다. 1단계의 분해 코드는 따로 짠다.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from . import PROC

EPS = 0.0015  # 반쪽셀 표의 양 끝(0.001~0.999) 밖으로 나가지 않게


class HalfCells:
    """halfcell_ocp.csv 에서 양극·음극 표 하나씩을 골라 보간 함수로 만든다."""

    def __init__(self, pos_set, neg_set=None, table=None):
        t = pd.read_csv(PROC / "reference" / "halfcell_ocp.csv") if table is None else table
        neg_set = neg_set or pos_set
        p = t[(t["set"] == pos_set) & (t.electrode == "positive")].dropna()
        n = t[(t["set"] == neg_set) & (t.electrode == "negative")].dropna()
        self.pos_set, self.neg_set = pos_set, neg_set
        self._p, self._n = (p.sto.values, p.u_V.values), (n.sto.values, n.u_V.values)

    def Up(self, y):
        return np.interp(y, *self._p)

    def Un(self, x):
        return np.interp(x, *self._n)


def curve_from_start(hc, Cn, Cp, x100, y100, q):
    """만충 화학양론(x100, y100)에서 q [Ah] 방전했을 때의 OCV. 범위를 벗어난 점은 NaN."""
    x, y = x100 - q / Cn, y100 + q / Cp
    v = hc.Up(y) - hc.Un(x)
    return np.where((x >= EPS) & (x <= 1 - EPS) & (y >= EPS) & (y <= 1 - EPS), v, np.nan)


def solve_limits(hc, Cn, Cp, nLi, v_max, v_min):
    """전압 상한·하한에서의 화학양론을 푼다. 돌려주는 값: dict(x100, y100, x0, y0, Q). 풀 수 없으면 NaN."""
    lo = max(EPS, (nLi - Cp * (1 - EPS)) / Cn)
    hi = min(1 - EPS, (nLi - Cp * EPS) / Cn)
    f = lambda x, v: hc.Up((nLi - Cn * x) / Cp) - hc.Un(x) - v     # x 가 커지면 전압이 올라간다
    out = {}
    if lo >= hi:
        return dict(x100=np.nan, y100=np.nan, x0=np.nan, y0=np.nan, Q=np.nan, clamp100=True, clamp0=True)
    for key, v in (("100", v_max), ("0", v_min)):
        a, b = f(lo, v), f(hi, v)
        if a > 0:      # 가장 낮은 x 에서도 전압이 v 보다 높다 → 화학양론 한계에 먼저 닿는다
            x = lo
        elif b < 0:    # 가장 높은 x 에서도 전압이 v 에 못 미친다 → 음극이 먼저 가득 찬다(실제 셀이라면 리튬 석출 영역)
            x = hi
        else:
            x = brentq(f, lo, hi, args=(v,), xtol=1e-10)
        out["x" + key], out["y" + key] = x, (nLi - Cn * x) / Cp
        out["clamp" + key] = bool(a > 0 or b < 0)      # 참이면 전압 한계가 아니라 화학양론 한계에서 멈춘 것
    out["Q"] = Cn * (out["x100"] - out["x0"])
    return out


def bol_from_windows(hc, x0, x100, y100, y0, q0=1.0):
    """문헌 세트의 화학양론 창에서 초기(BOL) 전극 용량과 리튬 총량을 정한다. 셀 용량을 q0 로 맞춘다."""
    Cn, Cp = q0 / (x100 - x0), q0 / (y0 - y100)
    return dict(Cn0=Cn, Cp0=Cp, nLi0=Cn * x100 + Cp * y100,
                v_max=float(hc.Up(y100) - hc.Un(x100)), v_min=float(hc.Up(y0) - hc.Un(x0)))


def degraded_curve(hc, bol, lli=0.0, lam_pe=0.0, lam_ne=0.0, n=201):
    """열화 세 값이 주어졌을 때의 OCV 곡선. 돌려주는 값: (q [Ah], V, 한계 dict)."""
    Cn, Cp, nLi = bol["Cn0"] * (1 - lam_ne), bol["Cp0"] * (1 - lam_pe), bol["nLi0"] * (1 - lli)
    lim = solve_limits(hc, Cn, Cp, nLi, bol["v_max"], bol["v_min"])
    if not np.isfinite(lim["Q"]) or lim["Q"] <= 0:
        return None, None, lim
    q = np.linspace(0, lim["Q"], n)
    return q, hc.Up(lim["y100"] + q / Cp) - hc.Un(lim["x100"] - q / Cn), lim


def fit_start_form(hc, q, v, q_scale, n_start=24, seed=0):
    """측정 곡선 V(q) 에 (Cn, Cp, x100, y100) 네 값을 맞춘다. 반쪽셀 곡선을 '늘이고 미는' 고전적 방법.

    여러 초기값에서 시작해 가장 잘 맞는 해를 고른다. 돌려주는 값: dict(Cn, Cp, x100, y100, nLi, rmse_V, n_bad).
    """
    ok = np.isfinite(v)
    q, v = q[ok], v[ok]
    rng = np.random.default_rng(seed)

    def resid(p):
        m = curve_from_start(hc, p[0], p[1], p[2], p[3], q)
        return np.where(np.isfinite(m), m - v, 0.5)          # 범위를 벗어난 점은 큰 벌점

    best = None
    for _ in range(n_start):
        p0 = [q_scale * rng.uniform(1.0, 1.6), q_scale * rng.uniform(1.0, 2.2), rng.uniform(0.6, 0.98), rng.uniform(0.02, 0.5)]
        r = least_squares(resid, p0, bounds=([0.8 * q_scale, 0.8 * q_scale, 0.3, EPS], [3 * q_scale, 4 * q_scale, 1 - EPS, 0.7]))
        if best is None or r.cost < best.cost:
            best = r
    Cn, Cp, x100, y100 = best.x
    m = curve_from_start(hc, Cn, Cp, x100, y100, q)
    return dict(Cn=Cn, Cp=Cp, x100=x100, y100=y100, nLi=Cn * x100 + Cp * y100,
                rmse_V=float(np.sqrt(np.nanmean((m - v) ** 2))), n_bad=int(np.isnan(m).sum()))
