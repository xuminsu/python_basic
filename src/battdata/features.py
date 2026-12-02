"""곡선에서 특징량을 뽑는 함수들."""
import numpy as np
from scipy.signal import savgol_filter, find_peaks
from . import trapz

V_GRID = np.round(np.arange(3.55, 4.1901, 0.005), 3)     # 1C 충전 곡선용 전압 격자 (5 mV)
Q_GRID = np.round(np.arange(0.0, 1.0401, 0.005), 3)      # 방전 곡선용 용량 격자 (5 mAh)
SOC_GRID = np.round(np.arange(0.0, 1.0001, 0.005), 3)
CC_TOL = 0.02                                            # |I - 1 A| 가 이 안이면 정전류 구간으로 본다


def split_cc_cv(ts, i_cc=1.0):
    """충전 시계열을 정전류(CC)와 정전압(CV) 구간으로 나눈다. CC 끝 = 전류가 처음 내려가는 곳."""
    cc = np.abs(ts.i_A.values - i_cc) < CC_TOL
    end = len(cc) if cc.all() else int(np.argmin(cc))
    return ts.iloc[:end], ts.iloc[end:]


def q_of_v(ts_cc, v_grid=V_GRID):
    """CC 충전 구간의 Q(V). 전압이 측정 범위를 벗어나는 격자는 NaN."""
    v = np.maximum.accumulate(ts_cc.v_V.values)           # 잡음으로 생기는 되돌림 제거
    q = ts_cc.q_Ah.values
    v, idx = np.unique(v, return_index=True)
    out = np.interp(v_grid, v, q[idx], left=np.nan, right=np.nan)
    return out


def ica(ts_cc, v_grid=V_GRID, window_mV=31, order=3):
    """dQ/dV [Ah/V]. 1 mV 격자로 보간한 뒤 Savitzky-Golay 미분, 그다음 v_grid 로 옮긴다."""
    v = np.maximum.accumulate(ts_cc.v_V.values)
    v, idx = np.unique(v, return_index=True)
    q = ts_cc.q_Ah.values[idx]
    fine = np.arange(np.ceil(v[0] * 1000), np.floor(v[-1] * 1000) + 1) / 1000
    if len(fine) < window_mV + 2:
        return np.full(len(v_grid), np.nan)
    dq = savgol_filter(np.interp(fine, v, q), window_mV, order, deriv=1, delta=0.001)
    return np.interp(v_grid, fine, dq, left=np.nan, right=np.nan)


def ica_peaks(dqdv, v_grid=V_GRID, n=2):
    """dQ/dV 봉우리 중 큰 것 n개의 (전압, 높이). 없으면 NaN."""
    y = np.nan_to_num(dqdv, nan=0.0)
    pk, prop = find_peaks(y, prominence=0.05 * np.nanmax(y))
    order = pk[np.argsort(y[pk])[::-1]][:n]
    order = np.sort(order)[::-1]                          # 높은 전압부터
    out = []
    for j in range(n):
        out += [v_grid[order[j]], y[order[j]]] if j < len(order) else [np.nan, np.nan]
    return out


def v_of_q(q, v, q_grid=Q_GRID):
    return np.interp(q_grid, q, v, left=np.nan, right=np.nan)


def mean_voltage(ts):
    """용량 가중 평균 전압 = 에너지 / 용량."""
    e = trapz(ts.v_V.values * ts.i_A.values, ts.t_s.values) / 3600
    q = trapz(ts.i_A.values, ts.t_s.values) / 3600
    return e / q, abs(e)


def hf_intercept(freq, zre, zim):
    """나이퀴스트 그림이 실수축을 지나는 점(유도성 → 용량성으로 바뀌는 곳)의 Z'."""
    s = np.sign(zim)
    j = np.where((s[:-1] > 0) & (s[1:] <= 0))[0]
    if len(j) == 0:
        return np.nan
    j = j[0]
    w = zim[j] / (zim[j] - zim[j + 1])
    return zre[j] + w * (zre[j + 1] - zre[j])


def eis_features(freq, zre, zim):
    """모델 없이 스펙트럼에서 바로 읽는 값들."""
    out = {"r_hf_Ohm": hf_intercept(freq, zre, zim)}
    cap = zim < 0
    if cap.any():
        j = np.argmax(-zim * cap)
        # 호 꼭대기: 용량성 구간에서 -Z'' 의 국소 최대 (저주파 꼬리 제외)
        pk, _ = find_peaks(-zim)
        if len(pk):
            j = pk[np.argmax(-zim[pk])]
            out.update(arc_top_freq_Hz=freq[j], arc_top_negzim_Ohm=-zim[j])
        else:
            out.update(arc_top_freq_Hz=np.nan, arc_top_negzim_Ohm=np.nan)
    out["zre_lf_Ohm"] = zre[np.argmin(freq)]
    out["negzim_lf_Ohm"] = -zim[np.argmin(freq)]
    out["f_lf_Hz"] = freq.min()
    for f0 in (1000.0, 100.0, 10.0, 1.0):
        o = np.argsort(freq)
        if freq.min() <= f0 <= freq.max():
            out[f"zre_{int(f0)}Hz_Ohm"] = np.interp(np.log(f0), np.log(freq[o]), zre[o])
            out[f"negzim_{int(f0)}Hz_Ohm"] = -np.interp(np.log(f0), np.log(freq[o]), zim[o])
    return out


def ecm_impedance(freq, R0, R1, Q1, a1, R2, Q2, a2, Q, L, tail_exp=0.5):
    """LiPO_1_fit 의 등가회로: L + R0 + (R1 || CPE1) + (R2 || CPE2) + 확산 꼬리 1/(Q (jw)^tail_exp). tail_exp=0.5 가 원본 맞춤과 맞는다."""
    jw = 1j * 2 * np.pi * np.asarray(freq)
    z = jw * L + R0 + R1 / (1 + R1 * Q1 * jw ** a1) + R2 / (1 + R2 * Q2 * jw ** a2) + 1 / (Q * jw ** tail_exp)
    return z
