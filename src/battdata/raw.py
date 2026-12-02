"""원본 파일 읽기. 원본은 탭 구분, 머리글 없음, 줄 끝이 CRLF 이다."""
import re
import numpy as np
import pandas as pd
from . import RAW

LIPO = RAW / "LiPO_1"
LIPO_TS = LIPO / "EIS_Charge_discharge"
LIPO_FIT = RAW / "LiPO_1_fit"
CHECKPOINTS = [0, 45, 90, 116, 135, 180, 204]  # EIS_cycles.csv 와 같다


def _tab(path, names):
    return pd.read_csv(path, sep="\t", header=None, names=names)


def split_segments(df):
    """시간이 뒤로 가는 곳(타이머 초기화)에서 잘라 조각 목록으로 돌려준다."""
    cut = [0, *(np.where(np.diff(df["t_s"].values) <= 0)[0] + 1), len(df)]
    return [df.iloc[i:j].reset_index(drop=True) for i, j in zip(cut[:-1], cut[1:])]


def read_timeseries(path):
    """시간[s]·전류[A]·전압[V] 파일을 읽는다.

    시간이 뒤로 가는 파일이 두 종류 있다.
    (1) 앞부분이 한 번 더 들어 있는 파일: 뒤 조각이 앞 조각을 그대로 포함한다 → 앞 조각을 버린다.
    (2) 측정이 잠깐 멈췄다 이어진 파일: 시계는 이어지고 몇 초가 겹친다 → 겹친 시간만 빼고 잇는다.
    돌려주는 값: (표, 정보 dict)
    """
    df = _tab(path, ["t_s", "i_A", "v_V"])
    segs = split_segments(df)
    info = {"n_raw": len(df), "n_segments": len(segs), "n_dropped": 0, "joined": False, "n_overlap_dropped": 0}
    keep = [segs[-1]]
    for s in reversed(segs[:-1]):
        nxt = keep[0]
        n = len(s)
        if n <= len(nxt) and np.allclose(s.values, nxt.values[:n], atol=1e-9):
            info["n_dropped"] += n          # (1) 중복 조각 → 버림
            continue
        t_end = s["t_s"].iloc[-1]
        if nxt["t_s"].iloc[0] > 5:          # (2) 시계가 이어짐 → 겹친 구간을 뒤 조각에서 뺀다
            m = nxt["t_s"] > t_end
            info["n_overlap_dropped"] += int((~m).sum())
            nxt = nxt[m]
        else:                               # 시계가 0 으로 돌아갔는데 중복도 아님 → 시간을 밀어 잇는다
            nxt = nxt.assign(t_s=nxt["t_s"] + t_end)
        keep[0] = nxt
        keep.insert(0, s)
        info["joined"] = True
    out = pd.concat(keep, ignore_index=True)
    out["q_Ah"] = np.concatenate([[0.0], np.cumsum(np.diff(out.t_s) * (out.i_A.values[1:] + out.i_A.values[:-1]) / 2)]) / 3600
    return out, info


def list_lipo_timeseries():
    """EIS_Charge_discharge 폴더의 시계열 파일을 (phase, cycle, step, kind, path) 표로 정리한다.

    파일 이름 규칙
      0_{cycle}_{step}_stdcharge|stddischarge : 기준(1 A) 시험. step 0 보충 충전, 1 방전, 2 충전
      1_{cycle}_{k}_pardisch                  : EIS 사이의 부분 방전(1 A, 360 s). k번째 EIS 뒤에 k번째 부분 방전
      2_{cycle}_stresscharge|stressdischarge  : 가혹 사이클. 충전 1 A CC-CV, 방전 3 A
    """
    rows = []
    for p in sorted(LIPO_TS.glob("*.csv")):
        m = re.fullmatch(r"(\d)_(\d+)(?:_(\d+))?_(stdcharge|stddischarge|pardisch|stresscharge|stressdischarge)\.csv", p.name)
        if not m:
            continue
        phase = {"0": "std", "1": "par", "2": "stress"}[m.group(1)]
        kind = "charge" if m.group(4).endswith("charge") and "dis" not in m.group(4) else "discharge"
        rows.append((phase, int(m.group(2)), int(m.group(3) or 0), kind, p))
    return pd.DataFrame(rows, columns=["phase", "cycle", "step", "kind", "path"]).sort_values(["cycle", "phase", "step", "kind"]).reset_index(drop=True)


def read_capacity():
    std = _tab(LIPO / "Capacity" / "Capacity_std.csv", ["cycle", "q_std_file_Ah"]).astype({"cycle": int})
    stress = _tab(LIPO / "Capacity" / "Capacity_stress.csv", ["q_stress_file_Ah"])
    stress.insert(0, "cycle", np.arange(len(stress)))
    return std, stress


def read_discharge_curve(cycle, kind="stress"):
    """Discharge_curve 폴더. 첫 열은 시간이 아니라 방전 용량[Ah] 이다."""
    return _tab(LIPO / "Discharge_curve" / f"{cycle}_Discharge_{kind}.csv", ["q_Ah", "v_V"])


def read_eis(cycle):
    """한 점검 시점의 EIS 전부. 열: k(측정 순서), soc_file, freq_Hz, zre_Ohm, zim_Ohm (zim<0 이 용량성)."""
    d = LIPO_TS / f"EIS_{cycle}"
    soc = _tab(d / "SOC.csv", ["soc"])["soc"].values
    out = []
    for k in range(len(soc)):
        e = _tab(d / f"{k}_EIS.csv", ["freq_Hz", "zre_Ohm", "zim_Ohm"])
        e.insert(0, "soc_file", soc[k])
        e.insert(0, "k", k)
        out.append(e)
    out = pd.concat(out, ignore_index=True)
    out.insert(0, "cycle", cycle)
    return out


def read_ecm_fit(cycle):
    """등가회로 맞춤값과 오차. 원본 열 이름 RO(영문 O)는 R0 으로 바꾼다."""
    v = pd.read_csv(LIPO_FIT / f"model_fit_cycle_{cycle}.csv").rename(columns={"RO": "R0", "SOC": "soc_file"})
    e = pd.read_csv(LIPO_FIT / f"model_fit_err_cycle_{cycle}.csv").rename(columns={"RO": "R0", "SOC": "soc_file"})
    e = e.drop(columns="soc_file").add_suffix("_err")
    out = pd.concat([v, e], axis=1)
    out.insert(0, "k", np.arange(len(out)))
    out.insert(0, "cycle", cycle)
    return out


def read_lfp_eis():
    """data/EIS: LFP 14500 셀의 SOC별 EIS (머리글 있음, 쉼표 구분)."""
    out = []
    for p in sorted((RAW / "EIS").glob("*.csv")):
        m = re.fullmatch(r"(\w+?)_(IFR14500)_SoC_(\d+)_(\d\d)-(\d\d)-(\d{4})_(\d\d)-(\d\d)\.csv", p.name)
        d = pd.read_csv(p)
        d.columns = ["freq_Hz", "zre_Ohm", "zim_Ohm", "v_V", "T_degC", "range_Ohm"]
        d.insert(0, "soc_pct", int(m.group(3)))
        d.insert(0, "start", pd.Timestamp(int(m.group(6)), int(m.group(5)), int(m.group(4)), int(m.group(7)), int(m.group(8))))
        d.insert(0, "file", p.name)
        out.append(d)
    out = pd.concat(out, ignore_index=True)
    # 측정 묶음: 2023-06-07~08 = run 1, 2023-07-03~04 = run 2
    out.insert(1, "run", np.where(out["start"] < pd.Timestamp(2023, 6, 20), 1, 2))
    return out


def read_cell_capacity():
    """data/Cell_capacity: EBD-A20H 방전기 기록. 위 10줄이 머리 정보, 그 아래가 시계열."""
    meta, ts = [], []
    for p in sorted((RAW / "Cell_capacity").glob("*.csv")):
        head = p.read_text(encoding="ascii", errors="replace").splitlines()[:10]
        kv = dict(h.split(":", 1) for h in head if ":" in h and not h.startswith("-"))
        mode = re.fullmatch(r"\s*(\S+)\s+([\d.]+)A\s+([\d.]+)V\s*", kv["Mode"])
        num = lambda s: float(re.sub(r"[^\d.]", "", s))
        cell = re.search(r"BATT(\d+)", p.name).group(1)
        d = pd.read_csv(p, skiprows=10)
        d.columns = ["t_s", "i_A", "v_V"]
        d.insert(0, "cell", int(cell))
        ts.append(d)
        meta.append({"cell": int(cell), "file": p.name, "device": kv["Device"], "mode": mode.group(1),
                     "i_set_A": float(mode.group(2)), "v_cut_set_V": float(mode.group(3)),
                     "v_begin_hdr_V": num(kv["Begin Volt"]), "v_cutoff_hdr_V": num(kv["Cutoff Volt"]),
                     "q_hdr_mAh": num(kv["Capacity"]), "e_hdr_mWh": num(kv["Energy"]), "v_avg_hdr_V": num(kv["Avg Volt"])})
    return pd.DataFrame(meta), pd.concat(ts, ignore_index=True)
