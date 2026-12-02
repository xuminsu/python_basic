"""battdata: DAB 열화 프로젝트의 원본 데이터 읽기·정리·특징량 계산 모음.

원본(data/LiPO_1, data/LiPO_1_fit, data/EIS, data/Cell_capacity)은 읽기만 하고,
정리된 표는 data/processed/ 아래에 쓴다.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data"
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"

# numpy 2 는 trapezoid, numpy 1 은 trapz (aice 환경은 numpy 1)
trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
