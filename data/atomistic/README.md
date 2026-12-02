# data/atomistic — 3단계(DFT·MLIP)에서 쓸 데이터 자리

아직 비어 있다. 무엇을 계산할지는 **1월 중순의 열화 모드 분해 결과를 보고 정한다.** 계획은 옵시디언 「🎯 겨울 목표 — MLIP 논문 100% 이해 (Zhang 2026)」 §3 에 있다.

## 셀 결과 → 원자 단위 대상 (넘기는 것은 숫자가 아니라 "어디를 볼지")

| 셀에서 나온 결과 | 원자 단위 질문 | 계산 대상 |
|---|---|---|
| LLI 가 주도 | 리튬이 어디에 갇히나 | SEI 성분(Li2CO3, 무거우면 LiF) 안 Li 이동 장벽 ← 현재 계획 |
| 음극 LAM 이 큼 | 흑연이 왜 기능을 잃나 | 흑연 층간 Li 확산 |
| 양극 LAM 이 큼 | 양극이 왜 무너지나 | 양극 표면 산소 빠짐, 전이금속 용출 |

## 폴더와 파일 규칙 (만들 때 이대로)

| 경로 | 내용 | 형식 |
|---|---|---|
| `structures/` | 단위 셀, 초격자, 결함 셀 | CIF 또는 extxyz. 출처(예: Materials Project 번호)를 파일 머리에 적는다 |
| `sampling/` | 범용 MACE 로 뽑은 MD 궤적, 고른 구조 30~50개 | extxyz |
| `dft/` | QE 단일점 입력·출력 | 구조마다 폴더 하나 |
| `dataset/train.extxyz`, `dataset/test.extxyz` | 에너지[eV], 힘[eV/Å], 응력. 같은 조성·같은 전하로 통일 | extxyz |
| `neb/` | CI-NEB 경로와 장벽 | extxyz + `barriers.csv` |
| `sei_li_transport_prior.csv` | 원자 단위 → 셀 모델로 넘기는 표. 지금은 문헌값 두 줄뿐 | 아래 |

`sei_li_transport_prior.csv` 열: `material, path, Ea_eV, source, grade, note`. `grade` 는 `[원본]`(내 계산) / `[TIER2]`(문헌) / `[확인필요]`.

## 데이터셋에 꼭 같이 적을 것

DFT 조건(범함수, 유사퍼텐셜, cutoff, k점, 전하 상태), 구조 개수, 학습/시험 나눈 방법, 에너지 기준(E0).
