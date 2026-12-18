# 👕 저비용 센서 3종 결합 폐의류 자동 선별 시스템 (SILSOK)

(SILSOK: Second-life Sorting of Clothes with Low-cost Sensor Fusion)

> POSCO 청년 AI·Big Data 아카데미 AI PROJECT A4조 · 2026년 12월 · 6인 팀 · 🏆 **우수상**
> **담당: 모델링 전반** (외관 검사·분광·현미경·정전용량 Model 선정, 센서 Fusion·Cascade 판정 설계와 평가)

폐의류를 섬유 원료로 재활용하려면 오염된 옷을 빼고 소재별로 나눠야 합니다. 상용 자동 선별 설비는 수억 원대 근적외선(NIR) 분광 장비에 의존합니다. 이 프로젝트는 **약 147만 원짜리 저비용 센서 3종을 결합해서 소재 선별이 가능한지** 검증했습니다.

> **한 줄 요약:** 분광·현미경·정전용량 센서의 확률을 결합해 단일 센서 최고 86.6% → **93.3%**, 확신이 낮은 8.5%만 사람에게 넘기면 자동 판정분 **96.8%**.

<img src="figs/prototype.png" width="720">

## 동작 방식

<img src="figs/pipeline.png" width="720">

1. **외관 검사 (웹캠)**: YOLO26s Model 3개로 얼룩, 단추, 지퍼·리벳·버클을 탐지합니다. 한 벌당 5장을 찍어 3장 이상 같은 판정이면 확정하고, 오염·부자재 의류는 소재 계측 전에 배출합니다.
2. **소재 계측 (센서 3종)**: 센서마다 독립된 Model이 면·단일 합성·혼방 확률을 냅니다.
   - 분광 AS7265x (18채널): 반사율 변환 + Chip별 Log 정규화 → TabICL
   - USB 현미경: 회색조 Crop 3장 → YOLO26m-cls Fine-tuning (색 대신 짜임·잔털을 보도록)
   - 정전용량 FDC1004: 빈 전극 대비 변화량·변화율 → HistGradientBoosting
3. **Fusion**: 센서별 확률을 Temperature Scaling으로 보정한 뒤 Weighted Late Fusion으로 결합합니다.
4. **Cascade 판정**: 분광+현미경 확신도 ≥ 0.65면 확정, 아니면 정전용량까지 더해 ≥ 0.49면 확정, 그래도 낮으면 작업자 확인으로 넘깁니다.

## 내가 한 일 (모델링)

- **외관 검사**: 웹캠에서 단추가 약 17px로 작게 찍히는 문제를 Multi-scale 학습과 Tile 분할로 해결. YOLO11s/11m/26s/26m을 객체 크기별로 비교해 속도 대비 성능이 좋은 YOLO26s 채택
- **분광**: 표 형태 Data용 Model 16종 비교 → TabICL 채택 (87.1%, 2위 TabPFN v2 대비 +3.9%p)
- **현미경**: YOLO26s-cls, YOLO11s-cls, ConvNeXtV2-B, YOLO26m-cls 비교 → 성능은 비슷하고 크기는 약 1/8인 YOLO26m-cls 채택
- **정전용량**: Model 9종 비교 → 결측값을 자체 처리하는 HistGradientBoosting 채택
- **Fusion·Cascade**: 결합 방식 9종(Stacking 4종, Dempster-Shafer, Majority Vote 등)과 센서 조합 7가지 비교, 소재별 Precision 95% 목표를 만족하는 Threshold 선정
- **평가 설계**: 같은 원단이 학습·평가에 섞이지 않도록 원단 단위 5-Fold Cross Validation을 세 센서에 공통 적용, Bootstrap 신뢰 구간, Negative Control 분석

## 결과

원단 52종·1,678장을 직접 측정했고, 모든 예측은 **학습에 없던 원단**에 대한 결과입니다.

| 구성 | Accuracy | Macro F1 |
|---|---|---|
| 분광 단독 (TabICL) | 86.6% | 0.847 |
| 현미경 단독 (YOLO26m-cls) | 85.5% | 0.828 |
| 정전용량 단독 (HistGradientBoosting) | 71.3% | 0.693 |
| **3센서 Weighted Late Fusion** | **93.3%** | **0.917** |

<img src="figs/sensor_ablation.png" width="600">

**Cascade 판정**: 1차 판정 77.5%, 추가 판정 14.1%, 작업자 확인 8.5%. 자동 판정한 91.5%의 Accuracy는 96.8%이고, 소재별 Precision은 면 96.4%, 단일 합성 97.5%, 혼방 95.4%로 모두 95% 이상입니다. 작업자 확인 8.5%는 세 소재 Precision이 모두 95%를 넘는 첫 지점입니다.

<img src="figs/cascade.png" width="600">

**외관 검사** (공개 Data 기준 Balanced Accuracy): 단추 93.2%, 얼룩 85.7%, 지퍼·리벳·버클 82%

## 한계

- **측정 순서의 영향**: 같은 소재를 몰아서 측정했기 때문에, 센서 값 없이 측정 순서만 넣은 대조 Model(Negative Control)도 높은 점수가 나왔습니다. 그래서 점수는 "원단 단위 Cross Validation 점수"로만 해석해야 하고, 특히 정전용량의 독립적인 기여는 확인하지 못했습니다. 소재를 섞어 무작위 순서로 다시 측정하는 것이 다음 과제입니다.
- **외관 검사**는 직접 라벨링한 사진 없이 공개 Data로 학습·평가했습니다.

## 확장 가능성: 실제 의류

본 평가는 원단 기준이지만, 흰색 실제 의류 14벌(면·폴리·면폴리 혼방)에서 조각을 잘라 보충 실험을 했습니다. 원단으로만 학습한 Model도 실제 의류를 판별할 수 있는 **가능성을 확인**했고, 의류 조각을 학습에 함께 넣자 정답 수가 늘어나 **실제 의류 Data를 쌓을수록 성능을 끌어올릴 수 있음**을 확인했습니다. 실제 선별 라인 규모의 설비와 의류 Dataset 확장이 다음 단계입니다.

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `code/1_웹캠_외관검사/` | 얼룩·단추·부자재 YOLO26s 학습·평가, 판정 기준 선정, 실시간 판정(`판정_실행/main.py`) |
| `code/2_분광_TabICL/` | 분광 반사율 변환·Chip 정규화, 표 형태 Model 16종 비교, TabICL 채택 파이프라인(`configs/deploy_v1.toml`), 실시간 예측 패키지(`deploy/`) |
| `code/3_현미경_YOLO26m-cls/` | 현미경 Data 구성, Model 비교, 실시간 판정 |
| `code/4_정전용량_HistGradientBoosting/` | 계측 구간 분리·기준값 보정·특징 계산, Model 9종 비교(`silsok-fdc-v3/scripts/s08_dielectric_only.py`), Fusion 입력용 재학습(`Fusion_입력용_재학습/diel_oof.py`) |
| `code/5_Fusion_WeightedLateFusion_Cascade/` | Temperature Scaling, Weighted Late Fusion, Cascade, Fusion 방식 비교 |
| `figs/` | README 그림 |
| `reports/` | 최종 보고서, 최종 발표 자료 (PDF) |

Fusion 실행 순서: `prep_streams.py` → `micro_stream.py` → `fusion.py` → `purity.py` → `cascade.py` → `fusion_models.py`

## 포함되지 않은 것

- **Data와 학습된 Model 가중치**: 직접 측정한 센서 Data, 사진, `.pt` 파일은 용량 문제로 제외했습니다.
- 코드 안의 경로(`/home/piai/silsok/...`)는 아카데미 GPU 서버 기준입니다.

## 실행 환경

Python 3, NVIDIA GPU, `ultralytics==8.4.226`, `opencv-python`, `scikit-learn`, `pandas`, `numpy`

분광 환경은 `code/2_분광_TabICL/pyproject.toml`과 `deploy/env/requirements-*.txt`에 있습니다.
