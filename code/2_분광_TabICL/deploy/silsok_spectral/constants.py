"""고정 상수. 연구 저장소의 silsok.config와 같은 값이다(배포 검증에서 대조한다)."""
from __future__ import annotations

# AS7265x 18채널. 계측 프로그램의 JSON 배열 순서(파장 오름차순)와 같다. 센서 레지스터 순서(A~L, R~W)가 아니다.
WAVELENGTHS = (410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940)

# 칩 3개가 6채널씩 맡는다(제조사 데이터시트 기준의 일반 지식).
CHIPS = {'AS72651': (610, 680, 730, 760, 810, 860), 'AS72652': (560, 585, 645, 705, 900, 940),
         'AS72653': (410, 435, 460, 485, 510, 535)}
CHIP_ORDER = ('AS72651', 'AS72652', 'AS72653')

# 클래스 순서 = 모델 출력 확률의 열 순서 = Label Encoder(정수 0..K-1의 뜻). 바꾸지 않는다.
MAJOR3_CLASSES = ('natural', 'synthetic', 'blend')
MINOR5_CLASSES = ('cotton', 'polyester', 'nylon', 'cotton_nylon', 'cotton_polyester')
TARGETS = {'major3': MAJOR3_CLASSES, 'minor5': MINOR5_CLASSES}
MAJOR3_OF_MINOR5 = {'cotton': 'natural', 'polyester': 'synthetic', 'nylon': 'synthetic',
                    'cotton_nylon': 'blend', 'cotton_polyester': 'blend'}
DISPLAY = {'natural': 'Cotton', 'synthetic': 'Single Synthetic', 'blend': 'Blend',
           'cotton': 'Cotton 100%', 'polyester': 'Polyester 100%', 'nylon': 'Nylon 100%',
           'cotton_nylon': 'Cotton/Nylon blend', 'cotton_polyester': 'Cotton/Polyester blend'}
DISPLAY_KO = {'natural': '면', 'synthetic': '단일 합성', 'blend': '혼방',
              'cotton': '면 100%', 'polyester': '폴리 100%', 'nylon': '나일론 100%',
              'cotton_nylon': '면·나일론', 'cotton_polyester': '면·폴리'}

# 입력 종류. 자동으로 추정하지 않는다. 호출하는 쪽이 반드시 하나를 지정한다.
#   raw                 센서 Raw 카운트. 같은 Calibration의 Dark, White Raw 카운트가 함께 필요하다.
#   reflectance_batch   그 측정의 White로 이미 보정한 상대 반사율(%) = (Raw − Dark) / (White − Dark) × 100
#   reflectance_common  공통 White 기준(1~4차 평균 White − Dark)으로 보정한 상대 반사율(%)
INPUT_KINDS = ('raw', 'reflectance_batch', 'reflectance_common')
CSV_PREFIX = {'raw': 'raw_', 'reflectance_batch': 'refl_', 'reflectance_common': 'refl_common_'}

FLOOR = 1e-3              # 로그 계열 변환의 하한(연구 코드 silsok.features.FLOOR와 같다)
REFLECTANCE_MAX = 300.0   # 이보다 큰 반사율(%)은 입력 종류가 틀렸다고 보고 그 행을 거부한다(학습 범위 1.07~83.1%)
