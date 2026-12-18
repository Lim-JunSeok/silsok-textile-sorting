"""기존 후보 16종에 없는 고전 판별 모델(E-022). `silsok.models.MODELS`(16종 등록부)는 건드리지 않는다.

추가 근거
  LDA  분광 판별의 표준 기준선이다. 클래스 공통 공분산을 가정한 선형 경계이고 닫힌 해라 학습·추론이 가장 가볍다(MCU에도 올릴 수 있다).
       18채널은 서로 상관이 높아 공분산 추정이 불안정하므로 수축(shrinkage)을 탐색한다. 로지스틱 회귀·PLS-DA와 같은 선형 계열이지만
       추정 방식(생성 모델)이 달라, 선형 계열 안의 차이가 모델 탓인지 데이터 탓인지 가늠하는 데 쓴다.
  QDA  클래스마다 공분산이 다르다고 본다. "평균 스펙트럼이 아니라 분산 구조(색 다양성 등)가 소재를 가르는가"를 보는 대조군이다.
       그룹 수가 적은 클래스(면·폴리 MASTER 5개)에서는 공분산이 제품 몇 개의 특성일 수 있어 과적합 위험이 크다.

두 모델 모두 사전학습 가중치가 없고 scikit-learn만 쓴다. 숨은 스케일러는 넣지 않는다(D-026과 같은 규칙).
"""
from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

from . import preprocessing as pp
from .models import ModelSpec


def _lda(p, seed, device):
    return LinearDiscriminantAnalysis(solver='lsqr', shrinkage=p.get('shrinkage', 'auto'))


def _qda(p, seed, device):
    return QuadraticDiscriminantAnalysis(reg_param=p.get('reg_param', 0.1))


EXTRA_MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec('lda', 'LDA (shrinkage)', _lda, {'shrinkage': 'auto'},
              lambda t: {'shrinkage': t.suggest_float('shrinkage', 1e-4, 1.0, log=True)},
              signals=pp.SIGNALS_SCALED, n_trials=20),
    ModelSpec('qda', 'QDA (regularized)', _qda, {'reg_param': 0.1},
              lambda t: {'reg_param': t.suggest_float('reg_param', 1e-4, 1.0, log=True)},
              signals=pp.SIGNALS_SCALED, n_trials=20),
]}
