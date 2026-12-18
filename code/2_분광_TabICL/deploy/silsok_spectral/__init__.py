"""SILSOK 분광(AS7265x 18채널) 소재 분류 모델의 배포용 추론 모듈.

    from silsok_spectral import SpectralPredictor
    p = SpectralPredictor('tabicl_robust', device='cpu')
    out = p.predict(raw, input_kind='raw', wavelengths=p.wavelengths, dark=dark, white=white)

연구 저장소(silsok 패키지)에 의존하지 않는다. 필요한 것은 이 폴더 옆의 models/, reference/, checkpoints/ 뿐이다.
"""
from .constants import (CHIPS, INPUT_KINDS, MAJOR3_CLASSES, MAJOR3_OF_MINOR5, MINOR5_CLASSES, WAVELENGTHS)
from .errors import SpectralInputError, SpectralPackageError
from .predictor import SpectralPredictor, list_models, package_info

__version__ = '1.0.0'
__all__ = ['SpectralPredictor', 'SpectralInputError', 'SpectralPackageError', 'list_models', 'package_info', 'WAVELENGTHS', 'CHIPS',
           'INPUT_KINDS', 'MAJOR3_CLASSES', 'MINOR5_CLASSES', 'MAJOR3_OF_MINOR5', '__version__']
