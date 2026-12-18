from __future__ import annotations


class SpectralInputError(ValueError):
    """입력 형식이 틀렸을 때. code는 기계가 읽는 짧은 이름, message는 사람이 읽는 설명이다."""

    def __init__(self, code: str, message: str):
        super().__init__(f'[{code}] {message}')
        self.code, self.message = code, message

    def to_dict(self) -> dict:
        return {'code': self.code, 'message': self.message}


class SpectralPackageError(RuntimeError):
    """패키지 구성 파일(모델, 체크포인트, 참조 데이터)이 없거나 해시가 다를 때."""

    def __init__(self, code: str, message: str):
        super().__init__(f'[{code}] {message}')
        self.code, self.message = code, message

    def to_dict(self) -> dict:
        return {'code': self.code, 'message': self.message}
