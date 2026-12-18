@echo off
rem 사용: env\install_windows.bat [cpu|gpu|lightgbm-only]      (패키지 루트에서 실행)
rem 패키지 루트에 .venv 가상환경을 만들고 고정 버전을 설치한다. 설치에는 인터넷(PyPI)이 필요하다.
rem 주의: 이 스크립트는 Windows에서 실행해 검증하지 못했다(작성 환경은 Linux). 문제가 생기면 README의 수동 설치 절을 따른다.
setlocal
set MODE=%1
if "%MODE%"=="" set MODE=cpu
set ROOT=%~dp0..
py -3.12 -m venv "%ROOT%\.venv" || python -m venv "%ROOT%\.venv" || exit /b 1
"%ROOT%\.venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
"%ROOT%\.venv\Scripts\python.exe" -m pip install -r "%ROOT%\env\requirements-%MODE%.txt" || exit /b 1
echo 설치 완료. 점검: "%ROOT%\.venv\Scripts\python.exe" "%ROOT%\tests\selftest.py" --device cpu
endlocal
