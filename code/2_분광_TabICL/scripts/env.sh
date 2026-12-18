# 사용: source scripts/env.sh
# 프로젝트 환경을 PATH 앞에 두고, 모든 캐시를 저장소 안으로 돌린다(홈 디렉터리·기존 conda 환경에 쓰지 않기 위함).
# conda activate를 쓰지 않으므로 셸 설정(~/.bashrc)이나 base 환경을 건드리지 않는다.
SILSOK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$SILSOK_ROOT/.env/bin:$PATH"
export CONDA_PKGS_DIRS="$SILSOK_ROOT/.conda-pkgs"
export PIP_CACHE_DIR="$SILSOK_ROOT/.pip-cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="$SILSOK_ROOT/.model-cache/huggingface"
export TABPFN_MODEL_CACHE_DIR="$SILSOK_ROOT/.model-cache/tabpfn"
export TORCH_HOME="$SILSOK_ROOT/.model-cache/torch"
export MPLCONFIGDIR="$SILSOK_ROOT/.model-cache/matplotlib"
export SKRUB_DATA_DIRECTORY="$SILSOK_ROOT/.model-cache/skrub_data"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
# 여러 실험을 동시에 돌릴 때 프로세스마다 BLAS/OpenMP가 코어 전부를 잡아 서로 느려지는 것을 막는다(4코어 8스레드).
# 더 쓰려면 실행 전에 값을 직접 지정한다.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
