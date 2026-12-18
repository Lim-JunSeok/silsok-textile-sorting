"""시료에서 추정하는 전처리 통계량·보정 계수를 훈련 fold 시료만으로 다시 계산한다 (S7 이후 모델링용).

대상(fit_scope = sample_fit): M3·MR3·Z3의 (구간·상태) 중앙값·MAD, V5·R5의 쌍 오프셋, sigma_repeat.
B1–B4는 빈판 측정만 쓰므로 다시 계산할 필요가 없다. 이 모듈은 라벨을 쓰지 않는다.
"""
from __future__ import annotations

import pandas as pd

from . import aggregate as A, baselines as B, variants as V


def refit_variants(main_runs: pd.DataFrame, rb: pd.DataFrame, pairs: pd.DataFrame, within: pd.DataFrame,
                   es: pd.DataFrame, ref: pd.DataFrame, rep_ids: set, cfg: dict, train_tasks: set,
                   sigma_borrow: float = float("nan")) -> pd.DataFrame:
    """train_tasks 시료만으로 통계량·오프셋을 추정해 모든 run에 적용한 변형 표를 돌려준다."""
    a2 = V.select_a2_runs(main_runs, rep_ids)
    stats = V.fit_state_stats(main_runs, set(a2), cfg, fit_tasks=train_tasks)
    offsets = B.estimate_pair_offsets(pairs, within, es, cfg, fit_tasks=train_tasks, scope="same_epoch")
    return V.compute_variants(main_runs, rb, stats, offsets, ref.set_index("state_id").B3, sigma_borrow)


def refit_repeat_sigma(pv: pd.DataFrame, variant: str, ref: pd.DataFrame, cfg: dict, train_tasks: set) -> dict:
    return A.repeat_sigma(pv, variant, ref.set_index("state_id").level_band.to_dict(),
                          cfg["aggregate"]["repeat_pairs_min"], fit_tasks=train_tasks)
