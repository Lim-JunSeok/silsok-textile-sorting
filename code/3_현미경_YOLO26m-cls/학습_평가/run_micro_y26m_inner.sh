#!/bin/bash
# 2026-12-15 현미경 YOLO26m-cls: Fusion 재계산에 필요한 안쪽 묶음 15개 + 전체 학습(final) — GPU 0
cd /home/piai/silsok; P=~/anaconda3/envs/silsok/bin/python
$P scripts/fusion/micro_cv2.py 0 y26m yolo26m-cls.pt o0_i0 o0_i1 o0_i2 o1_i0 o1_i1 o1_i2 o2_i0 o2_i1 o2_i2 o3_i0 o3_i1 o3_i2 o4_i0 o4_i1 o4_i2 final > runs_micro_cand_y26m_inner.log 2>&1
echo INNER_DONE >> runs_micro_cand_y26m_inner.log
