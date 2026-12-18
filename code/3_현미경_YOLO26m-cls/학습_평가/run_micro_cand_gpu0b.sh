#!/bin/bash
# 2026-12-15 현미경 후보: GPU 0 = YOLO26s-cls → YOLO26m-cls 가 끝난 뒤 DINOv2-B 전체 미세 조정 (바깥 5묶음)
cd /home/piai/silsok; P=~/anaconda3/envs/silsok/bin/python
until grep -q CHAIN0_DONE runs_micro_cand_y26m.log 2>/dev/null; do sleep 60; done
USE_HUB_KERNELS=0 $P scripts/fusion/micro_cv_hf.py 0 dinov2b_ft facebook/dinov2-base 2e-5 o0 o1 o2 o3 o4 > runs_micro_cand_dinov2b_ft.log 2>&1
echo CHAIN2_DONE >> runs_micro_cand_dinov2b_ft.log
