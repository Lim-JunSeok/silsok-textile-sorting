#!/bin/bash
# 2026-12-15 현미경 후보: GPU 1 = ConvNeXtV2-B 전체 미세 조정 (바깥 5묶음)
cd /home/piai/silsok; P=~/anaconda3/envs/silsok/bin/python
USE_HUB_KERNELS=0 $P scripts/fusion/micro_cv_hf.py 1 cnv2b_ft facebook/convnextv2-base-22k-224 1e-4 o0 o1 o2 o3 o4 > runs_micro_cand_cnv2b_ft.log 2>&1
echo CHAIN1_DONE >> runs_micro_cand_cnv2b_ft.log
