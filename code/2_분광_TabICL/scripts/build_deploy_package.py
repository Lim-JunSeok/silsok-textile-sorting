"""C. 실제 분광 모델 추론용 패키지: ~/silsok-transfer/SILSOK_SPECTRAL_DEPLOY.zip

조립: deploy/(추론 모듈·설치 스크립트·예제·자체 점검) + reports/deploy_v1/package_artifacts/(모델·설정)
      + 학습 참조 데이터 + 공통 White 기준 + TabICL 공개 체크포인트 + 연구 코드가 낸 기준 확률(tests/expected) + 라이선스.
실행 순서: build_deploy_artifacts.py → 이 스크립트 → verify_deploy_package.py
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_common as pc                                           # noqa: E402

from silsok import config, external, phase2                           # noqa: E402
from silsok.experiment import git_commit                              # noqa: E402

NAME = 'SILSOK_SPECTRAL_DEPLOY'
SRC = pc.ROOT / 'deploy'
REP = config.REPORTS_DIR / 'deploy_v1'


def expected(stage: Path, reg: dict) -> None:
    """점검 입력(의류 70 + 재측정 10 + 원단 MASTER별 1행 52)과 연구 코드가 낸 보정 전 확률."""
    ctx = phase2.Context('major3')
    cal = pd.read_csv(REP / 'calibration_batches.csv')
    dark = cal.pivot(index='batch_no', columns='wavelength', values='dark_raw')[list(config.WAVELENGTHS)]
    white = cal.pivot(index='batch_no', columns='wavelength', values='white_raw')[list(config.WAVELENGTHS)]
    probe = np.load(REP / 'cache' / 'tabicl_batch_white__fabric__major3__full.npz', allow_pickle=True)['probe_rows']
    batch = np.r_[ctx.gar['calibration_batch_no'].to_numpy().astype(int), ctx.rep['calibration_batch_no'].to_numpy().astype(int), ctx.data.batch[probe]]
    raw = np.vstack([ctx.gar_src.raw, ctx.rep_src.raw, ctx.src.raw[probe]])
    refl = np.vstack([ctx.gar_src.refl, ctx.rep_src.refl, ctx.src.refl[probe]])
    ids = np.r_[ctx.gar['sample_id'].to_numpy().astype(str), np.char.add(ctx.rep['sample_id'].to_numpy().astype(str), '@remeasured'),
                ctx.data.sample_id[probe].astype(str)]
    kind = np.r_[['garment'] * len(ctx.gar), ['remeasured_fabric'] * len(ctx.rep), ['fabric_train_row'] * len(probe)]
    D, W = dark.loc[batch].to_numpy(float), white.loc[batch].to_numpy(float)
    assert np.abs((raw - D) / (W - D) * 100 - refl).max() < 1e-9          # Raw·Dark·White로 저장된 반사율이 다시 나온다
    out = stage / 'tests' / 'expected'
    out.mkdir(parents=True)
    np.savez_compressed(out / 'probe_inputs.npz', raw=raw, refl=refl, dark=D, white=W, sample_id=ids, kind=kind, calibration_batch_no=batch)
    P = {}
    for mid in reg['models']:
        for scope in reg['train_scopes']:
            for t in ('major3', 'minor5'):
                f = np.load(REP / 'cache' / f'{mid}__{scope}__{t}__full.npz', allow_pickle=True)
                p = np.vstack([f['P_gar'], f['P_rep'], f['P_probe']]).astype(float)
                P[f'{mid}__{scope}__{t}'] = p / p.sum(axis=1, keepdims=True)
    np.savez_compressed(out / 'expected_probabilities.npz', **P)
    tol = json.loads((SRC / 'tests' / 'tolerance.json').read_text(encoding='utf-8'))
    (out / 'expected_meta.json').write_text(json.dumps({
        'what': '연구 코드(silsok.features.FeatureBuilder + silsok.phase2.fit_model, GPU)로 전체 데이터에 적합한 모델의 보정 전 확률',
        'rows': {'garment': int(len(ctx.gar)), 'remeasured_fabric': int(len(ctx.rep)), 'fabric_train_row': int(len(probe))},
        'note': '일치 여부만 본다. 원단 점검 행은 학습 행이고 의류·재측정은 탐색적 자료다. 성능 지표로 쓰지 않는다',
        'tolerance_abs': tol['tolerance_abs'], 'min_prediction_agreement': tol['min_prediction_agreement'], 'tolerance_basis': tol['basis'], 'research_device': 'cuda', 'git_commit': git_commit()},
        ensure_ascii=False, indent=1), encoding='utf-8')
    # 예제 입력: 시험용 의류 3벌의 조각 2개씩(5차 Calibration)
    ex = stage / 'examples'
    pick = [i for g in ('G3', 'G7', 'G12') for i in np.flatnonzero(ctx.gar['group_id'].to_numpy() == g)[:2]]
    eid = ctx.gar['sample_id'].to_numpy()[pick]
    pd.DataFrame(ctx.gar_src.raw[pick], columns=[f'raw_{w}' for w in config.WAVELENGTHS]).assign(sample_id=eid)[
        ['sample_id'] + [f'raw_{w}' for w in config.WAVELENGTHS]].to_csv(ex / 'example_raw.csv', index=False)
    pd.DataFrame(ctx.gar_src.refl[pick], columns=[f'refl_{w}' for w in config.WAVELENGTHS]).assign(sample_id=eid)[
        ['sample_id'] + [f'refl_{w}' for w in config.WAVELENGTHS]].to_csv(ex / 'example_reflectance_batch.csv', index=False)
    pd.DataFrame({'wavelength': config.WAVELENGTHS, 'dark_raw': dark.loc[5].to_numpy(), 'white_raw': white.loc[5].to_numpy()}).to_csv(
        ex / 'example_calibration.csv', index=False)


def licenses(stage: Path, reg: dict) -> None:
    out = stage / 'LICENSES'
    out.mkdir()
    (out / 'TabICL_LICENSE.txt').write_text(md.metadata('tabicl').get('License') or '', encoding='utf-8')
    lgb = md.metadata('lightgbm')
    (out / 'THIRD_PARTY_NOTICES.md').write_text(f"""# 제3자 구성 요소

| 구성 요소 | 버전 | 라이선스 | 이 패키지에 들어 있는 것 | 출처 |
|---|---|---|---|---|
| TabICL 코드 | {md.version('tabicl')} | BSD-3-Clause (패키지 메타데이터, `TabICL_LICENSE.txt`) | 없음(pip로 설치) | https://github.com/soda-inria/tabicl |
| TabICL 사전학습 체크포인트 `{Path(reg['tabicl']['checkpoint']).name}` | 2026-02-12판 | 모델 카드의 표기 `license: bsd-3-clause` | **파일 그대로 포함** (`checkpoints/`) | https://huggingface.co/jingang/TabICL |
| LightGBM | {md.version('lightgbm')} | {lgb.get('License-Expression') or lgb.get('License') or 'MIT'} | 없음(pip로 설치). 이 패키지의 `model.txt`는 우리 데이터로 학습한 결과물이다 | https://github.com/microsoft/LightGBM |
| PyTorch, NumPy, SciPy, scikit-learn | `env/requirements-*.txt` | 각 프로젝트의 라이선스(BSD 계열) | 없음(pip로 설치) | PyPI |

- 체크포인트의 SHA-256은 `{reg['tabicl']['checkpoint_sha256']}`이고, 2026-12-11에 Hugging Face 파일 페이지에 표시된 SHA256과 같았다.
- 확인한 범위: 모델 카드의 라이선스 표기와 패키지 메타데이터의 라이선스 본문. 모델 카드 본문과 GitHub README에서 체크포인트 재배포나 상업적 이용을 따로 제한하는 문장은 찾지 못했다. 저장소의 LICENSE 파일이 체크포인트까지 다루는지는 별도로 확인하지 않았다. 법률 검토가 아니다.
- BSD-3-Clause 조건에 따라 재배포할 때 `TabICL_LICENSE.txt`(저작권 표시와 조건)를 함께 둔다.
- 학습 참조 데이터(`reference/train_reference.csv`)와 예제 입력은 SILSOK 프로젝트의 자체 측정 데이터다. 프로젝트 밖으로 내보낼 때는 팀의 결정을 따른다.
""", encoding='utf-8')


def md_table(df: pd.DataFrame) -> str:
    head = '| ' + ' | '.join(df.columns) + ' |\n|' + '|'.join('---' for _ in df.columns) + '|\n'
    return head + ''.join('| ' + ' | '.join(str(v) for v in r) + ' |\n' for r in df.itertuples(index=False))


def model_card(stage: Path, reg: dict) -> None:
    m = pd.read_csv(REP / 'DEPLOY_CV_METRICS.csv')
    f3 = lambda v: '-' if pd.isna(v) else f'{v:.3f}'                    # noqa: E731
    name = {'major3': '대분류', 'minor5': '소분류'}
    perf = pd.DataFrame({'모델': m['model_id'], '목표': m['target'].map(name), 'Accuracy': m['accuracy'].map(f3),
                         'Macro Precision': m['macro_precision'].map(f3), 'Macro Recall': m['macro_recall'].map(f3),
                         'Macro F1': m['macro_f1'].map(f3), 'Macro F1 95% 구간': [f'{a:.3f}~{b:.3f}' for a, b in zip(m['macro_f1_ci_low'], m['macro_f1_ci_high'])],
                         '최저 클래스 Recall': [f'{v:.3f} ({c})' for v, c in zip(m['worst_class_recall'], m['worst_class'])]})
    rec = []
    for t, classes in config.TARGETS.items():
        sub = m[m['target'] == t]
        rec.append(f'**{name[t]}**\n\n' + md_table(pd.DataFrame({'모델': sub['model_id'], **{c: sub[f'recall_{c}'].map(f3) for c in classes}})))
    cal = pd.DataFrame({'모델': m['model_id'], '목표': m['target'].map(name), 'Temperature(배포)': m['temperature_deployed'].map(f3),
                        'ECE 전': m['ece_before'].map(f3), 'ECE 후': m['ece_after'].map(f3), 'NLL 전': m['nll_before'].map(f3), 'NLL 후': m['nll_after'].map(f3),
                        'Brier 전': m['brier_before'].map(f3), 'Brier 후': m['brier_after'].map(f3)})
    cj = json.loads((REP / 'calibration.json').read_text(encoding='utf-8'))
    ab = pd.DataFrame({'모델': m['model_id'], '목표': m['target'].map(name),
                       'acc95 임계값(배포)': [f"{cj[f'{a}/{b}']['thresholds']['acc95']['threshold']:.3f}" for a, b in zip(m['model_id'], m['target'])],
                       'acc95 Coverage': m['acc95_coverage'].map(f3), 'acc95 판정 정확도': m['acc95_selective_accuracy'].map(f3),
                       'acc95 걸러진 오답': m['acc95_errors_caught'].map(f3),
                       'cov80 임계값(배포)': [f"{cj[f'{a}/{b}']['thresholds']['cov80']['threshold']:.3f}" for a, b in zip(m['model_id'], m['target'])],
                       'cov80 Coverage': m['cov80_coverage'].map(f3), 'cov80 판정 정확도': m['cov80_selective_accuracy'].map(f3)})
    ext = pd.DataFrame({'모델': m['model_id'], '목표': m['target'].map(name),
                        '재측정 10건 정답(Fold 모델)': m['remeasured_correct_of_10_fold_models'],
                        '의류 14벌 정답(원단만 학습)': m['garments_all14_correct__fabric'].astype(int),
                        '시험용 8벌 정답(원단만 학습)': m['garments_test8_correct__fabric'], '시험용 8벌 정답(원단 + 의류 6벌)': m['garments_test8_correct__fabric_garment6']})
    a0 = json.loads((stage / 'models' / 'tabicl_robust' / 'fabric' / 'major3' / 'artifact.json').read_text(encoding='utf-8'))
    a1 = json.loads((stage / 'models' / 'lightgbm_batch_diff' / 'fabric' / 'major3' / 'artifact.json').read_text(encoding='utf-8'))
    (stage / 'docs' / 'MODEL_CARD.md').write_text(f"""# 모델 카드 (패키지 {reg['package_version']}, E-039)

수치는 모두 **원단 1,678개(52 MASTER)의 Outer 5-Fold 교차검증**(MASTER 단위 분할, 공통 Fold)에서 Fold 모델이 낸 값이다. 배포 모델은 같은 설정으로 전체 데이터에 다시 적합한 것이고, 그 모델 자체의 독립 평가는 없다. 구간은 MASTER 단위 부트스트랩(1,000회)이다. 표의 원본은 `DEPLOY_CV_METRICS.csv`, Confusion Matrix는 `DEPLOY_CV_CONFUSION.csv`다.

## 1. 교차검증 성능

{md_table(perf)}
### 클래스별 Recall

{chr(10).join(rec)}
- 소재와 Calibration 배치가 겹쳐 있어 이 점수를 "소재 분류 성능"으로 읽을 수 없다. 배치별 White 모델의 점수에는 배치 효과가 섞여 있다.
- `lightgbm_common_white`는 고정 설정에서 대분류 0.552, 소분류 0.492로 낮다. Phase 1의 경량 추천(0.719 / 0.607)은 Fold마다 전처리와 하이퍼파라미터를 고른 Nested CV의 값이라 한 가지 설정으로 배포할 수 없었다. CPU만 쓸 때는 `lightgbm_batch_diff`나 CPU의 TabICL을 권한다.

## 2. 기존 성능 비교와 배포 설정의 차이

| 모델 | 기존 비교표의 값 (대분류 / 소분류) | 배포 설정의 교차검증 | 차이의 이유 |
|---|---|---|---|
| `tabicl_batch_white` | Phase 2 기준 "기존 최고 TabICL" 0.883 / 0.859 | 같은 설정, 같은 값 | 없음. Phase 1 문서의 0.917 / 0.876은 Fold마다 전처리를 고른 Nested CV 값이다(배포 설정은 전처리 고정) |
| `tabicl_common_white` | Phase 1 공통 White Nested CV 0.854 / 0.756 | 0.795 / 0.782 | 배포는 반사율 그대로(변환 없음) 고정. Phase 1은 Fold마다 SNV·L2·MSC 등에서 골랐다 |
| `tabicl_robust` | 견고 후보 1: 0.847 / 0.773 | 같은 설정, 같은 값 | 없음 |
| `lightgbm_batch_diff` | 견고 후보 2: 0.820 / 0.745 | 같은 설정, 같은 값 | 없음 |
| `lightgbm_common_white` | Phase 1 경량 추천 Nested CV 0.719 / 0.607 | 0.552 / 0.492 | 배포는 기본 하이퍼파라미터·변환 없음 고정. Phase 1은 Fold마다 고른 값 |

공통: 배포 모델은 Outer Fold 모델 다섯 개가 아니라 전체 데이터(원단 1,678개, 또는 원단 + 의류 30조각) 모델 하나다. 확률 보정과 판정 보류가 추가됐다(예측 클래스는 그대로).

- TabICL 설정: `{json.dumps(a0['backend_params'], ensure_ascii=False)}`
- LightGBM 설정: `{json.dumps(a1['backend_params'], ensure_ascii=False)}`
- 라이브러리 버전: `{json.dumps(reg['library_versions'], ensure_ascii=False)}`

## 3. 확률 보정 (Temperature Scaling)

"전·후"는 엄밀한 평가다. Outer Fold k의 Temperature를 그 Fold 학습 영역의 Inner OOF로만 적합해 Outer k의 평가 행에 적용했다. 배포용 Temperature는 Outer OOF 전체로 적합한 값이다.

{md_table(cal)}
## 4. 판정 보류

Coverage와 판정 정확도는 엄밀한 평가다(임계값을 Inner OOF로 정해 Outer 평가 행에 적용). 배포 임계값은 Outer OOF 전체로 정했다.

{md_table(ab)}
- 임계값은 원단 교차검증 안의 값이다. 실제 의류로 옮겨 가지 않았다(E-025).

## 5. 재측정과 의류 (탐색적, 독립 평가 아님)

{md_table(ext)}
- 의류는 한 벌의 조각 5개 확률을 평균해 판정했다. 14벌은 이미 여러 실험에서 관찰됐고, 시험용 8벌로 모델이나 설정을 고르지 않았다. 독립 최종 테스트가 아니다.
- 재측정 10건은 같은 원단을 5차 Calibration에서 다시 잰 것이다(MASTER 5개). 그 MASTER가 학습에 없던 Fold 모델의 예측이다. E-033에서 보정 적합에 쓰여 독립 평가가 아니다.
- 의류 라벨은 사용자 확인값(L2)이다. G1~G10은 소재만 확인됐고 혼용률은 확인되지 않았다.

## 6. 학습 데이터 범위

| train_scope | 학습 행 | 내용 |
|---|---|---|
| `fabric` | 1,678 | 기존 원단 전체(52 MASTER, Calibration 1~4차) |
| `fabric_garment6` | 1,708 | 원단 + 추가 학습용 의류 6벌(G1, G2, G6, G9, G11, G13) 30조각(5차 Calibration) |

시험용 의류 8벌(G3, G4, G5, G7, G8, G10, G12, G14)과 재측정 10건은 어느 버전의 학습에도 없다.
""", encoding='utf-8')


def verification_doc(stage: Path) -> None:
    """검증 실행 결과가 있으면 문서와 잠금 목록을 넣는다(두 번째 조립부터)."""
    v = REP / 'verification' / 'pass1' / 'verification_report.json'
    if not v.exists():
        (stage / 'docs' / 'VERIFICATION.md').write_text('# 검증 결과\n\n아직 검증 실행 전의 조립본이다.\n', encoding='utf-8')
        return
    r = json.loads(v.read_text(encoding='utf-8'))
    shutil.copyfile(REP / 'verification' / 'pass1' / 'requirements-lock-cpu-linux.txt', stage / 'env' / 'requirements-lock-cpu-linux.txt')
    if (REP / 'verification' / 'pass1' / 'example_output.json').exists():
        shutil.copyfile(REP / 'verification' / 'pass1' / 'example_output.json', stage / 'examples' / 'example_output.json')
    # 자원·시간 표: pass1의 최대 RAM은 부모 프로세스 값이 물려온 잘못된 값이라, 고친 benchmark.py로 다시 잰 값을 쓴다
    rb = sorted((REP / 'verification' / 'benchmark_remeasured').glob('*.json'))
    b = pd.DataFrame([json.loads(f.read_text(encoding='utf-8')) for f in rb]) if rb else pd.DataFrame(r['benchmark'])
    bt = pd.DataFrame({'모델': b['model_id'], '장치': b['device'], '로딩(초)': b['load_seconds'], '시료 1개(초)': b['single_sample_seconds_median'],
                       '시료 100개(초)': b['batch100_seconds_median'], '최대 RAM(MB)': b['peak_rss_mb'].astype(int),
                       'GPU 메모리 최대(MB)': ['-' if pd.isna(x) else int(x) for x in b['gpu_peak_allocated_mb']]})
    eq = pd.DataFrame(r['fold_equivalence'])
    et = pd.DataFrame({'모델': eq['model_id'], '목표': eq['target'], '대조': eq['check'], '행 수': eq['n'], '최대 절대 차': eq['max_abs_diff'].map(lambda x: f'{x:.2e}'),
                       '예측 일치율': ['-' if pd.isna(x) else f'{x:.3f}' for x in eq['prediction_agreement']]})
    st = {}
    for tag in ('selftest_cpu_fresh_venv', 'selftest_gpu_research_env'):
        j = json.loads((REP / 'verification' / 'pass1' / f'{tag}.json').read_text(encoding='utf-8'))
        diffs = [float(c['detail'].split('최대 절대 차 ')[1].split(',')[0]) for c in j['checks'] if c['check'].startswith('연구 코드 기준 확률과 일치')]
        agree = [float(c['detail'].split('예측 일치율 ')[1]) for c in j['checks'] if c['check'].startswith('연구 코드 기준 확률과 일치')]
        st[tag] = {'n': j['n_checks'], 'failed': j['n_failed'], 'max_diff': max(diffs), 'min_agree': min(agree), 'tol': j['tolerance_abs']}
    c, g = st['selftest_cpu_fresh_venv'], st['selftest_gpu_research_env']
    tolj = json.loads((SRC / 'tests' / 'tolerance.json').read_text(encoding='utf-8'))
    TOL_CPU, AGREE_CPU = tolj['tolerance_abs']['cpu'], tolj['min_prediction_agreement']['cpu']
    dg = REP / 'verification' / 'precision_diagnostic.json'
    if dg.exists():
        d = json.loads(dg.read_text(encoding='utf-8'))['results']
        AMP_NOTE = (f"모델 2종에서 확인: 기준 확률 대비 CPU {min(x['cpu_fp32_vs_expected'] for x in d):.4f}~{max(x['cpu_fp32_vs_expected'] for x in d):.4f}, "
                    f"혼합 정밀도를 끈 GPU {min(x['gpu_fp32_vs_expected'] for x in d):.4f}~{max(x['gpu_fp32_vs_expected'] for x in d):.4f}, "
                    f"CPU와 혼합 정밀도를 끈 GPU 사이의 차이는 최대 {max(x['cpu_fp32_vs_gpu_fp32'] for x in d):.1e}, 배포 설정 그대로의 GPU는 차이 0")
    else:
        AMP_NOTE = '진단 파일 없음'
    (stage / 'docs' / 'VERIFICATION.md').write_text(f"""# 실행 검증 결과

검증 실행: {r['started']} ~ {r['finished']}. ZIP을 연구 폴더 밖의 다른 경로에 풀고, 풀린 파일만으로 실행했다. 스크립트는 연구 저장소의 `scripts/verify_deploy_package.py`다.
이 문서의 수치는 문서를 넣기 직전의 조립본(pass1)으로 잰 것이다(4절의 자원·시간 표만 그 뒤에 다시 쟀다). 그 뒤 바뀐 것은 이 문서, 잠금 목록, 예제 출력, 허용 오차 값, 자체 점검의 예측 일치율 기준, `tests/benchmark.py`의 메모리 측정 방식, README의 문구다. 모델 파일, 참조 데이터, 추론 코드(`silsok_spectral/`)는 바뀌지 않았다. 최종 ZIP은 다시 풀어 전체 점검을 돌렸고 그 결과는 연구 저장소 `reports/deploy_v1/verification/pass2/`의 `verification_report.json`에 있다(이 문서보다 나중에 만들어져 여기에는 들어 있지 않다).

## 1. 점검 결과

| 항목 | 결과 |
|---|---|
| ZIP 무결성, `.sha256` 일치 | {'통과' if r['zip']['sha256_file_matches'] else '실패'} |
| 풀린 파일 {r['extract']['n_files']}개의 MANIFEST 해시 대조 | {'통과' if r['extract']['ok'] else '실패'} (없는 파일 {len(r['extract']['missing'])}, 해시 다름 {len(r['extract']['hash_mismatch'])}) |
| `env/install_linux.sh cpu`로 새 가상환경 설치 | {'통과' if r.get('install_linux_cpu', {}).get('exit_code', 0) == 0 else '실패'} |
| 새 환경·CPU 자체 점검(`tests/selftest.py`) | {c['n'] - c['failed']}/{c['n']} 통과. 통과하지 못한 {c['failed']}개는 모두 TabICL의 "연구 코드 기준 확률과 일치" 항목이다(아래 2절) |
| GPU 자체 점검(연구 환경의 라이브러리, 풀린 패키지의 코드) | {g['n'] - g['failed']}/{g['n']} 통과 |
| 예제 실행(`examples/run_example.py`), 명령줄 `list` | {'통과' if r['run_example_cpu']['exit_code'] == 0 and r['cli_list']['exit_code'] == 0 else '실패'} |
| 오프라인 실행(`HF_HUB_OFFLINE=1`, 빈 Hugging Face 캐시) | 통과(위 점검이 모두 이 조건에서 돌았다) |
| 실행 전후 연구 데이터 {r['research_data_unchanged']['n_files_checked']}개 파일의 해시 | {'변화 없음' if r['research_data_unchanged']['ok'] else '바뀜'} |

자체 점검은 모델 5종 × 학습 범위 2종마다 23개 항목을 본다: 모델·전처리 로딩, 단일·Batch 예측, 대분류·소분류 출력, 확률 합, JSON 변환, 연구 코드 기준 확률과의 일치, 입력 종류 세 가지의 일치, 파장 순서, 잘못된 입력 9가지, CSV 입력, 판정 보류 설정. 여기에 패키지 파일 점검(MANIFEST, 체크포인트 해시, 절대 경로 없음)이 더해진다.

## 2. 저장 전후·환경 간 예측 일치

기준은 연구 코드(GPU)로 전체 데이터에 적합한 모델이 점검 입력 132행(의류 70, 재측정 10, 원단 학습 행 52)에 낸 보정 전 확률이다.

| 환경 | 최대 절대 차(모든 모델) | 예측 클래스 일치율(최저) | 허용 오차 |
|---|---|---|---|
| GPU(연구 환경과 같은 장치) | {g['max_diff']:.2e} | {g['min_agree']:.3f} | {g['tol']:.0e} |
| CPU(새 가상환경) | {c['max_diff']:.2e} | {c['min_agree']:.3f} | {c['tol']:.0e} |

- LightGBM은 저장한 Booster를 다시 읽어 낸 확률이 저장 전과 같다(차이 0).
- 이 검증 실행의 CPU 허용 오차는 측정 전에 둔 잠정값({c['tol']:.0e})이었고, TabICL 3종 × 학습 범위 2종 × 목표 2종 = 12개 항목이 이를 넘었다(최대 {c['max_diff']:.2e}). LightGBM과 그 밖의 기능 항목은 모두 통과했다.
- 원인은 계산 정밀도다. TabICL은 GPU에서 자동 혼합 정밀도(float16)를 쓰고 CPU에서는 float32로 계산한다. GPU에서 혼합 정밀도를 끄고 같은 입력을 넣으면 기준 확률과의 차이가 CPU에서 잰 값과 같게 나온다({AMP_NOTE}).
- 이 실측을 근거로 최종 패키지의 CPU 허용 오차를 {TOL_CPU}(예측 클래스 일치율 {AGREE_CPU} 이상)로 정했다. 차이를 없앤 것이 아니라 있는 그대로 허용 범위로 적은 것이다. 교차검증 성능, 확률 보정 온도, 판정 보류 임계값은 모두 GPU(혼합 정밀도) 확률로 잰 값이고, CPU 확률로 다시 재지 않았다.
- 다른 CPU·GPU·라이브러리 버전에서는 차이가 더 클 수 있다.

## 3. 기존 평가 코드와 배포 코드의 대조

풀린 패키지의 전처리와 TabICL 뒷단으로 Outer Fold 0의 학습 행만 써서 다시 적합하고, 연구 코드가 저장한 Fold 0의 OOF 확률과 견줬다(GPU). LightGBM은 저장된 Booster를 쓰므로 특징 계산이 연구 코드와 같은지를 봤다.

{md_table(et)}
## 4. 자원과 시간 (실측)

한 번의 `predict`는 대분류와 소분류 모델을 둘 다 돌린다. CPU는 새 가상환경(4코어 8스레드 워크스테이션), GPU는 RTX 2080 8GB다. 한 번 잰 값이고 기기에 따라 달라진다. 최대 RAM은 프로세스의 최대 상주 메모리(VmHWM)이고, GPU 메모리는 로딩부터 포함한 최대 할당량이다.

{md_table(bt)}
- TabICL은 호출마다 학습 데이터 1,678행을 함께 처리하므로 시료 수와 거의 무관하게 고정 비용이 든다. 여러 시료는 한 번에 넘기는 것이 낫다.
- LightGBM 전용 환경에는 torch가 필요 없다.

## 5. 검증하지 못한 것

- Windows, macOS에서의 설치와 실행. `env/install_windows.bat`은 실행해 보지 못했다.
- `env/install_linux.sh gpu`와 `lightgbm-only`로 만든 새 환경(GPU 점검은 연구 환경의 같은 버전 라이브러리로 했다).
- Python 3.12 이외의 버전, 다른 CPU 아키텍처, 다른 GPU.
- 네트워크를 물리적으로 끊은 상태에서의 실행(환경 변수로 Hugging Face 접속을 막고 빈 캐시로 돌린 것까지 확인했다).
- 새 센서로 잰 값에 대한 성능. 장비가 해체돼 새 측정이 없다.
""", encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-zip', action='store_true')
    args = ap.parse_args()
    stage = pc.fresh_dir(pc.DIST / NAME)
    for sub in ('silsok_spectral', 'env', 'examples', 'tests', 'docs'):
        if (SRC / sub).exists():
            shutil.copytree(SRC / sub, stage / sub, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'tolerance.json'))
    shutil.copyfile(SRC / 'README.md', stage / 'README.md')
    shutil.copytree(REP / 'package_artifacts' / 'models', stage / 'models')
    reg = json.loads((stage / 'models' / 'registry.json').read_text(encoding='utf-8'))
    (stage / 'reference').mkdir()
    for f in ('train_reference.csv', 'common_white_reference.csv', 'calibration_batches.csv'):
        shutil.copyfile(REP / f, stage / 'reference' / f)
    (stage / 'checkpoints').mkdir()
    ckpt = next((pc.ROOT / '.model-cache').rglob(Path(reg['tabicl']['checkpoint']).name))
    shutil.copyfile(ckpt, stage / reg['tabicl']['checkpoint'])
    assert pc.sha256(stage / reg['tabicl']['checkpoint']) == reg['tabicl']['checkpoint_sha256']
    (stage / 'docs').mkdir(exist_ok=True)
    for f in ('DEPLOY_CV_METRICS.csv', 'DEPLOY_CV_CONFUSION.csv', 'DEPLOY_GARMENT_PREDICTIONS.csv'):
        shutil.copyfile(REP / f, stage / 'docs' / f)
    expected(stage, reg)
    licenses(stage, reg)
    model_card(stage, reg)
    verification_doc(stage)
    hits = pc.scan_secrets(stage, absolute_path_check=True)
    if hits:
        raise SystemExit(f'민감정보·절대 경로 검사에 걸림: {hits[:5]}')
    man = pc.write_manifest(stage, NAME, {'package_version': reg['package_version'], 'git_commit': git_commit(),
                                          'required': ['silsok_spectral/predictor.py', 'models/registry.json', reg['tabicl']['checkpoint'],
                                                       'reference/train_reference.csv', 'reference/common_white_reference.csv']})
    print(f'조립: {stage}  파일 {man["n_files"]}개, {man["total_bytes"] / 1e6:.1f} MB')
    if not args.no_zip:
        z = pc.make_zip(stage, NAME)
        external.write_json(REP / 'deploy_zip.json', z)
        print(json.dumps(z, ensure_ascii=False))


if __name__ == '__main__':
    main()
