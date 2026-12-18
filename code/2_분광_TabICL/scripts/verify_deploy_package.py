"""배포 패키지 검증: ZIP을 연구 폴더 밖에 풀고, 새 가상환경에 설치해, 풀린 패키지만으로 실행한다.

  1) ZIP 무결성 + 풀린 파일의 MANIFEST 해시 대조
  2) env/install_linux.sh cpu 로 새 가상환경 설치(연구 환경과 별개) → pip freeze를 잠금 파일로 보존
  3) 새 환경·CPU에서 tests/selftest.py (HF_HUB_OFFLINE=1, 빈 HF_HOME, 연구 저장소를 경로에 넣지 않음)
  4) 연구 환경·GPU에서 같은 selftest
  5) 기존 평가 코드와의 대조: 풀린 패키지의 전처리 + TabICLBackend로 Outer Fold 0을 다시 적합해 저장된 OOF와 견준다
  6) 모델별 자원·시간 측정(tests/benchmark.py): CPU(새 환경), GPU(연구 환경)
  7) 연구 데이터가 바뀌지 않았는지: 파생 데이터·Fold·기존 결과의 해시를 실행 전후에 견준다
산출물: reports/deploy_v1/verification/
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_common as pc                                           # noqa: E402

REP = pc.ROOT / 'reports' / 'deploy_v1'
OUT = REP / 'verification'
NAME = 'SILSOK_SPECTRAL_DEPLOY'


def research_hashes() -> dict:
    """연구 데이터의 지문: 파생 데이터, Fold, 설정, 기존 결과 폴더(deploy_v1 제외)의 파일 해시."""
    h = {}
    for base in ('data/derived', 'splits', 'configs'):
        for p in sorted((pc.ROOT / base).rglob('*')):
            if p.is_file():
                h[p.relative_to(pc.ROOT).as_posix()] = pc.sha256(p)
    for p in sorted((pc.ROOT / 'reports').rglob('*')):
        if p.is_file() and 'deploy_v1' not in p.parts and p.suffix in ('.csv', '.json', '.npz'):
            h[p.relative_to(pc.ROOT).as_posix()] = pc.sha256(p)
    return h


def run(cmd, env=None, cwd=None, log: Path | None = None, timeout=3600) -> tuple[int, str]:
    r = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    text = r.stdout + r.stderr
    if log:
        log.write_text(text, encoding='utf-8')
    return r.returncode, text


def clean_env(extra: dict | None = None, hf_home: Path | None = None) -> dict:
    """연구 저장소를 가리키는 변수 없이 실행한다."""
    env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'HF_HOME', 'TORCH_HOME', 'TABPFN_MODEL_CACHE_DIR')}
    env['HF_HUB_OFFLINE'] = '1'
    if hf_home:
        hf_home.mkdir(parents=True, exist_ok=True)
        env['HF_HOME'] = str(hf_home)
    env.pop('OMP_NUM_THREADS', None); env.pop('OPENBLAS_NUM_THREADS', None); env.pop('MKL_NUM_THREADS', None)
    env.update(extra or {})
    return env


def fold_equivalence(pkg: Path, device: str) -> list[dict]:
    """풀린 패키지의 코드로 Outer Fold 0의 학습 행만 써서 다시 적합 → 저장된 Outer OOF(연구 코드)와 견준다."""
    sys.path.insert(0, str(pkg))
    import silsok_spectral as dep
    from silsok_spectral import predictor as dp, preprocess as pre
    assert Path(dep.__file__).resolve().is_relative_to(pkg.resolve()), '풀린 패키지가 아니라 저장소의 모듈이 불러와졌다'
    from silsok import phase2
    reg = dp.package_info(pkg)
    ref = dp._load_reference(pkg, ['fabric'])
    common = np.asarray(reg['common_white_minus_dark'])
    rows = []
    for t in ('major3', 'minor5'):
        ctx = phase2.Context(t)
        assert ref['sample_id'] == list(ctx.data.sample_id)
        train, test = ctx.outer[0]
        y = np.array([dep.constants.TARGETS[t].index(v) for v in ref[f'label_{t}']])
        assert (y == ctx.y).all()
        for mid, m in reg['models'].items():
            base, tr = pre.parse_feature(m['feature'])
            B = ref['refl'] if base == 'refl_batch' else pre.to_common(ref['refl'], ref['wmd'], common)
            X = pre.transform(B, tr)
            stored = np.load(REP / 'cache' / f'{mid}__{t}__cv.npz')['P_outer'][test]
            if m['backend'] == 'tabicl':
                art = json.loads((pkg / 'models' / mid / 'fabric' / t / 'artifact.json').read_text(encoding='utf-8'))
                be = dp.TabICLBackend(art['backend_params'], pkg / reg['tabicl']['checkpoint'], device, len(dep.constants.TARGETS[t])).fit(X[train], y[train])
                P = be.predict_proba(X[test])
                rows.append({'model_id': mid, 'target': t, 'check': 'Outer Fold 0 재적합(배포 코드) 대 저장된 OOF(연구 코드)', 'n': int(len(test)),
                             'max_abs_diff': float(np.abs(P - stored).max()), 'prediction_agreement': float((P.argmax(1) == stored.argmax(1)).mean())})
            else:
                # LightGBM은 저장된 Booster를 쓰므로 Fold를 다시 적합하지 않는다. 특징 계산이 연구 코드와 같은지만 본다
                from silsok import features as ft
                Xr = ft.FeatureBuilder(m['feature']).fit(ctx.src).transform(ctx.src)
                rows.append({'model_id': mid, 'target': t, 'check': '배포 전처리 특징 대 연구 코드 특징(원단 1,678행)', 'n': int(len(X)),
                             'max_abs_diff': float(np.abs(X - Xr).max()), 'prediction_agreement': None})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', type=Path, required=True, help='연구 폴더 밖의 작업 폴더')
    ap.add_argument('--venv-python', type=Path, default=None, help='이미 검증한 설치 환경의 python. 주면 설치를 다시 하지 않는다')
    ap.add_argument('--tag', default='', help='산출물 하위 폴더 이름')
    ap.add_argument('--gpu', default='cuda:0')
    ap.add_argument('--cpu-models', nargs='*', default=None, help='CPU 자체 점검을 이 모델로 줄인다(기본: 전부). 줄였으면 보고서에 적힌다')
    ap.add_argument('--skip-benchmark', action='store_true', help='자원·시간 측정을 건너뛴다. 보고서에 적힌다')
    args = ap.parse_args()
    assert pc.ROOT not in args.work.resolve().parents and args.work.resolve() != pc.ROOT, '작업 폴더는 연구 폴더 밖이어야 한다'
    global OUT
    if args.tag:
        OUT = OUT / args.tag
    OUT.mkdir(parents=True, exist_ok=True)
    report = {'started': time.strftime('%Y-%m-%d %H:%M:%S %Z'), 'work_dir_is_outside_research_dir': True}
    before = research_hashes()
    z = pc.DEST / f'{NAME}.zip'
    report['zip'] = {'path': f'~/silsok-transfer/{z.name}', 'bytes': z.stat().st_size, 'sha256': pc.sha256(z),
                     'sha256_file_matches': (pc.DEST / f'{z.name}.sha256').read_text().split()[0] == pc.sha256(z)}
    ex = pc.verify_extracted(z, args.work / 'extract')
    pkg = Path(ex.pop('extracted_to'))
    report['extract'] = ex
    venv_py = pkg / '.venv' / 'bin' / 'python'
    if args.venv_python is not None:
        venv_py = args.venv_python
        report['install_note'] = '설치 스크립트는 앞선 실행에서 검증했다. 그때 만든 가상환경을 다시 쓴다'
        report['install_script_sha256'] = pc.sha256(pkg / 'env' / 'install_linux.sh')
    else:
        code, text = run(['bash', pkg / 'env' / 'install_linux.sh', 'cpu'], env={**clean_env(), 'PYTHON': str(pc.ROOT / '.env' / 'bin' / 'python'),
                                                                               'PIP_CACHE_DIR': str(pc.ROOT / '.pip-cache')}, log=OUT / 'install_linux_cpu.log')
        report['install_linux_cpu'] = {'exit_code': code}
        if code != 0:
            (OUT / 'verification_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
            raise SystemExit('설치 실패: ' + text[-800:])
    _, freeze = run([venv_py, '-m', 'pip', 'freeze'])
    (OUT / 'requirements-lock-cpu-linux.txt').write_text('# env/install_linux.sh cpu 로 만든 검증 환경의 pip freeze (Linux x86_64, Python 3.12)\n' + freeze, encoding='utf-8')
    # 3) 새 환경·CPU
    env = clean_env(hf_home=args.work / 'empty_hf_home')
    cpu_scope = (['--models', *args.cpu_models] if args.cpu_models else [])
    code, text = run([venv_py, pkg / 'tests' / 'selftest.py', '--device', 'cpu', '--json', OUT / 'selftest_cpu_fresh_venv.json', *cpu_scope], env=env,
                     cwd=args.work, log=OUT / 'selftest_cpu_fresh_venv.log', timeout=7200)
    report['selftest_cpu_fresh_venv'] = {'exit_code': code, 'summary': text.strip().splitlines()[-1] if text.strip() else '',
                                         'models': args.cpu_models or 'all'}
    # 4) 연구 환경·GPU (풀린 패키지의 코드)
    code, text = run([sys.executable, pkg / 'tests' / 'selftest.py', '--device', args.gpu, '--json', OUT / 'selftest_gpu_research_env.json'],
                     env=clean_env(hf_home=args.work / 'empty_hf_home'), cwd=args.work, log=OUT / 'selftest_gpu_research_env.log')
    report['selftest_gpu_research_env'] = {'exit_code': code, 'summary': text.strip().splitlines()[-1] if text.strip() else ''}
    # 예제 실행과 예제 출력
    code, text = run([venv_py, pkg / 'examples' / 'run_example.py', '--device', 'cpu', '--out', OUT / 'example_output.json'], env=env, cwd=args.work,
                     log=OUT / 'run_example_cpu.log')
    report['run_example_cpu'] = {'exit_code': code}
    code, text = run([venv_py, '-m', 'silsok_spectral', 'list'], env=env, cwd=pkg)
    report['cli_list'] = {'exit_code': code}
    # 5) 기존 평가 코드와의 대조
    eq = fold_equivalence(pkg, args.gpu)
    report['fold_equivalence'] = eq
    # 6) 자원·시간
    bench = []
    models = list(json.loads((pkg / 'models' / 'registry.json').read_text(encoding='utf-8'))['models'])
    report['benchmark_skipped'] = bool(args.skip_benchmark)
    for mid in ([] if args.skip_benchmark else models):
        for py, dev, tag in ((venv_py, 'cpu', 'fresh_venv'), (sys.executable, args.gpu, 'research_env')):
            if dev != 'cpu' and mid.startswith('lightgbm'):
                continue
            code, text = run([py, pkg / 'tests' / 'benchmark.py', '--model', mid, '--device', dev], env=env, cwd=args.work)
            line = [ln for ln in text.splitlines() if ln.startswith('{')]
            bench.append({**json.loads(line[-1]), 'environment': tag} if code == 0 and line else {'model_id': mid, 'device': dev, 'error': text[-300:]})
    report['benchmark'] = bench
    # 7) 연구 데이터 훼손 여부
    after = research_hashes()
    changed = sorted(k for k in before if after.get(k) != before[k])
    added = sorted(set(after) - set(before))
    report['research_data_unchanged'] = {'n_files_checked': len(before), 'changed': changed, 'added': added, 'ok': not changed}
    report['ok'] = bool(report['zip']['sha256_file_matches'] and ex['ok'] and report['selftest_cpu_fresh_venv']['exit_code'] == 0
                        and report['selftest_gpu_research_env']['exit_code'] == 0 and report['run_example_cpu']['exit_code'] == 0 and not changed)
    report['finished'] = time.strftime('%Y-%m-%d %H:%M:%S %Z')
    (OUT / 'verification_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('benchmark',)}, ensure_ascii=False, indent=1)[:3000])
    for b in bench:
        print(b)


if __name__ == '__main__':
    main()
