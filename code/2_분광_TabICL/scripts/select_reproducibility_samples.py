"""재현성 검증용 기존 원단 10개를 결정적 규칙으로 선정한다.

원본 패키지는 읽기만 한다. 모델 학습과 무관하며 분광 값은 '밝기 대리 지표'로만 쓴다.
규칙(2026-12-10 사용자 합의, docs/DECISION_LOG.md D-007):
  - 소분류별 2개(면, 폴리, 나일론, 면·나일론, 면·폴리), 나일론은 Calibration 배치 2·3에서 1개씩
  - 소분류 안에서 어두운 시료(P10 근처)와 밝은 시료(P90 근처)를 서로 다른 MASTER에서 선택
  - 후보는 대표 Run이 첫 시도이고 재측정 이력이 없는 시료로 제한
밝기 대리 지표 = 대표 Run의 PTFE 상대 반사율(reflectance_raw_mean) VIS 12채널 평균.
이는 실제 색상명이 아니다.

사용: python scripts/select_reproducibility_samples.py --source <패키지 경로> --out-dir reports
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import openpyxl

VIS = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705]
NIR = [730, 760, 810, 860, 900, 940]
DARK_PCT, BRIGHT_PCT = 10.0, 90.0
KST = timezone(timedelta(hours=9))

# (소분류, 배치 순번(시간순 1~4), 목표) — 사용자 지정 구성
SLOTS = [
    ('면 100%', 1, 'dark'), ('면 100%', 1, 'bright'),
    ('폴리 100%', 2, 'dark'), ('폴리 100%', 2, 'bright'),
    # 배치 3의 유일한 연결 시료는 신호가 큰 밝은 쪽, 배치 2(폴리 밝은 시료 있음)는 어두운 쪽
    ('나일론 100%', 2, 'dark'), ('나일론 100%', 3, 'bright'),
    ('면·나일론', 4, 'dark'), ('면·나일론', 4, 'bright'),
    ('면·폴리', 4, 'dark'), ('면·폴리', 4, 'bright'),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def percentile(sorted_vals: list[float], pct: float) -> float:
    """선형 보간 백분위수(numpy 기본과 동일)."""
    k = (len(sorted_vals) - 1) * pct / 100.0
    lo = int(k)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def spearman(x: list[float], y: list[float]) -> float:
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--out-dir', required=True, type=Path)
    args = ap.parse_args()
    src = args.source
    csv_dir = src / 'data/raw/csv'
    xlsx = src / 'data/metadata/SILSOK_MASTER_ID_2.xlsx'

    feats = read_csv(csv_dir / 'task_features.csv')
    progress = {r['task_id']: r for r in read_csv(csv_dir / 'task_progress.csv')}
    requeued = {r['task_id'] for r in read_csv(csv_dir / 'remeasure_queue.csv')}

    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)['COLOR_ID']
    rows = [r for r in ws.iter_rows(values_only=True) if any(v is not None for v in r)]
    col = {h: i for i, h in enumerate(rows[0]) if h is not None}
    excel = {str(r[col['COLOR_ID']]): r for r in rows[1:]}

    # Calibration 배치 순번: 대표 Run 종료 시각 기준 시간순
    first_seen: dict[str, str] = {}
    for r in feats:
        c = r['calibration_id']
        if c not in first_seen or r['ended'] < first_seen[c]:
            first_seen[c] = r['ended']
    batch_no = {c: i + 1 for i, c in enumerate(sorted(first_seen, key=first_seen.get))}

    samples = []
    for r in feats:
        ex = excel[r['sample_id']]
        if str(ex[col['소분류 (5종)']]) != r['fabric'] or str(ex[col['MASTER ID']]) != r['group_id']:
            raise SystemExit(f"Excel/DB 불일치: {r['sample_id']}")
        vis = [float(r[f'reflectance_raw_mean_{w}']) for w in VIS]
        nir = [float(r[f'reflectance_raw_mean_{w}']) for w in NIR]
        prog = progress[r['task_id']]
        samples.append({
            'physical_id': r['physical_id'], 'sample_id': r['sample_id'], 'group_id': r['group_id'],
            'product_name': r['PRODUCT_NAME'], 'fabric': r['fabric'],
            'major3': str(ex[col['학습 라벨 (대분류 3종)']]),
            'calibration_id': r['calibration_id'], 'batch_no': batch_no[r['calibration_id']],
            'representative_run_id': r['representative_run_id'], 'ended_utc': r['ended'],
            'vis_mean': sum(vis) / len(vis), 'nir_mean': sum(nir) / len(nir),
            'excel_L': float(ex[col['밝기 L']]),
            'min_raw_count': min(float(r[f'raw_mean_{w}']) for w in VIS + NIR),
            'snr_unevaluated_channels': sum(r[f'raw_snr_rep_{w}'] == '' for w in VIS + NIR),
            'ordinal': int(prog['ordinal']),
            'eligible': r['attempt'] == '1' and prog['run_count'] == '1' and r['task_id'] not in requeued,
        })

    by_class: dict[str, list[float]] = {}
    for s in samples:
        by_class.setdefault(s['fabric'], []).append(s['vis_mean'])
    for v in by_class.values():
        v.sort()
    for s in samples:
        v = by_class[s['fabric']]
        s['class_percentile'] = 100.0 * sum(x <= s['vis_mean'] for x in v) / len(v)

    chosen: list[dict] = []
    used_masters: dict[str, set] = {}
    slot_targets = []
    for i, (fabric, batch, goal) in enumerate(SLOTS, 1):
        target = percentile(by_class[fabric], DARK_PCT if goal == 'dark' else BRIGHT_PCT)
        slot_targets.append((i, fabric, batch, goal, target))
        cands = [s for s in samples if s['fabric'] == fabric and s['batch_no'] == batch and s['eligible']
                 and s['group_id'] not in used_masters.get(fabric, set())]
        if not cands:
            raise SystemExit(f'후보 없음: {fabric} 배치 {batch}')
        best = min(cands, key=lambda s: (abs(s['vis_mean'] - target), s['ordinal']))
        used_masters.setdefault(fabric, set()).add(best['group_id'])
        chosen.append({'slot': i, 'role': 'primary', 'goal': goal, 'target_vis_mean': target, **best})
    # 예비 후보: 실물을 찾지 못할 때를 위해 같은 조건에서 다른 MASTER의 차순위
    for i, fabric, batch, goal, target in slot_targets:
        cands = [s for s in samples if s['fabric'] == fabric and s['batch_no'] == batch and s['eligible']
                 and s['group_id'] not in used_masters[fabric]]
        if not cands:  # 다른 MASTER가 없으면 같은 MASTER의 다른 색상 허용
            taken = {c['sample_id'] for c in chosen}
            cands = [s for s in samples if s['fabric'] == fabric and s['batch_no'] == batch and s['eligible']
                     and s['sample_id'] not in taken]
        best = min(cands, key=lambda s: (abs(s['vis_mean'] - target), s['ordinal']))
        used_masters[fabric].add(best['group_id'])
        chosen.append({'slot': i, 'role': 'alternate', 'goal': goal, 'target_vis_mean': target, **best})

    chosen.sort(key=lambda c: (c['role'] != 'primary', c['slot']))
    for c in chosen:
        t = datetime.fromisoformat(c['ended_utc']).astimezone(KST)
        c['measured_kst'] = t.strftime('%Y-%m-%d %H:%M')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = ['slot', 'role', 'goal', 'physical_id', 'sample_id', 'group_id', 'product_name', 'fabric', 'major3',
              'batch_no', 'calibration_id', 'vis_mean', 'class_percentile', 'target_vis_mean', 'excel_L',
              'nir_mean', 'min_raw_count', 'snr_unevaluated_channels', 'measured_kst', 'representative_run_id']
    header = {'slot': '순번', 'role': '구분', 'goal': '밝기목표', 'physical_id': '수기번호', 'sample_id': 'COLOR_ID',
              'group_id': 'MASTER_ID', 'product_name': '제품명', 'fabric': '소재(소분류)', 'major3': '대분류',
              'batch_no': '기존배치순번', 'calibration_id': '기존_Calibration_ID',
              'vis_mean': 'VIS평균_상대반사율(%)', 'class_percentile': '소재내_백분위',
              'target_vis_mean': '목표값(%)', 'excel_L': 'Excel_밝기L(사진)', 'nir_mean': 'NIR평균_상대반사율(%)',
              'min_raw_count': '최소_Raw카운트', 'snr_unevaluated_channels': 'SNR미평가_채널수',
              'measured_kst': '기존측정시각(KST)', 'representative_run_id': '기존_대표Run_ID'}
    out_csv = args.out_dir / 'reproducibility_samples_v1.csv'
    with out_csv.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow([header[k] for k in fields])
        for c in chosen:
            w.writerow([f'{c[k]:.2f}' if isinstance(c[k], float) else c[k] for k in fields])

    rho = spearman([s['vis_mean'] for s in samples], [s['excel_L'] for s in samples])
    meta = {
        'rule': {'dark_percentile': DARK_PCT, 'bright_percentile': BRIGHT_PCT,
                 'brightness_proxy': 'mean(reflectance_raw_mean) over VIS 12 channels of representative run',
                 'eligibility': 'representative attempt==1, run_count==1, not in remeasure_queue',
                 'tie_break': 'abs(distance to target), then task ordinal'},
        'inputs_sha256': {p.name: sha256(p) for p in [csv_dir / 'task_features.csv', csv_dir / 'task_progress.csv',
                                                    csv_dir / 'remeasure_queue.csv', xlsx]},
        'batch_order': {c: n for c, n in sorted(batch_no.items(), key=lambda kv: kv[1])},
        'eligible_count': sum(s['eligible'] for s in samples), 'total': len(samples),
        'class_brightness_range': {k: {'min': v[0], 'p10': percentile(v, 10), 'median': percentile(v, 50),
                                       'p90': percentile(v, 90), 'max': v[-1]} for k, v in by_class.items()},
        'spearman_vis_mean_vs_excel_L': rho,
        'selected': [{k: c[k] for k in fields} for c in chosen],
    }
    (args.out_dir / 'reproducibility_samples_v1.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f"eligible {meta['eligible_count']}/{meta['total']}, Spearman(VIS mean, Excel L) = {rho:.3f}")
    for k, v in meta['class_brightness_range'].items():
        print(f"  {k}: min {v['min']:.1f} / P10 {v['p10']:.1f} / med {v['median']:.1f} / P90 {v['p90']:.1f} / max {v['max']:.1f}")
    for c in chosen:
        print(f"{c['slot']:>2} {c['role']:<9} {c['goal']:<6} {c['physical_id']:<6} {c['sample_id']:<13} {c['group_id']:<10} "
              f"{c['fabric']:<8} B{c['batch_no']} {c['calibration_id'][:8]} VIS {c['vis_mean']:5.1f}% "
              f"(P{c['class_percentile']:.0f}) L={c['excel_L']:.0f} minraw={c['min_raw_count']:.0f} "
              f"snr_na={c['snr_unevaluated_channels']} {c['product_name']}")


if __name__ == '__main__':
    main()
