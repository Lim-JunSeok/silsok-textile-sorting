"""S7–S8 산출물 해시 목록(outputs/outputs_manifest_s7_s8.json). S0–S6 목록(outputs_manifest.json)은 건드리지 않고,
S0–S6 산출물이 그 목록과 같은지도 함께 확인한다. cache/와 run_meta.json(실행 시각)은 제외."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "outputs"
DIRS = ("s07_confound_controls", "s08_dielectric_only", "report_s7_s8")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


h = {}
for d in DIRS:
    for p in sorted((out / d).rglob("*")):
        if p.is_file() and "cache" not in p.parts and p.name != "run_meta.json":
            h[str(p.relative_to(out))] = sha(p)
dst = out / "outputs_manifest_s7_s8.json"
if dst.exists():
    prev = json.loads(dst.read_text())
    diff = sorted(k for k in set(h) | set(prev) if h.get(k) != prev.get(k))
    print(f"[hash S7–S8] 파일 {len(h)}개, 직전 목록과 다른 파일 {len(diff)}개", diff[:10])
else:
    print(f"[hash S7–S8] 파일 {len(h)}개 (비교 대상 없음)")
dst.write_text(json.dumps(h, indent=1, ensure_ascii=False))
base = json.loads((out / "outputs_manifest.json").read_text())
changed = [k for k, v in base.items() if not (out / k).exists() or sha(out / k) != v]
print(f"[hash S7–S8] S0–S6 산출물 {len(base)}개 중 바뀐 파일 {len(changed)}개", changed[:10])
