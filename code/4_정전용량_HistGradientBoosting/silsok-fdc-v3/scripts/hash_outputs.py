"""산출물 해시 목록. 두 번 실행해 같은지(결정성) 비교하는 데 쓴다. run_meta.json(실행 시각)은 제외."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "outputs"
h = {}
for p in sorted(out.rglob("*")):
    if p.is_file() and p.suffix in (".csv", ".json", ".md") and p.name not in ("run_meta.json", "outputs_manifest.json", "outputs_manifest_prev.json"):
        h[str(p.relative_to(out))] = hashlib.sha256(p.read_bytes()).hexdigest()
dst = out / "outputs_manifest.json"
prev = json.loads(dst.read_text()) if dst.exists() else None
if prev is not None:
    (out / "outputs_manifest_prev.json").write_text(json.dumps(prev, indent=1))
    diff = sorted(k for k in set(h) | set(prev) if h.get(k) != prev.get(k))
    print(f"[hash] 파일 {len(h)}개, 직전 실행과 다른 파일 {len(diff)}개", diff[:10])
else:
    print(f"[hash] 파일 {len(h)}개 (비교 대상 없음)")
dst.write_text(json.dumps(h, indent=1))
