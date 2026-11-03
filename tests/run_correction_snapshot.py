"""Copy live inputs into a sandbox, apply corrections, verify live hashes unchanged."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import correction_layer as layer


def live_hashes():
    files = [ROOT / "config.json"] + [p for p in (ROOT / "workspace").rglob("*") if p.is_file()]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): layer.sha256(p.read_bytes()) for p in sorted(files)}


def create_or_verify(path, data):
    if path.exists():
        layer.require(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
                      f"sandbox file differs; refusing overwrite: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def main():
    before = live_hashes()
    folder = layer.sandbox_path(layer.SANDBOX_ROOT / "approved-r1-snapshot")
    input_dir = layer.sandbox_path(folder / "input")
    input_dir.mkdir(parents=True, exist_ok=True)
    for name in ("triples.json", "chunks.json"):
        create_or_verify(input_dir / name, (ROOT / "workspace" / "intermediate" / name).read_bytes())
    manifest_path = ROOT / "corrections" / "approved-2026-11-03-r1.json"
    out = folder / "output"
    command = [sys.executable, "-B", str(ROOT / "correction_layer.py"),
               "--input-dir", str(input_dir), "--manifest", str(manifest_path), "--output-dir", str(out)]
    first = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
    outputs_before = {p.name: (layer.sha256(p.read_bytes()), p.stat().st_mtime_ns) for p in out.iterdir()}
    subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8")
    layer.require(outputs_before == {p.name: (layer.sha256(p.read_bytes()), p.stat().st_mtime_ns) for p in out.iterdir()},
                  "idempotence failure: output bytes or timestamps changed")
    raw = json.loads((input_dir / "triples.json").read_bytes())
    manifest = json.loads(manifest_path.read_bytes())
    effective = json.loads((out / "effective_triples.json").read_bytes())
    actions = {rule["signature"]: rule["action"] for rule in manifest["rules"]}
    expected = [t for t in raw if actions.get(layer.triple_signature(t), "keep") == "keep"]
    layer.require(effective == expected, "effective triples differ from approved decisions")
    after = live_hashes()
    layer.require(before == after, "live artifact drift detected during isolated test")
    verification = dict(status="PASS", live_files_checked=len(before), live_sha256_before=before,
                        live_sha256_after=after, idempotent_bytes_and_timestamps=True,
                        counts=json.loads(first.stdout), revision=manifest["revision"],
                        manifest_sha256=layer.sha256(manifest_path.read_bytes()))
    create_or_verify(folder / "verification.json", layer.canonical_bytes(verification) + b"\n")
    print(json.dumps(dict(status="PASS", live_files_checked=len(before), counts=verification["counts"],
                          output=str(out)), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
