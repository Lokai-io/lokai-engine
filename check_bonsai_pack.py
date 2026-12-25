"""Offline byte comparison with the original Bonsai Q1 developer benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

MODEL = "prism_bonsai_27b_q1_0_g128"
METADATA = ("model_config.json", "tensor_map.json", "tokenizer.json", "mlf_provenance.json")
# Compare MLF files independently of conversion paths and timestamps.
MEASURED_PAYLOAD = "7430c4ff78bee59caed0ca3ea85920b9d9250322815ade64c132ada2de688745"
MEASURED_METADATA = "5d4ee50c18a5e8c6af913792b13069ae856a2cc484c858ae0ac8e42282b68f53"


def _file_sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular file: {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def compare_pack(root):
    """Use the same two manifests as the installed Bonsai module binding."""
    if not root.is_dir():
        raise ValueError("Choose the installed pack directory, not the ZIP or GGUF.")
    for path in root.iterdir():
        if path.is_symlink() or path.is_dir():
            raise ValueError("Expected a flat installation, without subdirectories or links.")
    files = {name: _file_sha(root / name).hex() for name in METADATA}
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    metadata = hashlib.sha256(b"lokai.qwen35.derived_pack_manifest.v1\0" + canonical.encode()).hexdigest()
    digest = hashlib.sha256(b"lokai.mlf_payload_manifest.v1\0")
    shards = sorted(root.glob("*.mlf"), key=lambda p: p.name)
    if not shards:
        raise ValueError("Expected a flat MLF pack with tensor files beside tensor_map.json.")
    total = 0
    for path in shards:
        relative = path.name.encode("utf-8")
        size = path.stat(follow_symlinks=False).st_size
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(size.to_bytes(8, "little"))
        digest.update(_file_sha(path))
        total += size
    payload = digest.hexdigest()
    return {
        "scope": "offline_comparison_only", "benchmark_model": MODEL,
        "tensor_shard_count": len(shards), "tensor_shard_bytes": total,
        "source_artifact_sha256": payload, "pack_manifest_sha256": metadata,
        "weights_match": payload == MEASURED_PAYLOAD,
        "metadata_match": metadata == MEASURED_METADATA,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="Directory of the verified, installed flat MLF pack.")
    args = parser.parse_args(argv)
    try:
        report = compare_pack(args.pack)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0 if report["weights_match"] and report["metadata_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
