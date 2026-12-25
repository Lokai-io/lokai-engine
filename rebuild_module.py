"""Rebuild one Linux module from an extracted source in a new directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib

MODULE = "lokai_model_qwen36_module"
WORKSPACE = f"""[workspace]
resolver = "2"
members = ["native/{MODULE}"]
default-members = ["native/{MODULE}"]
"""


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _extract(root: Path, work: Path) -> Path:
    inventory = root / "ENGINE_SOURCE.json"
    if inventory.is_symlink():
        raise ValueError("indirect source inventory")
    meta = json.loads(inventory.read_bytes())
    if meta.get("schema") != "lokai.engine-source.v1" or meta.get("scope") != "source_only":
        raise ValueError("use the extracted engine source")
    work.mkdir()
    source = work / "source"
    for row in meta["files"]:
        name = row["path"]
        path = root / name
        if (not name or "\\" in name or Path(name).is_absolute() or ".." in Path(name).parts
                or Path(name).as_posix() != name or path.resolve() != path):
            raise ValueError("invalid source path")
        data = path.read_bytes()
        if len(data) != row["bytes"] or _hash(data) != row["sha256"]:
            raise ValueError(f"changed source file: {name}")
        if name.startswith(("native/", "projects/")) or name == ".cargo/config.toml":
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as handle:
                handle.write(data)
    (source / "Cargo.toml").write_bytes(WORKSPACE.encode())
    shutil.copyfile(source / "native" / MODULE / "Cargo.lock", source / "Cargo.lock")
    return source


def _verify_lock(source: Path):
    """Cargo includes local crates' dev-only edges in a workspace lock."""
    before = tomllib.loads((source / "native" / MODULE / "Cargo.lock").read_text(encoding="utf-8"))
    after = tomllib.loads((source / "Cargo.lock").read_text(encoding="utf-8"))
    local = {p["name"] for p in before["package"] if "source" not in p}
    for pkg in before["package"]:
        if "source" in pkg:
            continue
        name = pkg["name"]
        manifest = source / "native" / name / "Cargo.toml"
        dev = tomllib.loads(manifest.read_text(encoding="utf-8")).get("dev-dependencies", {})
        edges = {k for k, v in dev.items() if k in local and isinstance(v, dict)
                 and v.get("path") == f"../{k}"}
        if edges:
            pkg["dependencies"] = sorted(edges.union(pkg.get("dependencies", [])))
    if before != after:
        raise ValueError("unexpected workspace dependency changes")


def rebuild(root: Path, work: Path):
    work = work.parent.resolve() / work.name
    source = _extract(root.resolve(), work)
    target = work / "target"
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_INCREMENTAL="0",
               CARGO_PROFILE_RELEASE_STRIP="symbols")
    # Cargo hashes path dependencies differently outside a workspace. The
    # workspace fixes crate identities; these flags fix paths in diagnostics.
    paths = [(source, "/lokai/engine"), (Path.home(), "/lokai/build"), (target, "/lokai/target")]
    if source.is_relative_to(Path.home()):
        paths[0], paths[1] = paths[1], paths[0]
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
        f"--remap-path-prefix={path}={label}" for path, label in paths
    )
    subprocess.run(["cargo", "metadata", "--offline", "--format-version", "1"],
                   cwd=source, env=env, check=True, stdout=subprocess.DEVNULL)
    _verify_lock(source)
    subprocess.run(["cargo", "build", "--locked", "--offline", "--release", "--lib",
                    "--manifest-path", f"native/{MODULE}/Cargo.toml"], cwd=source, env=env, check=True)
    artifact = target / "release" / f"lib{MODULE}.so"
    data = artifact.read_bytes()
    if any(os.fsencode(p) in data for p, _ in paths):
        raise ValueError("module still contains a local build path")
    return {
        "artifact": str(artifact.relative_to(work)), "bytes": len(data), "sha256": _hash(data),
        "workspace_lock_sha256": _hash((source / "Cargo.lock").read_bytes()),
        "inventory_sha256": _hash((root / "ENGINE_SOURCE.json").read_bytes()),
        "rustc": subprocess.check_output(["rustc", "-Vv"], cwd=source, env=env, text=True).strip(),
        "cargo": subprocess.check_output(["cargo", "-V"], cwd=source, env=env, text=True).strip(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="new build folder; the parent must already exist")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("this recipe targets Linux")
    print(json.dumps(rebuild(Path(__file__).resolve().parent, args.work.absolute()), indent=2))
