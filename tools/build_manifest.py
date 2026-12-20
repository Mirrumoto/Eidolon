"""Resolve data/manifest.src.json into data/manifest.json with pinned revisions, sizes and SHA256 hashes.

Run once per release: python tools/build_manifest.py
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
UA = {"User-Agent": "pipeline-installer-manifest-tool"}


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def resolve_hf_file(spec: dict) -> dict:
    repo = spec["repo"]
    sha = get_json(f"https://huggingface.co/api/models/{repo}")["sha"]
    tree = get_json(f"https://huggingface.co/api/models/{repo}/tree/{sha}?recursive=true")
    files = {t["path"]: t for t in tree if t["type"] == "file"}

    path = spec.get("path")
    if path is None:
        matches = [p for p in files if spec["match"] in p and p.endswith(".gguf")]
        if len(matches) != 1:
            raise SystemExit(f"{repo}: expected exactly one match for {spec['match']!r}, got {matches}")
        path = matches[0]
    entry = files.get(path)
    if entry is None:
        raise SystemExit(f"{repo}: file not found: {path}")
    lfs = entry.get("lfs")
    if not lfs:
        raise SystemExit(f"{repo}/{path}: not an LFS file, cannot read sha256")

    name = spec.get("dest_name") or Path(path).name
    return {
        "repo": repo,
        "revision": sha,
        "path": path,
        "url": f"https://huggingface.co/{repo}/resolve/{sha}/{path}",
        "size": entry["size"],
        "sha256": lfs["oid"],
        "dest": f"{spec['dest']}/{name}",
        "license": spec.get("license", ""),
    }


def resolve_github_asset(spec: dict) -> dict:
    rel = get_json(f"https://api.github.com/repos/{spec['repo']}/releases/tags/{spec['tag']}")
    for a in rel["assets"]:
        if a["name"] == spec["asset"]:
            digest = a.get("digest") or ""
            return {
                "tag": spec["tag"],
                "url": a["browser_download_url"],
                "size": a["size"],
                "sha256": digest.split(":", 1)[1] if digest.startswith("sha256:") else "",
            }
    raise SystemExit(f"{spec['repo']}@{spec['tag']}: asset {spec['asset']} not found")


def main() -> int:
    src = json.loads((DATA / "manifest.src.json").read_text(encoding="utf-8"))
    out = dict(src)

    out["files"] = {}
    for fid, spec in src["files"].items():
        print(f"resolving {fid} ...", flush=True)
        out["files"][fid] = resolve_hf_file(spec)

    out["uv"] = resolve_github_asset(src["uv"])
    out["llama_cpp"] = resolve_github_asset(src["llama_cpp"])
    commit = src["comfyui"]["commit"]
    out["comfyui"] = {
        **src["comfyui"],
        "url": f"https://github.com/comfyanonymous/ComfyUI/archive/{commit}.zip",
    }

    (DATA / "manifest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    total = sum(f["size"] for f in out["files"].values()) / 1e9
    print(f"wrote manifest.json ({len(out['files'])} files, {total:.1f} GB if everything were selected)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
