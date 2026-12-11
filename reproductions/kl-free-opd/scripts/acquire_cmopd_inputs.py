"""Fetch the pinned C-MOPD input files and verify their HF git or LFS digests."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1] / "work/inputs/c-mopd"
PROJECT_WORK = ROOT.parents[1]
HUB = "https://huggingface.co"
PART_SIZE = 128 * 1024 * 1024
MODELS = (
    ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", "official student"),
    ("Keven16/Qwen3-4B-Non-Thinking-RL-Math-Step500", "05d82d02780d4a6f8295b2909dbbd89e8a8b5aaa", "official math teacher"),
    ("Keven16/Qwen3-4B-Non-Thinking-RL-Code-Step300", "a3735900473592c2d33fc27706ff6fda30abda67", "official code teacher"),
    ("pb09204048/Qwen3-4B-IF-RL-Specialist", "7a33e14652da97d1da775c91982a374e383b8dce", "public alternative IF teacher; authors' exact checkpoint unverified"),
)
DATA = (
    (
        "LemonTea03/BinaryOPD-Data",
        "3b77414ca51214ea685792f0b4650b93f7288d53",
        "",
        (
            "README.md",
            "train/math_and_code.parquet",
            "eval/math_eval.parquet",
            "eval/livecodebench_v6.parquet",
            "eval/HumanEval.parquet",
            "eval/MBPP.parquet",
        ),
        "official Appendix F two-teacher dataset",
    ),
    (
        "nvidia/Nemotron-Cascade-2-RL-data",
        "05bbaf03bac608e804efc86c5f8bf99844f2d197",
        "Nemotron-Cascade-2-RL-data",
        ("README.md", "IF-RL/train.jsonl"),
        "raw IF-RL source; exact paper's 10,000-item subset unverified",
    ),
    (
        "allenai/IFBench_test",
        "ed7c12452594b7028b15807b86d3938150b663ae",
        "IFBench_test",
        ("README.md", "data/train-00000-of-00001.parquet", "eval.yaml"),
        "official IFBench benchmark (HF split is named train)",
    ),
)


@dataclass(frozen=True)
class Asset:
    repository: str
    revision: str
    purpose: str
    kind: str
    upstream_path: str
    destination: Path
    size: int
    git_oid: str
    lfs_sha256: str | None

    @property
    def url(self):
        prefix = "datasets/" if self.kind == "data" else ""
        return f"{HUB}/{prefix}{self.repository}/resolve/{self.revision}/{quote(self.upstream_path)}"

    def receipt(self, sha256=None):
        return {
            "repository": self.repository,
            "revision": self.revision,
            "purpose": self.purpose,
            "upstream_path": self.upstream_path,
            "local_path": self.destination.relative_to(ROOT).as_posix(),
            "bytes": self.size,
            "git_oid": self.git_oid,
            "lfs_sha256": self.lfs_sha256,
            "verified_sha256": sha256,
        }


def curl(*args):
    return subprocess.check_output(
        [
            "curl", "--http1.1", "--fail", "--silent", "--show-error", "--location",
            "--retry", "4", "--retry-all-errors", "--connect-timeout", "15",
            "--max-time", "200", *map(str, args),
        ]
    )


def tree(kind, repository, revision):
    namespace = "datasets" if kind == "data" else "models"
    url = f"{HUB}/api/{namespace}/{repository}/tree/{revision}?recursive=true&expand=false"
    return {row["path"]: row for row in json.loads(curl(url)) if row["type"] == "file"}


def make_assets(kind, repository, revision, destination, files, purpose):
    listing = tree(kind, repository, revision)
    if not files:
        files = [
            name for name in listing
            if not name.startswith(".") and ("/" not in name or name.startswith("training/"))
        ]
    return [
        Asset(
            repository, revision, purpose, kind, name, destination / name,
            listing[name]["size"], listing[name]["oid"], listing[name].get("lfs", {}).get("oid"),
        )
        for name in files
    ]


def verify(path, asset):
    if not path.is_file() or path.stat().st_size != asset.size:
        return None
    sha256 = hashlib.sha256()
    git_blob = hashlib.sha1(f"blob {asset.size}\0".encode()) if not asset.lfs_sha256 else None
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha256.update(block)
            if git_blob is not None:
                git_blob.update(block)
    matched = sha256.hexdigest() == asset.lfs_sha256 if git_blob is None else git_blob.hexdigest() == asset.git_oid
    return sha256.hexdigest() if matched else None


def transfer_part(url, start, end, part):
    if part.is_file() and part.stat().st_size == end + 1 - start:
        return part
    temporary = part.with_suffix(".pending")
    status = curl(
        "--range", f"{start}-{end}", "--output", temporary, "--write-out", "%{http_code}",
        f"{url}?kl_free_range={start}-{end}",
    )
    if status != b"206" or temporary.stat().st_size != end + 1 - start:
        raise RuntimeError(f"Invalid range {start}-{end}: HTTP {status.decode()}")
    temporary.replace(part)
    return part


def acquire(asset, part_pool):
    target = asset.destination
    target.parent.mkdir(parents=True, exist_ok=True)
    if digest := verify(target, asset):
        return asset, digest
    temporary = target.with_suffix(target.suffix + ".partial")
    if asset.kind == "data" and asset.repository == DATA[0][0]:
        cached = PROJECT_WORK / "inputs/data" / asset.upstream_path
        if digest := verify(cached, asset):
            shutil.copyfile(cached, temporary)
            temporary.replace(target)
            print(f"Reused {target.relative_to(ROOT)}", flush=True)
            return asset, digest
    parts = None
    if asset.size > PART_SIZE:
        parts = ROOT / ".parts" / target.relative_to(ROOT)
        parts.mkdir(parents=True, exist_ok=True)
        futures = [
            part_pool.submit(transfer_part, asset.url, start, min(asset.size, start + PART_SIZE) - 1, parts / str(start))
            for start in range(0, asset.size, PART_SIZE)
        ]
        with temporary.open("wb") as destination:
            for future in futures:
                with future.result().open("rb") as source:
                    shutil.copyfileobj(source, destination, 8 * 1024 * 1024)
    else:
        curl("--output", temporary, asset.url)
    digest = verify(temporary, asset)
    if digest is None:
        if parts:
            # An equal-length corrupt range could otherwise survive every resumed run.
            shutil.rmtree(parts)
        temporary.unlink()
        raise RuntimeError(f"Checksum mismatch for {temporary}; expected {asset.lfs_sha256 or asset.git_oid}")
    temporary.replace(target)
    if parts:
        shutil.rmtree(parts)
    return asset, digest


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("data", repo, ref, ROOT / "data" / dest, files, purpose)
        for repo, ref, dest, files, purpose in DATA
    ] + [
        ("model", repo, ref, ROOT / "models" / repo.split("/")[-1], None, purpose)
        for repo, ref, purpose in MODELS
    ]
    with ThreadPoolExecutor(max_workers=len(specs)) as metadata_pool:
        assets = [asset for listing in metadata_pool.map(lambda spec: make_assets(*spec), specs) for asset in listing]
    receipts = {asset.destination: asset.receipt() for asset in assets}
    manifest = ROOT / "manifest.json"
    save_json(manifest, list(receipts.values()))
    print(f"Downloading {len(assets)} files ({sum(asset.size for asset in assets) / 1e9:.1f} GB)", flush=True)
    small = [asset for asset in assets if asset.size <= PART_SIZE]
    large = [asset for asset in assets if asset.size > PART_SIZE]
    failures = []
    with ThreadPoolExecutor(max_workers=24) as part_pool, ThreadPoolExecutor(max_workers=10) as file_pool:
        fetch = partial(acquire, part_pool=part_pool)
        for group in (small, large):
            futures = {file_pool.submit(fetch, asset): asset for asset in group}
            for job in as_completed(futures):
                try:
                    asset, digest = job.result()
                except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
                    failed = futures[job].destination.relative_to(ROOT)
                    print(f"FAILED {failed}: {type(error).__name__}", flush=True)
                    failures.append(failed)
                    continue
                receipts[asset.destination] = asset.receipt(digest)
                save_json(manifest, list(receipts.values()))
                print(f"Verified {asset.destination.relative_to(ROOT)} ({asset.size:,} bytes)", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} files failed; re-run to resume completed ranges")
    print("All files verified", flush=True)


if __name__ == "__main__":
    main()
