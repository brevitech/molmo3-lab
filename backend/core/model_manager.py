"""Model provisioning, SHA-256 verification, and offline cache management."""

from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from huggingface_hub import snapshot_download

from backend.config import MODEL_CATALOG, MODELS_DIR, ModelProfile


@dataclass
class ModelStatus:
    id: str
    repo_id: str
    backend: str
    display_name: str
    quantization: str
    approx_size_gb: float
    min_ram_gb: int
    local_dir: str
    downloaded: bool
    checksums_present: bool
    checksums_verified: bool | None
    missing_files: list[str]
    disk_usage_mb: float
    downloading: bool
    download_error: str | None


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def parse_checksums(checksum_path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not checksum_path.is_file():
        return mapping
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            digest, rel = parts
            rel = rel.lstrip("*")
            if rel.startswith("./"):
                rel = rel[2:]
            mapping[rel] = digest.lower()
    return mapping


def write_checksums(model_dir: Path, filenames: list[str] | None = None) -> Path:
    """Generate SHA256SUMS.txt for all non-hidden files in model_dir."""
    checksum_path = model_dir / "SHA256SUMS.txt"
    targets = []
    if filenames:
        targets = [model_dir / f for f in filenames if (model_dir / f).is_file()]
    else:
        for p in sorted(model_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(model_dir).as_posix()
            if rel.startswith(".cache/") or p.name.startswith(".") or rel == "SHA256SUMS.txt":
                continue
            targets.append(p)
    lines = [f"{sha256_file(p)}  {p.relative_to(model_dir).as_posix()}" for p in targets]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


class ModelManager:
    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.offline_mode: bool = os.environ.get("MOLMO3_LAB_OFFLINE", "0") == "1"
        self._verified_cache: dict[str, bool | None] = {}
        self._downloading: set[str] = set()
        self._errors: dict[str, str | None] = {}
        self._lock = threading.Lock()

    def get_profile(self, model_id: str) -> ModelProfile:
        if model_id not in MODEL_CATALOG:
            raise KeyError(f"Unknown model profile: {model_id}")
        return MODEL_CATALOG[model_id]

    def model_path(self, model_id: str) -> Path:
        return self.models_dir / self.get_profile(model_id).local_subdir

    def list_statuses(self) -> list[dict]:
        return [asdict(self.get_status(mid)) for mid in MODEL_CATALOG]

    def get_status(self, model_id: str) -> ModelStatus:
        prof = self.get_profile(model_id)
        local_dir = self.model_path(model_id)
        missing = [f for f in prof.required_files if not (local_dir / f).is_file()]
        downloaded = local_dir.is_dir() and not missing

        checksum_file = local_dir / prof.checksum_file
        checksums_present = checksum_file.is_file() or bool(prof.expected_sha256)

        disk_bytes = 0
        if local_dir.is_dir():
            for p in local_dir.rglob("*"):
                if p.is_file() and ".cache/" not in p.as_posix():
                    disk_bytes += p.stat().st_size

        return ModelStatus(
            id=prof.id,
            repo_id=prof.repo_id,
            backend=prof.backend,
            display_name=prof.display_name,
            quantization=prof.quantization,
            approx_size_gb=prof.approx_size_gb,
            min_ram_gb=prof.min_ram_gb,
            local_dir=str(local_dir),
            downloaded=downloaded,
            checksums_present=checksums_present,
            checksums_verified=self._verified_cache.get(model_id),
            missing_files=missing,
            disk_usage_mb=round(disk_bytes / (1024**2), 1),
            downloading=model_id in self._downloading,
            download_error=self._errors.get(model_id),
        )

    def verify_checksums(self, model_id: str) -> dict:
        prof = self.get_profile(model_id)
        local_dir = self.model_path(model_id)
        checksum_file = local_dir / prof.checksum_file
        expected = parse_checksums(checksum_file) if checksum_file.is_file() else dict(prof.expected_sha256)
        if not expected:
            self._verified_cache[model_id] = None
            return {
                "model_id": model_id,
                "status": "no_checksum_file",
                "verified": False,
                "details": [],
            }

        details = []
        all_ok = True
        for rel, want in expected.items():
            target = local_dir / rel
            if not target.is_file():
                all_ok = False
                details.append({"file": rel, "ok": False, "reason": "missing"})
                continue
            got = sha256_file(target)
            ok = got == want
            if not ok:
                all_ok = False
            details.append({"file": rel, "ok": ok, "expected": want, "actual": got})

        self._verified_cache[model_id] = all_ok
        return {
            "model_id": model_id,
            "status": "verified" if all_ok else "mismatch",
            "verified": all_ok,
            "details": details,
        }

    def provision(
        self,
        model_id: str,
        allow_patterns: list[str] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ) -> ModelStatus:
        if self.offline_mode:
            status = self.get_status(model_id)
            if status.downloaded:
                return status
            raise RuntimeError(
                f"Offline mode is enabled and '{model_id}' is not provisioned locally at {status.local_dir}."
            )

        prof = self.get_profile(model_id)
        local_dir = self.model_path(model_id)
        local_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if model_id in self._downloading:
                raise RuntimeError(f"Download already in progress for '{model_id}'.")
            self._downloading.add(model_id)
            self._errors[model_id] = None

        try:
            if progress_cb:
                progress_cb(f"Provisioning {prof.repo_id} into {local_dir}...")
            # Disable Xet CAS to avoid transient CAS reconstruction failures on some networks.
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            snapshot_download(
                repo_id=prof.repo_id,
                local_dir=str(local_dir),
                allow_patterns=allow_patterns,
                max_workers=2,
            )
            if (local_dir / prof.checksum_file).is_file() or prof.expected_sha256:
                if progress_cb:
                    progress_cb("Verifying SHA-256 checksums...")
                res = self.verify_checksums(model_id)
                if not res["verified"]:
                    raise RuntimeError(f"Checksum verification failed for {model_id}: {res['details']}")
            return self.get_status(model_id)
        except Exception as exc:
            self._errors[model_id] = str(exc)
            raise
        finally:
            with self._lock:
                self._downloading.discard(model_id)
