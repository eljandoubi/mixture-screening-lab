"""Download a file from a pinned URL and check its sha256."""

import hashlib
import os
import shutil
import urllib.request
import uuid
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Return the hex sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_file(
    url: str, dest: Path, sha256: str, opener=urllib.request.urlopen
) -> Path:
    """Fetch url to dest unless dest already has the expected hash."""
    dest = Path(dest)
    if dest.exists() and sha256_file(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{os.getpid()}-{uuid.uuid4().hex}.part")
    try:
        with opener(url, timeout=60) as response, part.open("xb") as handle:
            shutil.copyfileobj(response, handle)
        found = sha256_file(part)
        if found != sha256:
            raise ValueError(
                f"{dest.name}: sha256 {found} differs from the pinned {sha256}"
            )
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest
