"""Dataset registry script (Phase 0).

Run by the user on their own PC: downloads each candidate public cytometry dataset listed in
``spike/registry/datasets.yaml``, verifies checksums, inspects a few FCS files and writes
``registry.yaml`` next to the config. A failure never stops the run: it is recorded as
``status: failed`` with the error, and the registry is written even when every dataset fails.

Statuses: ``ok``, ``failed``, ``needs_manual`` (not downloadable by a script: login, R-only
access, click-through), ``skipped_large`` (re-run with ``--include-large``).

Uses ``pathlib`` throughout and no shell commands, so it runs unchanged on Windows.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
import yaml

from quorum_flow.channels import normalize_channels
from quorum_flow.errors import safe_message
from quorum_flow.io.load import load_sample

ZENODO_API = "https://zenodo.org/api/records"
MAX_INSPECTED = 5
_CHUNK = 1 << 20


class DownloadError(Exception):
    """A download failed (network, HTTP status or incomplete body)."""


class ChecksumMismatchError(DownloadError):
    """A downloaded file does not match its expected checksum."""


@dataclass
class FileEntry:
    """One file of a dataset. ``checksum`` is ``"<algo>:<hex>"``; ``verified`` means it matched
    a checksum published by the source (otherwise it is the SHA-256 computed after download)."""

    name: str
    size_bytes: int
    checksum: str | None = None
    verified: bool = False


@dataclass
class DatasetRecord:
    """Registry entry: source metadata from ``datasets.yaml`` plus what inspection found."""

    id: str = ""
    name: str = ""
    source: str = ""
    landing_url: str | None = None
    license: str | None = None
    label_format: str | None = None
    labelers: str | None = None
    sample_count: str | None = None
    large: bool = False
    status: str = "ok"
    error: str | None = None
    instructions: str | None = None
    files: list[FileEntry] = field(default_factory=list)
    fcs_versions: list[str] = field(default_factory=list)
    n_channels: int | None = None
    markers: list[str] = field(default_factory=list)
    event_counts: dict[str, int] = field(default_factory=dict)
    inspect_errors: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- download


def _hash_file(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _checks(expected_sha256: str | None, expected_md5: str | None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if expected_sha256:
        out.append(("sha256", expected_sha256.lower()))
    if expected_md5:
        out.append(("md5", expected_md5.lower()))
    return out


def _matches(path: Path, checks: list[tuple[str, str]]) -> bool:
    return all(_hash_file(path, algo) == want for algo, want in checks)


@contextmanager
def _client_or(client: httpx.Client | None) -> Iterator[httpx.Client]:
    if client is not None:
        yield client
        return
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as own:
        yield own


def _range_total(header: str | None) -> int | None:
    """Total size from ``Content-Range: bytes */N`` or ``bytes a-b/N``."""
    if not header or "/" not in header:
        return None
    total = header.rsplit("/", 1)[1].strip()
    return int(total) if total.isdigit() else None


def _range_start(header: str | None) -> int | None:
    """First byte from ``Content-Range: bytes a-b/N``."""
    if not header or not header.startswith("bytes "):
        return None
    first = header[len("bytes ") :].split("-", 1)[0].strip()
    return int(first) if first.isdigit() else None


def download(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    *,
    expected_md5: str | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Download ``url`` to ``dest``, resuming a ``<dest>.part`` file with an HTTP Range request.

    The body is written to ``<dest>.part`` and renamed on success. ``expected_sha256`` and/or
    ``expected_md5`` are verified before the rename; a mismatch deletes the file and raises
    :class:`ChecksumMismatchError`. An existing ``dest`` is kept if it matches (or no checksum
    was given). Network, status and truncation problems raise :class:`DownloadError`; the
    ``.part`` file is kept so the next call resumes.
    """
    checks = _checks(expected_sha256, expected_md5)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if _matches(dest, checks):
            return dest
        dest.unlink()
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Accept-Encoding": "identity"}  # byte offsets must match the stored bytes
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        with _client_or(client) as http, http.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416 and offset:
                if _range_total(resp.headers.get("Content-Range")) != offset:
                    part.unlink()  # stale or foreign part: start again with a plain GET
                    return download(
                        url, dest, expected_sha256, expected_md5=expected_md5, client=http
                    )
                # the part file already holds the whole body; verified below
            else:
                if resp.status_code >= 400:
                    raise DownloadError(f"{url}: HTTP {resp.status_code}")
                resumed = resp.status_code == 206 and offset > 0
                if resumed and _range_start(resp.headers.get("Content-Range")) != offset:
                    part.unlink()  # the server answered from a different position
                    return download(
                        url, dest, expected_sha256, expected_md5=expected_md5, client=http
                    )
                length = resp.headers.get("Content-Length")
                want = int(length) + (offset if resumed else 0) if length else None
                with open(part, "ab" if resumed else "wb") as fh:
                    # unbuffered, so a dropped connection keeps what already arrived
                    for chunk in resp.iter_raw():
                        fh.write(chunk)
                if want is not None and part.stat().st_size != want:
                    raise DownloadError(f"{url}: incomplete download")
    except httpx.HTTPError as exc:
        raise DownloadError(f"{url}: {type(exc).__name__}: {exc}") from exc
    if checks and not _matches(part, checks):
        part.unlink()
        wanted = ", ".join(f"{a}:{h}" for a, h in checks)
        raise ChecksumMismatchError(f"{url}: checksum mismatch (expected {wanted})")
    part.replace(dest)
    return dest


# --------------------------------------------------------------------------- inspection


def _is_fcs(path: Path) -> bool:
    return path.suffix.lower() == ".fcs"


def inspect_dataset(files: list[Path], root: Path | None = None) -> DatasetRecord:
    """List ``files`` with sizes and open up to 5 FCS files for version, channels and events.

    Names are relative to ``root`` when given, else the bare file name. Files that cannot be
    read are recorded in ``inspect_errors``, never raised.
    """

    def label(p: Path) -> str:
        return p.relative_to(root).as_posix() if root is not None else p.name

    rec = DatasetRecord(files=[FileEntry(label(p), p.stat().st_size) for p in files])
    versions: set[str] = set()
    for path in [p for p in files if _is_fcs(p)][:MAX_INSPECTED]:
        name = label(path)
        try:
            sample = load_sample(path)
            channels = normalize_channels(sample.pnn, sample.pns)
        except Exception as exc:  # record every per-file problem, whatever its type
            roots = [path.parent] + ([root] if root is not None else [])
            rec.inspect_errors[name] = safe_message(exc, *roots)
            continue
        versions.add(sample.fcs_version)
        rec.event_counts[name] = int(sample.events.shape[0])
        if rec.n_channels is None:
            rec.n_channels = len(channels)
            rec.markers = [c.antigen for c in channels if c.antigen]
    rec.fcs_versions = sorted(versions)
    return rec


# --------------------------------------------------------------------------- building


def _extract_zip(archive: Path, target: Path) -> None:
    base = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            out = (base / info.filename).resolve()
            if not out.is_relative_to(base):
                raise DownloadError(f"{archive.name}: unsafe path in archive: {info.filename!r}")
            if info.is_dir():
                continue
            if out.exists() and out.stat().st_size == info.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                while chunk := src.read(_CHUNK):
                    dst.write(chunk)


def _split_checksum(value: str | None) -> tuple[str | None, str | None]:
    """Return ``(sha256, md5)`` from a ``"md5:<hex>"`` / ``"sha256:<hex>"`` string."""
    if not value or ":" not in value:
        return None, None
    algo, _, digest = value.partition(":")
    if algo == "sha256":
        return digest, None
    if algo == "md5":
        return None, digest
    return None, None


def _zenodo_files(
    record: str, api: str, http: httpx.Client
) -> list[tuple[str, str, str | None, str | None]]:
    """List ``(name, url, sha256, md5)`` for a Zenodo record via the public REST API."""
    url = f"{api.rstrip('/')}/{record}"
    resp = http.get(url)
    if resp.status_code >= 400:
        raise DownloadError(f"{url}: HTTP {resp.status_code}")
    out = []
    for f in resp.json().get("files", []):
        key = f.get("key") or f.get("filename")
        link = (f.get("links") or {}).get("self") or f"{url}/files/{key}/content"
        sha, md5 = _split_checksum(f.get("checksum"))
        out.append((str(key), str(link), sha, md5))
    if not out:
        raise DownloadError(f"{url}: record lists no files")
    return out


def _fetch(
    entry: dict[str, Any], dest_dir: Path, http: httpx.Client, api: str
) -> dict[str, tuple[str, bool]]:
    """Download a dataset's files; return ``{name: (checksum, verified)}`` for what was fetched."""
    source = entry.get("source")
    if source == "zenodo":
        wanted = _zenodo_files(str(entry["record"]), api, http)
    elif source == "url":
        wanted = []
        for f in entry.get("files", []):
            name = f.get("name") or unquote(PurePosixPath(urlparse(f["url"]).path).name)
            wanted.append((name, f["url"], f.get("sha256"), f.get("md5")))
        if not wanted:
            raise ValueError("dataset has no files")
    else:
        raise ValueError(f"unknown source {source!r}")
    fetched: dict[str, tuple[str, bool]] = {}
    for key, url, sha, md5 in wanted:
        name = Path(key).name  # never let a record write outside the dataset directory
        print(f"  downloading {name}", flush=True)
        path = download(url, dest_dir / name, sha, expected_md5=md5, client=http)
        if sha:
            fetched[name] = (f"sha256:{sha}", True)
        elif md5:
            fetched[name] = (f"md5:{md5}", True)
        else:
            fetched[name] = (f"sha256:{_hash_file(path, 'sha256')}", False)
        if path.suffix.lower() == ".zip":
            _extract_zip(path, dest_dir / path.stem)
    return fetched


def _dataset_files(dest_dir: Path) -> list[Path]:
    if not dest_dir.is_dir():
        return []
    return sorted(p for p in dest_dir.rglob("*") if p.is_file() and not p.name.endswith(".part"))


def _inspect_dir(
    base: DatasetRecord, dest_dir: Path, fetched: dict[str, tuple[str, bool]]
) -> DatasetRecord:
    files = _dataset_files(dest_dir)
    found = inspect_dataset(files, root=dest_dir)
    for f, path in zip(found.files, files, strict=True):
        if f.name in fetched:
            f.checksum, f.verified = fetched[f.name]
        elif not f.name.count("/") and f.checksum is None:
            f.checksum, f.verified = f"sha256:{_hash_file(path, 'sha256')}", False
    return replace(
        base,
        status="ok",
        files=found.files,
        fcs_versions=found.fcs_versions,
        n_channels=found.n_channels,
        markers=found.markers,
        event_counts=found.event_counts,
        inspect_errors=found.inspect_errors,
    )


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def _process(
    entry: dict[str, Any], data_dir: Path, include_large: bool, http: httpx.Client, api: str
) -> DatasetRecord:
    base = DatasetRecord(
        id=str(entry.get("id", "?")),
        name=str(entry.get("name", "")),
        source=str(entry.get("source", "")),
        landing_url=_text(entry.get("landing_url")),
        license=_text(entry.get("license")),
        label_format=_text(entry.get("label_format")),
        labelers=_text(entry.get("labelers")),
        sample_count=_text(entry.get("sample_count")),
        large=bool(entry.get("large", False)),
        instructions=_text(entry.get("instructions")),
    )
    dest_dir = data_dir / base.id
    try:
        if entry.get("manual"):
            if _dataset_files(dest_dir):
                return _inspect_dir(base, dest_dir, {})
            return replace(base, status="needs_manual")
        if base.large and not include_large:
            return replace(base, status="skipped_large")
        print(f"{base.id}: {base.name}", flush=True)
        fetched = _fetch(entry, dest_dir, http, api)
        return _inspect_dir(base, dest_dir, fetched)
    except Exception as exc:  # a failing dataset is recorded, never fatal
        return replace(base, status="failed", error=safe_message(exc, dest_dir, data_dir))


def build_registry(
    config: Path,
    data_dir: Path,
    include_large: bool,
    *,
    client: httpx.Client | None = None,
    zenodo_api: str = ZENODO_API,
) -> Path:
    """Process every dataset in ``config`` and write ``registry.yaml`` next to it.

    Returns the path of the written registry. Never raises for a per-dataset problem.
    """
    entries = yaml.safe_load(config.read_text(encoding="utf-8"))["datasets"]
    with _client_or(client) as http:
        records = [_process(e, data_dir, include_large, http, zenodo_api) for e in entries]
    out = config.with_name("registry.yaml")
    doc = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # the registry is committed: keep a relative path as given, never leak a local absolute one
        "data_dir": "<absolute path omitted>" if data_dir.is_absolute() else data_dir.as_posix(),
        "include_large": include_large,
        "datasets": [asdict(r) for r in records],
    }
    out.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (pixi task ``registry``)."""
    default_config = Path(__file__).resolve().parents[2] / "registry" / "datasets.yaml"
    ap = argparse.ArgumentParser(description="Download and register candidate cytometry datasets.")
    ap.add_argument("--config", type=Path, default=default_config)
    ap.add_argument("--data-dir", type=Path, default=Path("registry-data"))
    ap.add_argument(
        "--include-large", action="store_true", help="also fetch datasets marked large (~17 GB)"
    )
    args = ap.parse_args(argv)
    out = build_registry(args.config, args.data_dir, args.include_large)
    doc = yaml.safe_load(out.read_text(encoding="utf-8"))
    for d in doc["datasets"]:
        extra = d["error"] or ""
        print(f"{d['id']}: {d['status']} {extra}".rstrip())
    print(f"registry: {out}")
    attempted = [d["status"] for d in doc["datasets"] if d["status"] != "needs_manual"]
    return 1 if attempted and all(st == "failed" for st in attempted) else 0


if __name__ == "__main__":
    raise SystemExit(main())
