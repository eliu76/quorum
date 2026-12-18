"""Tests for the dataset registry script, against a local HTTP server (no external network)."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from quorum_spike import registry
from quorum_spike.registry import (
    ChecksumMismatchError,
    DownloadError,
    build_registry,
    download,
    inspect_dataset,
    main,
)


class _Server:
    def __init__(self) -> None:
        self.routes: dict[str, bytes] = {}
        self.drop_once: set[str] = set()
        self.honor_range = True
        self.lie_range = False  # answer 206 but restart the body at byte 0
        self.requests: list[tuple[str, str | None]] = []
        self.base = ""


def _make_handler(state: _Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def do_GET(self) -> None:  # noqa: N802
            rng = self.headers.get("Range") if state.honor_range else None
            asked = self.headers.get("Range")
            state.requests.append((self.path, asked))
            data = state.routes.get(self.path)
            if data is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start = 0
            if rng and rng.startswith("bytes="):
                start = int(rng[len("bytes=") :].split("-")[0])
            if start >= len(data):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if state.lie_range and rng:
                start = 0
            body = data[start:]
            self.send_response(206 if rng else 200)
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.path in state.drop_once and not rng:
                state.drop_once.discard(self.path)
                self.wfile.write(body[: len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    return Handler


@pytest.fixture
def server() -> Iterator[_Server]:
    state = _Server()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    state.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def client() -> Iterator[httpx.Client]:
    with httpx.Client(follow_redirects=True, trust_env=False) as c:
        yield c


PAYLOAD = bytes(range(256)) * 800  # 204 800 bytes


def test_download_resumes(server: _Server, client: httpx.Client, tmp_path: Path) -> None:
    server.routes["/f.bin"] = PAYLOAD
    server.drop_once.add("/f.bin")
    dest = tmp_path / "f.bin"
    sha = hashlib.sha256(PAYLOAD).hexdigest()

    with pytest.raises(DownloadError):
        download(server.base + "/f.bin", dest, sha, client=client)
    part = dest.with_name("f.bin.part")
    assert not dest.exists()
    assert 0 < part.stat().st_size < len(PAYLOAD)
    have = part.stat().st_size

    out = download(server.base + "/f.bin", dest, sha, client=client)
    assert out == dest
    assert dest.read_bytes() == PAYLOAD
    assert not part.exists()
    assert server.requests[-1] == ("/f.bin", f"bytes={have}-")


def _stale_part(dest: Path, content: bytes) -> Path:
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(content)
    return part


def test_server_ignoring_range_restarts_from_zero(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    server.honor_range = False
    dest = tmp_path / "f.bin"
    _stale_part(dest, PAYLOAD[:1000])
    download(server.base + "/f.bin", dest, client=client)
    assert dest.read_bytes() == PAYLOAD


def test_206_starting_elsewhere_is_not_appended(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    server.lie_range = True
    dest = tmp_path / "f.bin"
    _stale_part(dest, PAYLOAD[:1000])
    download(server.base + "/f.bin", dest, client=client)
    assert dest.read_bytes() == PAYLOAD


def test_416_with_complete_part_is_accepted(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    dest = tmp_path / "f.bin"
    _stale_part(dest, PAYLOAD)
    download(server.base + "/f.bin", dest, client=client)
    assert dest.read_bytes() == PAYLOAD
    assert server.requests == [("/f.bin", f"bytes={len(PAYLOAD)}-")]


def test_416_with_oversized_stale_part_refetches(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    dest = tmp_path / "f.bin"
    _stale_part(dest, PAYLOAD + b"extra stale bytes")
    download(server.base + "/f.bin", dest, client=client)  # no checksum supplied
    assert dest.read_bytes() == PAYLOAD
    assert server.requests[-1] == ("/f.bin", None)


def test_stale_part_with_checksum_is_caught(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    dest = tmp_path / "f.bin"
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    _stale_part(dest, b"\xff" * 1000)  # foreign bytes, shorter than the remote file
    with pytest.raises(ChecksumMismatchError):
        download(server.base + "/f.bin", dest, sha, client=client)
    assert not dest.exists()
    assert not dest.with_name("f.bin.part").exists()
    assert download(server.base + "/f.bin", dest, sha, client=client).read_bytes() == PAYLOAD


def test_mismatch_after_resume_deletes_part(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    server.routes["/f.bin"] = PAYLOAD
    server.drop_once.add("/f.bin")
    dest = tmp_path / "f.bin"
    with pytest.raises(DownloadError):
        download(server.base + "/f.bin", dest, "0" * 64, client=client)
    with pytest.raises(ChecksumMismatchError):
        download(server.base + "/f.bin", dest, "0" * 64, client=client)
    assert server.requests[-1][1] is not None  # the second call did resume
    assert not dest.exists()
    assert not dest.with_name("f.bin.part").exists()


def test_checksum_mismatch_raises(server: _Server, client: httpx.Client, tmp_path: Path) -> None:
    server.routes["/f.bin"] = PAYLOAD
    dest = tmp_path / "f.bin"
    with pytest.raises(ChecksumMismatchError):
        download(server.base + "/f.bin", dest, "0" * 64, client=client)
    assert not dest.exists()
    assert not dest.with_name("f.bin.part").exists()


def test_md5_checksum_supported(server: _Server, client: httpx.Client, tmp_path: Path) -> None:
    server.routes["/f.bin"] = PAYLOAD
    good = hashlib.md5(PAYLOAD).hexdigest()  # noqa: S324
    dest = tmp_path / "ok.bin"
    assert download(server.base + "/f.bin", dest, expected_md5=good, client=client).exists()
    with pytest.raises(ChecksumMismatchError):
        download(server.base + "/f.bin", tmp_path / "bad.bin", expected_md5="1" * 32, client=client)


def test_existing_file_not_refetched(server: _Server, client: httpx.Client, tmp_path: Path) -> None:
    server.routes["/f.bin"] = PAYLOAD
    dest = tmp_path / "f.bin"
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    download(server.base + "/f.bin", dest, sha, client=client)
    n = len(server.requests)
    download(server.base + "/f.bin", dest, sha, client=client)
    assert len(server.requests) == n


def test_http_error_is_download_error(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    with pytest.raises(DownloadError, match="404"):
        download(server.base + "/missing", tmp_path / "x", None, client=client)


def _fcs_bytes(flow_fixture_dir: Path, name: str = "basic_31.fcs") -> bytes:
    return (flow_fixture_dir / name).read_bytes()


def _write_config(path: Path, datasets: list[dict[str, Any]]) -> Path:
    path.write_text(yaml.safe_dump({"datasets": datasets}), encoding="utf-8")
    return path


def _zenodo_record(server: _Server, rec: str, files: dict[str, bytes], md5_ok: bool = True) -> None:
    entries = []
    for name, data in files.items():
        server.routes[f"/files/{rec}/{name}"] = data
        md5 = hashlib.md5(data).hexdigest() if md5_ok else "2" * 32  # noqa: S324
        entries.append(
            {
                "key": name,
                "size": len(data),
                "checksum": f"md5:{md5}",
                "links": {"self": f"{server.base}/files/{rec}/{name}"},
            }
        )
    server.routes[f"/api/records/{rec}"] = json.dumps({"files": entries}).encode()


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _by_id(reg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {d["id"]: d for d in reg["datasets"]}


def test_failed_dataset_recorded(
    server: _Server, client: httpx.Client, tmp_path: Path, flow_fixture_dir: Path
) -> None:
    _zenodo_record(server, "222", {"a.fcs": _fcs_bytes(flow_fixture_dir)})
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [
            {"id": "gone", "name": "Gone", "source": "zenodo", "record": "404404"},
            {"id": "good", "name": "Good", "source": "zenodo", "record": "222",
             "license": "CC BY 4.0"},
            {"id": "hand", "name": "Hand", "source": "flowrepository", "manual": True,
             "instructions": "click the button"},
        ],
    )  # fmt: skip
    out = build_registry(
        cfg, tmp_path / "data", include_large=False, client=client,
        zenodo_api=server.base + "/api/records",
    )  # fmt: skip
    assert out == tmp_path / "registry.yaml"
    ds = _by_id(_load(out))
    assert ds["gone"]["status"] == "failed"
    assert "404" in ds["gone"]["error"]
    assert ds["good"]["status"] == "ok"
    assert ds["good"]["license"] == "CC BY 4.0"
    assert list(ds["good"]["event_counts"]) == ["a.fcs"]
    assert ds["good"]["event_counts"]["a.fcs"] > 0
    assert ds["good"]["files"][0]["verified"] is True
    assert ds["good"]["files"][0]["checksum"].startswith("md5:")
    assert ds["hand"]["status"] == "needs_manual"
    assert ds["hand"]["instructions"] == "click the button"


def test_zenodo_checksum_mismatch_recorded_not_fatal(
    server: _Server, client: httpx.Client, tmp_path: Path, flow_fixture_dir: Path
) -> None:
    _zenodo_record(server, "333", {"a.fcs": _fcs_bytes(flow_fixture_dir)}, md5_ok=False)
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [{"id": "bad", "name": "Bad", "source": "zenodo", "record": "333"}],
    )
    out = build_registry(
        cfg, tmp_path / "data", include_large=False, client=client,
        zenodo_api=server.base + "/api/records",
    )  # fmt: skip
    rec = _by_id(_load(out))["bad"]
    assert rec["status"] == "failed"
    assert "checksum" in rec["error"].lower()


def test_registry_written_when_everything_fails(
    server: _Server, client: httpx.Client, tmp_path: Path
) -> None:
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [
            {"id": "a", "name": "A", "source": "zenodo", "record": "1"},
            {"id": "b", "name": "B", "source": "url", "files": [{"url": server.base + "/nope"}]},
            {"id": "c", "name": "C", "source": "mystery"},
        ],
    )
    out = build_registry(
        cfg, tmp_path / "data", include_large=False, client=client,
        zenodo_api=server.base + "/api/records",
    )  # fmt: skip
    ds = _by_id(_load(out))
    assert {d["status"] for d in ds.values()} == {"failed"}
    assert "mystery" in ds["c"]["error"]


def test_large_dataset_skipped_unless_opted_in(
    server: _Server, client: httpx.Client, tmp_path: Path, flow_fixture_dir: Path
) -> None:
    _zenodo_record(server, "444", {"a.fcs": _fcs_bytes(flow_fixture_dir)})
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [{"id": "big", "name": "Big", "source": "zenodo", "record": "444", "large": True}],
    )
    kw: dict[str, Any] = {"client": client, "zenodo_api": server.base + "/api/records"}
    out = build_registry(cfg, tmp_path / "data", include_large=False, **kw)
    assert _by_id(_load(out))["big"]["status"] == "skipped_large"
    assert server.requests == []
    out = build_registry(cfg, tmp_path / "data", include_large=True, **kw)
    assert _by_id(_load(out))["big"]["status"] == "ok"


def test_zip_is_extracted_and_inspected(
    server: _Server, client: httpx.Client, tmp_path: Path, flow_fixture_dir: Path
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("FCS/s1.fcs", _fcs_bytes(flow_fixture_dir))
        z.writestr("labels/s1.csv", "a,b\n1,2\n")
    _zenodo_record(server, "555", {"set.zip": buf.getvalue()})
    cfg = _write_config(
        tmp_path / "datasets.yaml", [{"id": "z", "name": "Z", "source": "zenodo", "record": "555"}]
    )
    out = build_registry(
        cfg, tmp_path / "data", include_large=False, client=client,
        zenodo_api=server.base + "/api/records",
    )  # fmt: skip
    rec = _by_id(_load(out))["z"]
    assert rec["status"] == "ok"
    assert list(rec["event_counts"]) == ["set/FCS/s1.fcs"]


def test_zip_slip_member_rejected(server: _Server, client: httpx.Client, tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.fcs", b"x")
    _zenodo_record(server, "666", {"set.zip": buf.getvalue()})
    cfg = _write_config(
        tmp_path / "datasets.yaml", [{"id": "z", "name": "Z", "source": "zenodo", "record": "666"}]
    )
    out = build_registry(
        cfg, tmp_path / "data", include_large=False, client=client,
        zenodo_api=server.base + "/api/records",
    )  # fmt: skip
    rec = _by_id(_load(out))["z"]
    assert rec["status"] == "failed"
    assert not (tmp_path / "data" / "evil.fcs").exists()


def test_manual_dataset_inspected_once_files_are_placed(
    client: httpx.Client, tmp_path: Path, flow_fixture_dir: Path
) -> None:
    data = tmp_path / "data"
    (data / "hand").mkdir(parents=True)
    (data / "hand" / "x.fcs").write_bytes(_fcs_bytes(flow_fixture_dir))
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [{"id": "hand", "name": "H", "source": "dryad", "manual": True, "instructions": "go"}],
    )
    out = build_registry(cfg, data, include_large=False, client=client)
    rec = _by_id(_load(out))["hand"]
    assert rec["status"] == "ok"
    assert rec["n_channels"] > 0


def test_inspect_dataset(flow_fixture_dir: Path) -> None:
    names = ["basic_31.fcs", "v20.fcs", "not_fcs.fcs", "empty.fcs", "unicode name ü.fcs", "v30.fcs"]
    files = [flow_fixture_dir / n for n in names] + [flow_fixture_dir / "saturated_31.fcs"]
    rec = inspect_dataset(files)
    assert len(rec.files) == 7
    assert all(f.size_bytes > 0 for f in rec.files)
    inspected = set(rec.event_counts) | set(rec.inspect_errors)
    assert len(inspected) == 5  # at most 5 files are opened
    assert "not_fcs.fcs" in rec.inspect_errors
    assert "empty.fcs" in rec.inspect_errors
    assert rec.event_counts["basic_31.fcs"] > 0
    assert {"3.1", "2.0"} <= set(rec.fcs_versions)
    assert rec.n_channels is not None and rec.n_channels > 0
    assert rec.markers


def test_inspect_dataset_without_fcs_files(tmp_path: Path) -> None:
    csv = tmp_path / "a.csv"
    csv.write_text("x\n1\n")
    rec = inspect_dataset([csv])
    assert rec.n_channels is None
    assert rec.event_counts == {}
    assert rec.files[0].name == "a.csv"


def test_committed_datasets_yaml() -> None:
    cfg = Path(registry.__file__).resolve().parents[2] / "registry" / "datasets.yaml"
    entries = yaml.safe_load(cfg.read_text(encoding="utf-8"))["datasets"]
    ds = {e["id"]: e for e in entries}
    assert ds["zenodo-15723074"]["record"] == "15723074"
    assert ds["zenodo-11046402"]["large"] is True
    assert ds["zenodo-15723074"]["large"] is False
    assert ds["hdcytodata"]["manual"] is True
    assert ds["dryad-jq2bvq8kj"]["manual"] is True
    for fr in ("zzyz", "zzyy", "zzy3", "zzy6", "zzy2"):
        assert ds[f"flowcap-{fr}"]["manual"] is True
    for e in entries:
        assert e["license"] and e["label_format"] and "labelers" in e and "sample_count" in e
        assert not any(k in e for k in ("sha256", "md5", "checksum"))  # never invent checksums
        if e.get("manual"):
            assert e["instructions"]


def test_registry_data_dir_relative_kept_absolute_omitted(
    client: httpx.Client, tmp_path: Path
) -> None:
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [{"id": "h", "name": "H", "source": "dryad", "manual": True, "instructions": "x"}],
    )
    rel = _load(build_registry(cfg, Path("rel-data"), False, client=client))
    assert rel["data_dir"] == "rel-data"
    assert "generated_utc" in rel
    absolute = _load(build_registry(cfg, tmp_path / "abs", False, client=client))
    assert absolute["data_dir"] == "<absolute path omitted>"
    assert str(tmp_path) not in (tmp_path / "registry.yaml").read_text(encoding="utf-8")


def test_main_returns_1_when_every_non_manual_dataset_failed(tmp_path: Path) -> None:
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [
            {"id": "a", "name": "A", "source": "mystery"},
            {"id": "b", "name": "B", "source": "bioconductor", "manual": True, "instructions": "x"},
        ],
    )
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "d")]) == 1
    assert (tmp_path / "registry.yaml").exists()


def test_main_returns_0_when_some_dataset_succeeds_or_skipped(tmp_path: Path) -> None:
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [
            {"id": "a", "name": "A", "source": "mystery"},
            {"id": "b", "name": "B", "source": "zenodo", "record": "1", "large": True},
        ],
    )
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "d")]) == 0


def test_main_writes_registry_and_exits_zero(tmp_path: Path) -> None:
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [
            {
                "id": "hand",
                "name": "H",
                "source": "bioconductor",
                "manual": True,
                "instructions": "x",
            }
        ],
    )
    assert main(["--config", str(cfg), "--data-dir", str(tmp_path / "d")]) == 0
    assert _by_id(_load(tmp_path / "registry.yaml"))["hand"]["status"] == "needs_manual"


def test_inspect_errors_never_carry_absolute_paths(
    flow_fixture_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "ds"
    root.mkdir()
    bad = root / "not_fcs.fcs"
    bad.write_bytes((flow_fixture_dir / "not_fcs.fcs").read_bytes())
    rec = inspect_dataset([bad], root)
    assert "not_fcs.fcs" in rec.inspect_errors
    assert str(tmp_path) not in rec.inspect_errors["not_fcs.fcs"]

    def boom(path: Path) -> None:
        raise OSError(f"cannot open {path} ({path.as_posix()})")

    monkeypatch.setattr(registry, "load_sample", boom)
    rec = inspect_dataset([bad], root)
    msg = rec.inspect_errors["not_fcs.fcs"]
    assert str(tmp_path) not in msg and tmp_path.as_posix() not in msg
    assert msg.startswith("OSError:")


def test_dataset_error_never_carries_absolute_paths(
    client: httpx.Client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(entry: Any, dest_dir: Path, http: Any, api: str) -> None:
        raise OSError(f"disk trouble at {dest_dir / 'x.part'}")

    monkeypatch.setattr(registry, "_fetch", boom)
    cfg = _write_config(
        tmp_path / "datasets.yaml",
        [{"id": "z", "name": "Z", "source": "zenodo", "record": "1"}],
    )
    out = build_registry(cfg, tmp_path / "data", False, client=client)
    text = out.read_text(encoding="utf-8")
    assert "disk trouble" in text
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
