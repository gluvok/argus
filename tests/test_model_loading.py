"""Loading the Fast-ALPR models, which are downloaded on first use, must never hold up requests for long."""

import socket
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock

import pytest

from app.services.ocr.fast_alpr import engine


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Start without a loaded model; the mock stands in for the download."""
    monkeypatch.setattr(engine, "_alpr_instance", None)
    monkeypatch.setattr(engine, "_retry_at", None)
    monkeypatch.setattr(engine, "ALPR", MagicMock())
    monkeypatch.setattr(engine, "_MODEL_FOLDERS", (tmp_path / "detector", tmp_path / "ocr"))
    detector = MagicMock()
    monkeypatch.setattr(engine, "create_detector", detector)
    return detector


def test_stalled_download_times_out(load, monkeypatch):
    monkeypatch.setattr(engine, "_DOWNLOAD_TIMEOUT_S", 0.2)
    with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts the connection and never answers
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/model.onnx"
        load.side_effect = lambda *_, **__: urllib.request.urlopen(url)
        failure: list[Exception] = []

        def get():
            try:
                engine.get_fast_alpr_engine()
            except OSError as exc:
                failure.append(exc)

        thread = threading.Thread(target=get, daemon=True)
        thread.start()
        thread.join(5)
        assert not thread.is_alive(), "still waiting for the download"
    assert isinstance(failure[0], TimeoutError)
    assert socket.getdefaulttimeout() is None


def test_failed_load_is_not_repeated_at_once(load, monkeypatch):
    """One request asks for the engine in up to four tiers, and each attempt can take many seconds."""
    load.side_effect = OSError("offline")
    for _ in range(4):
        with pytest.raises(Exception, match=r"offline|not loaded"):
            engine.get_fast_alpr_engine()
    assert load.call_count == 1

    monkeypatch.setattr(engine, "_retry_at", 0.0)  # the wait is over, and so is the outage
    load.side_effect = None
    assert engine.get_fast_alpr_engine() is engine.get_fast_alpr_engine()
    assert load.call_count == 2


def test_other_requests_do_not_wait_for_a_retry(load, monkeypatch):
    """A retry may be a slow download. The other requests go on with RapidOCR."""
    monkeypatch.setattr(engine, "_retry_at", 0.0)
    started, finish = threading.Event(), threading.Event()

    def slow_download(*_, **__):
        started.set()
        finish.wait(10)

    load.side_effect = slow_download
    with ThreadPoolExecutor(2) as pool:
        retry = pool.submit(engine.get_fast_alpr_engine)
        try:
            assert started.wait(5)
            with pytest.raises(Exception, match="not loaded"):
                pool.submit(engine.get_fast_alpr_engine).result(timeout=2)
        finally:
            finish.set()
        assert retry.result(5) is engine._alpr_instance


def test_first_load_is_shared_by_all_who_wait_for_it(load):
    with ThreadPoolExecutor(4) as pool:
        engines = list(pool.map(lambda _: engine.get_fast_alpr_engine(), range(4)))
    assert load.call_count == 1
    assert all(e is engine._alpr_instance for e in engines)


@pytest.mark.parametrize(
    ("error", "kept"),
    [(engine.InvalidProtobuf("half"), False), (engine.InvalidArgument("empty"), False), (OSError("offline"), True), (MemoryError(), True)],
)
def test_broken_model_files_are_downloaded_again(load, error, kept):
    """A power cut during the download leaves half a file, which would fail to load for ever. Other errors say nothing about the files."""
    for folder in engine._MODEL_FOLDERS:
        folder.mkdir()
        (folder / "model.onnx").write_bytes(b"half")
    load.side_effect = error
    with pytest.raises(type(error)):
        engine.get_fast_alpr_engine()
    assert [folder.exists() for folder in engine._MODEL_FOLDERS] == [kept, kept]


@pytest.mark.parametrize("content", [lambda b: b"", lambda b: b[: len(b) // 2], lambda b: bytes(len(b))], ids=["empty", "half", "zeros"])
def test_what_a_power_cut_leaves_is_recognised_as_broken(tmp_path, content):
    from fast_plate_ocr.inference.config import PlateConfig
    from onnxruntime import InferenceSession

    engine.get_fast_alpr_engine()  # downloads the files if they are not there yet
    model, config = (next(engine._MODEL_FOLDERS[1].glob(f"*.{ending}")) for ending in ("onnx", "yaml"))
    for file, open_file in ((model, InferenceSession), (config, PlateConfig.from_yaml)):
        broken = tmp_path / file.name
        broken.write_bytes(content(file.read_bytes()))
        with pytest.raises(engine._BROKEN_FILE_ERRORS):
            open_file(str(broken))


def test_model_folders_are_where_the_libraries_keep_the_models():
    """Nothing to clean up otherwise, and nothing else may be deleted."""
    engine.get_fast_alpr_engine()
    assert all(list(folder.glob("*.onnx")) for folder in engine._MODEL_FOLDERS)
