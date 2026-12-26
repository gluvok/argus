"""The benchmark script must leave the photos it reads alone."""

import test_direct
from app.schemas import RecognitionResponse


def test_benchmark_reads_photos_in_order_without_renaming_them(tmp_path, monkeypatch):
    """It used to renumber the folder to 1..N.jpg, which broke the label files beside the photos."""
    photos = tmp_path / "images"
    photos.mkdir()
    names = ["2.jpg", "10.png", "33.jpg", "fixture_labels.csv"]
    for name in names:
        (photos / name).write_text(name)
    seen = []

    def recognize(path, filename):
        seen.append((filename, path))
        return RecognitionResponse(execution_time_ms=1.0)

    monkeypatch.setattr(test_direct, "TESTS_DIR", str(photos))
    monkeypatch.setattr(test_direct, "REPORT_FILE", str(tmp_path / "report.md"))
    monkeypatch.setattr(test_direct, "preload_models", lambda: None)
    monkeypatch.setattr(test_direct, "recognize_plate_image", recognize)
    test_direct.test_models()

    assert seen == [(n, str(photos / n)) for n in names[:3]]
    assert {p.name: p.read_text() for p in photos.iterdir()} == {n: n for n in names}
    assert "| 3 | `33.jpg` |" in (tmp_path / "report.md").read_text()
