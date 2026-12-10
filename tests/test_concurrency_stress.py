import concurrent.futures

from app.schemas import RecognitionResponse
from app.services.pipeline.orchestrator import recognize_plate_image
from tests.helpers import create_test_jpeg


def test_concurrent_inference_thread_safety():
    jpeg_bytes = create_test_jpeg(640, 480, (200, 200, 200))

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(recognize_plate_image, [jpeg_bytes] * 10))

    assert len(results) == 10
    for res in results:
        assert isinstance(res, RecognitionResponse)
        assert res.results == []
        assert res.execution_time_ms >= 0
