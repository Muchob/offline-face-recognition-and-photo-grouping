from src.application import pipeline


def test_pipeline_handles_empty_image_list(monkeypatch):
    """Check that the pipeline handles an empty image list."""

    monkeypatch.setattr(pipeline, "create_detector", lambda: None)

    monkeypatch.setattr(pipeline, "FaceEmbedder", lambda: None)

    face_pipeline = pipeline.FaceGroupingPipeline()

    result = face_pipeline.process_images([])

    assert result == []
