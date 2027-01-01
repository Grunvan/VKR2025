from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hate.entity.artifact_entity import DataIngestionArtifacts
from hate.entity.config_entity import DataTransformationConfig
from hate.pipeline.prediction_pipeline import PredictionPipeline


@pytest.mark.unit
def test_prediction_pipeline_initializes_config_instances():
    pipe = PredictionPipeline(predictor=lambda _: 0.1)
    assert isinstance(pipe.data_transformation.data_transformation_config, DataTransformationConfig)
    assert isinstance(pipe.data_transformation.data_ingestion_artifacts, DataIngestionArtifacts)


@pytest.mark.unit
def test_run_pipeline_fetches_gcs_model_only_once(tmp_path):
    model_file = tmp_path / "model.h5"
    model_file.write_text("stub")

    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([[0.87]])

    fake_tok = MagicMock()
    fake_tok.texts_to_sequences.return_value = [[1, 2, 3]]

    pipe = PredictionPipeline()
    with (
        patch.object(pipe, "get_model_from_gcloud", return_value=str(model_file)) as mock_gcs,
        patch("hate.pipeline.prediction_pipeline._load_keras_model", return_value=fake_model),
        patch("hate.pipeline.prediction_pipeline._load_tokenizer", return_value=fake_tok),
        patch(
            "hate.pipeline.prediction_pipeline._pad_sequences",
            return_value=np.zeros((1, 300)),
        ),
    ):
        label = pipe.run_pipeline("you are terrible")

    assert mock_gcs.call_count == 1
    assert label == "hate and abusive"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0.0, "no hate"),
        (0.49, "no hate"),
        (0.5, "no hate"),
        (0.51, "hate and abusive"),
        (0.99, "hate and abusive"),
    ],
)
def test_prediction_pipeline_threshold_decision(score, expected):
    pipe = PredictionPipeline(predictor=lambda _: score)
    assert pipe.run_pipeline("some sample text") == expected


@pytest.mark.unit
def test_predict_proba_cleans_text_before_scoring():
    seen = []

    def capture(cleaned: str) -> float:
        seen.append(cleaned)
        return 0.25

    pipe = PredictionPipeline(predictor=capture)
    score = pipe.predict_proba("Check https://example.com THIS IS A TEST!!!")
    assert score == pytest.approx(0.25)
    assert len(seen) == 1
    assert "https" not in seen[0]
    assert "this" not in seen[0].split()
