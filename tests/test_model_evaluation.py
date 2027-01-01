import pickle
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from hate.components.model_evaluation import ModelEvaluation
from hate.entity.artifact_entity import (
    DataIngestionArtifacts,
    DataTransformationArtifacts,
    ModelEvaluationArtifacts,
    ModelPusherArtifacts,
    ModelTrainerArtifacts,
)
from hate.entity.config_entity import ModelEvaluationConfig
from hate.pipeline.train_pipeline import TrainPipeline


class _DummyTokenizer:
    def texts_to_sequences(self, texts):
        return [[1, 2, 3] for _ in texts]


def _setup_eval(tmp_path):
    x_test = tmp_path / "x_test.csv"
    y_test = tmp_path / "y_test.csv"
    pd.DataFrame({"tweet": ["good morning", "hate you", "nice day", "idiot"]}).to_csv(x_test)
    pd.DataFrame({"label": [0, 1, 0, 1]}).to_csv(y_test)

    tok_path = tmp_path / "tokenizer.pickle"
    with open(tok_path, "wb") as f:
        pickle.dump(_DummyTokenizer(), f)

    trained_path = tmp_path / "trained_model.h5"
    trained_path.write_text("trained")

    cfg = ModelEvaluationConfig()
    cfg.MODEL_EVALUATION_MODEL_DIR = str(tmp_path / "eval")
    cfg.BEST_MODEL_DIR_PATH = str(tmp_path / "eval" / "best_Model")

    trainer_art = ModelTrainerArtifacts(
        trained_model_path=str(trained_path),
        x_test_path=str(x_test),
        y_test_path=str(y_test),
    )
    trans_art = DataTransformationArtifacts(transformed_data_path=str(tmp_path / "final.csv"))
    return ModelEvaluation(cfg, trainer_art, trans_art), trained_path


@pytest.mark.pipeline
def test_evaluate_uses_passed_model_path_and_returns_accuracy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evaluator, trained_path = _setup_eval(tmp_path)
    other_model_path = tmp_path / "other_model.h5"
    other_model_path.write_text("other")

    loaded_paths = []

    def fake_load(path):
        loaded_paths.append(path)
        m = MagicMock()
        # [loss, accuracy]
        m.evaluate.return_value = [0.25, 0.91] if path == str(other_model_path) else [0.5, 0.70]
        m.predict.return_value = np.array([[0.1], [0.9], [0.2], [0.8]])
        return m

    with (
        patch("hate.components.model_evaluation._load_keras_model", side_effect=fake_load),
        patch("hate.components.model_evaluation._pad_sequences", side_effect=lambda s, maxlen: np.zeros((len(s), maxlen))),
    ):
        acc = evaluator.evaluate(model_path=str(other_model_path))

    assert loaded_paths == [str(other_model_path)]
    assert acc == pytest.approx(0.91)


@pytest.mark.pipeline
def test_initiate_evaluation_accepts_when_no_baseline_in_gcs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evaluator, _ = _setup_eval(tmp_path)

    with (
        patch.object(evaluator, "evaluate", return_value=0.88),
        patch.object(evaluator, "get_best_model_from_gcloud", return_value=str(tmp_path / "missing.h5")),
    ):
        art = evaluator.initiate_model_evaluation()

    assert art.is_model_accepted is True


@pytest.mark.pipeline
def test_initiate_evaluation_accepts_when_trained_beats_best(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evaluator, trained_path = _setup_eval(tmp_path)
    best_path = tmp_path / "best.h5"
    best_path.write_text("best")

    def fake_eval(model_path=None):
        return 0.92 if model_path == str(trained_path) else 0.85

    with (
        patch.object(evaluator, "evaluate", side_effect=fake_eval) as mock_eval,
        patch.object(evaluator, "get_best_model_from_gcloud", return_value=str(best_path)),
    ):
        art = evaluator.initiate_model_evaluation()

    assert art.is_model_accepted is True
    assert mock_eval.call_count == 2


@pytest.mark.pipeline
def test_initiate_evaluation_rejects_when_trained_worse_than_best(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    evaluator, trained_path = _setup_eval(tmp_path)
    best_path = tmp_path / "best.h5"
    best_path.write_text("best")

    def fake_eval(model_path=None):
        return 0.78 if model_path == str(trained_path) else 0.90

    with (
        patch.object(evaluator, "evaluate", side_effect=fake_eval),
        patch.object(evaluator, "get_best_model_from_gcloud", return_value=str(best_path)),
    ):
        art = evaluator.initiate_model_evaluation()

    assert art.is_model_accepted is False


@pytest.mark.pipeline
def test_train_pipeline_skips_pusher_when_model_rejected():
    pipeline = TrainPipeline()
    with (
        patch.object(pipeline, "start_data_ingestion", return_value=DataIngestionArtifacts("a.csv", "b.csv")),
        patch.object(pipeline, "start_data_transformation", return_value=DataTransformationArtifacts("final.csv")),
        patch.object(pipeline, "start_model_trainer", return_value=ModelTrainerArtifacts("m.h5", "xt.csv", "yt.csv")),
        patch.object(pipeline, "start_model_evaluation", return_value=ModelEvaluationArtifacts(is_model_accepted=False)),
        patch.object(pipeline, "start_model_pusher") as mock_pusher,
    ):
        with pytest.raises(Exception, match="not better"):
            pipeline.run_pipeline()
        mock_pusher.assert_not_called()


@pytest.mark.pipeline
def test_train_pipeline_pushes_model_when_accepted():
    pipeline = TrainPipeline()
    with (
        patch.object(pipeline, "start_data_ingestion", return_value=DataIngestionArtifacts("a.csv", "b.csv")),
        patch.object(pipeline, "start_data_transformation", return_value=DataTransformationArtifacts("final.csv")),
        patch.object(pipeline, "start_model_trainer", return_value=ModelTrainerArtifacts("m.h5", "xt.csv", "yt.csv")),
        patch.object(pipeline, "start_model_evaluation", return_value=ModelEvaluationArtifacts(is_model_accepted=True)),
        patch.object(pipeline, "start_model_pusher", return_value=ModelPusherArtifacts(bucket_name="hate-speech2024")) as mock_pusher,
    ):
        pipeline.run_pipeline()
        mock_pusher.assert_called_once()
