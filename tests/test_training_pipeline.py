from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import pandas as pd
import pytest

from hate.components.data_ingestion import DataIngestion
from hate.components.model_trainer import ModelTrainer
from hate.entity.artifact_entity import DataTransformationArtifacts
from hate.entity.config_entity import DataIngestionConfig, ModelTrainerConfig


@pytest.mark.pipeline
def test_data_ingestion_unzip_and_clean_extracts_both_csvs(tmp_path):
    zip_path = tmp_path / "dataset.zip"
    with ZipFile(zip_path, "w") as zf:
        zf.writestr("imbalanced_data.csv", "id,label,tweet\n1,0,hello\n")
        zf.writestr(
            "raw_data.csv",
            ",count,hate_speech,offensive_language,neither,class,tweet\n0,3,0,0,3,2,hi\n",
        )

    cfg = DataIngestionConfig()
    cfg.DATA_INGESTION_ARTIFACTS_DIR = str(tmp_path)
    cfg.ZIP_FILE_DIR = str(tmp_path)
    cfg.ZIP_FILE_PATH = str(zip_path)
    cfg.DATA_ARTIFACTS_DIR = str(tmp_path / "imbalanced_data.csv")
    cfg.NEW_DATA_ARTIFACTS_DIR = str(tmp_path / "raw_data.csv")

    ingestion = DataIngestion(cfg)
    imb_path, raw_path = ingestion.unzip_and_clean()

    assert pd.read_csv(imb_path).shape == (1, 3)
    assert pd.read_csv(raw_path).shape == (1, 7)


@pytest.mark.pipeline
def test_model_trainer_split_handles_nan_tweets(tmp_path):
    csv_path = tmp_path / "final.csv"
    pd.DataFrame(
        {
            "label": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
            "tweet": [
                "good day",
                None,
                "nice work",
                "",
                "hello",
                "bad hate",
                "ok",
                "trash",
                "fine",
                "ugly",
            ],
        }
    ).to_csv(csv_path, index=False)

    trainer = ModelTrainer(
        DataTransformationArtifacts(transformed_data_path=str(csv_path)),
        ModelTrainerConfig(),
    )
    x_train, x_test, y_train, y_test = trainer.spliting_data(str(csv_path))

    assert x_train.isna().sum() == 0
    assert x_test.isna().sum() == 0
    assert all(isinstance(t, str) for t in x_train)
    assert all(isinstance(t, str) for t in x_test)
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)


@pytest.mark.pipeline
def test_model_trainer_split_prevents_duplicate_leakage(tmp_path):
    csv_path = tmp_path / "final_dups.csv"
    rows = [{"label": i % 2, "tweet": f"unique text {i}"} for i in range(20)]
    for _ in range(10):
        rows.append({"label": 1, "tweet": "repeated toxic spam message"})
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    trainer = ModelTrainer(
        DataTransformationArtifacts(transformed_data_path=str(csv_path)),
        ModelTrainerConfig(),
    )
    x_train, x_test, _, _ = trainer.spliting_data(str(csv_path))

    overlap = set(x_train).intersection(set(x_test))
    assert overlap == set()


@pytest.mark.pipeline
def test_model_trainer_initiate_with_mocked_keras(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv_path = tmp_path / "final.csv"
    pd.DataFrame(
        {
            "label": [0, 1] * 10,
            "tweet": [f"sample message {i}" for i in range(20)],
        }
    ).to_csv(csv_path, index=False)

    cfg = ModelTrainerConfig()
    cfg.TRAINED_MODEL_DIR = str(tmp_path / "model_dir")
    cfg.TRAINED_MODEL_PATH = str(tmp_path / "model_dir" / "model.h5")
    cfg.X_TEST_DATA_PATH = str(tmp_path / "model_dir" / "x_test.csv")
    cfg.Y_TEST_DATA_PATH = str(tmp_path / "model_dir" / "y_test.csv")
    cfg.X_TRAIN_DATA_PATH = str(tmp_path / "model_dir" / "x_train.csv")

    fake_model = MagicMock()
    fake_arch = MagicMock()
    fake_arch.get_model.return_value = fake_model

    trainer = ModelTrainer(
        DataTransformationArtifacts(transformed_data_path=str(csv_path)),
        cfg,
    )
    with (
        patch.object(trainer, "tokenizing", return_value=([[1, 2]] * 14, {"vocab": 1})),
        patch("hate.components.model_trainer._get_model_architecture", return_value=fake_arch),
    ):
        artifact = trainer.initiate_model_trainer()

    fake_model.fit.assert_called_once()
    fake_model.save.assert_called_once_with(cfg.TRAINED_MODEL_PATH)
    assert artifact.trained_model_path == cfg.TRAINED_MODEL_PATH
    assert (tmp_path / "tokenizer.pickle").exists()
