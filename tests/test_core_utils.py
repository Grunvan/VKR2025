import os
import subprocess
import sys
from unittest.mock import patch

import pytest

from hate.configuration.gcloud_syncer import GCloudSync
from hate.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    ModelTrainerConfig,
)
from hate.exception import CustomException
from hate.logger import LOG_FILE_PATH


@pytest.mark.unit
def test_custom_exception_inside_except_captures_location():
    try:
        _ = 1 / 0
    except ZeroDivisionError as exc:
        err = CustomException(exc, sys)

    msg = str(err)
    assert "test_core_utils.py" in msg
    assert "division by zero" in msg


@pytest.mark.unit
def test_custom_exception_without_active_traceback_does_not_crash():
    err = CustomException("standalone failure", sys)
    assert "standalone failure" in str(err)


@pytest.mark.unit
def test_logger_writes_file_inside_logs_dir():
    parent = os.path.basename(os.path.dirname(LOG_FILE_PATH))
    assert parent == "logs"
    assert LOG_FILE_PATH.endswith(".log")


@pytest.mark.unit
def test_gcloud_sync_from_raises_on_nonzero_exit():
    syncer = GCloudSync()
    with patch(
        "hate.configuration.gcloud_syncer.subprocess.run",
        side_effect=subprocess.CalledProcessError(1, ["gsutil"]),
    ):
        with pytest.raises(subprocess.CalledProcessError):
            syncer.sync_folder_from_gcloud("bucket-x", "model.h5", "/tmp/dest")


@pytest.mark.unit
def test_gcloud_sync_to_passes_expected_gsutil_args():
    syncer = GCloudSync()
    with patch("hate.configuration.gcloud_syncer.subprocess.run") as mock_run:
        syncer.sync_folder_to_gcloud("bucket-x", "/tmp/src", "model.h5")

    mock_run.assert_called_once_with(
        ["gsutil", "cp", "/tmp/src/model.h5", "gs://bucket-x/"],
        check=True,
    )


@pytest.mark.unit
def test_gcloud_sync_from_passes_expected_gsutil_args():
    syncer = GCloudSync()
    with patch("hate.configuration.gcloud_syncer.subprocess.run") as mock_run:
        syncer.sync_folder_from_gcloud("bucket-x", "dataset.zip", "/tmp/dest")

    mock_run.assert_called_once_with(
        ["gsutil", "cp", "gs://bucket-x/dataset.zip", "/tmp/dest/dataset.zip"],
        check=True,
    )


@pytest.mark.unit
def test_config_entities_initialize_defaults():
    ing = DataIngestionConfig()
    tr = DataTransformationConfig()
    mt = ModelTrainerConfig()
    me = ModelEvaluationConfig()
    mp = ModelPusherConfig()

    assert ing.ZIP_FILE_NAME == "dataset.zip"
    assert tr.LABEL == "label"
    assert tr.TWEET == "tweet"
    assert mt.MAX_WORDS == 50000
    assert mt.MAX_LEN == 300
    assert me.MODEL_NAME == "model.h5"
    assert mp.BUCKET_NAME == ing.BUCKET_NAME
