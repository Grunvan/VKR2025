import os
import pickle
import sys
from collections.abc import Callable

import numpy as np

from hate.components.data_transforamation import DataTransformation
from hate.configuration.gcloud_syncer import GCloudSync
from hate.constants import BUCKET_NAME, MAX_LEN, MODEL_NAME
from hate.entity.artifact_entity import DataIngestionArtifacts
from hate.entity.config_entity import DataTransformationConfig
from hate.exception import CustomException
from hate.logger import logging

HATE_LABEL = "hate and abusive"
NO_HATE_LABEL = "no hate"


def _load_keras_model(path: str):
    import keras

    return keras.models.load_model(path)


def _load_tokenizer(path: str = "tokenizer.pickle"):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _pad_sequences(sequences, maxlen: int):
    from keras.utils import pad_sequences

    return pad_sequences(sequences, maxlen=maxlen)


class PredictionPipeline:
    def __init__(
        self,
        predictor: Callable[[str], float] | None = None,
        tokenizer_path: str = "tokenizer.pickle",
        threshold: float = 0.5,
    ):
        self.bucket_name = BUCKET_NAME
        self.model_name = MODEL_NAME
        self.model_path = os.path.join("artifacts", "PredictModel")
        self.tokenizer_path = tokenizer_path
        self.threshold = threshold
        self.predictor = predictor
        self.gcloud = GCloudSync()
        self.data_transformation = DataTransformation(
            data_transformation_config=DataTransformationConfig(),
            data_ingestion_artifacts=DataIngestionArtifacts("", ""),
        )

    def get_model_from_gcloud(self) -> str:
        logging.info("Entered the get_model_from_gcloud method of PredictionPipeline class")
        try:
            os.makedirs(self.model_path, exist_ok=True)
            best_model_path = os.path.join(self.model_path, self.model_name)
            if not os.path.isfile(best_model_path):
                self.gcloud.sync_folder_from_gcloud(
                    self.bucket_name, self.model_name, self.model_path
                )
            logging.info("Exited the get_model_from_gcloud method of PredictionPipeline class")
            return best_model_path
        except Exception as e:
            raise CustomException(e, sys) from e

    def predict_proba(self, text: str, best_model_path: str | None = None) -> float:
        try:
            cleaned = self.data_transformation.concat_data_cleaning(text)
            if self.predictor is not None:
                return float(self.predictor(cleaned))

            model_file = best_model_path or self.get_model_from_gcloud()
            load_model = _load_keras_model(model_file)
            load_tokenizer = _load_tokenizer(self.tokenizer_path)

            seq = load_tokenizer.texts_to_sequences([cleaned])
            padded = _pad_sequences(seq, maxlen=MAX_LEN)
            pred = load_model.predict(padded)
            return float(np.asarray(pred).squeeze())
        except Exception as e:
            raise CustomException(e, sys) from e

    def predict(self, best_model_path: str | None, text: str) -> str:
        logging.info("Running the predict function")
        try:
            score = self.predict_proba(text, best_model_path=best_model_path)
            return HATE_LABEL if score > self.threshold else NO_HATE_LABEL
        except Exception as e:
            raise CustomException(e, sys) from e

    def run_pipeline(self, text: str) -> str:
        logging.info("Entered the run_pipeline method of PredictionPipeline class")
        try:
            best_model_path = None if self.predictor is not None else self.get_model_from_gcloud()
            predicted_text = self.predict(best_model_path, text)
            logging.info("Exited the run_pipeline method of PredictionPipeline class")
            return predicted_text
        except Exception as e:
            raise CustomException(e, sys) from e
