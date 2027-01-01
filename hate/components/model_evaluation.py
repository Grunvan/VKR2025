import os
import pickle
import sys

import pandas as pd
from sklearn.metrics import confusion_matrix

from hate.configuration.gcloud_syncer import GCloudSync
from hate.constants import MAX_LEN
from hate.entity.artifact_entity import (
    DataTransformationArtifacts,
    ModelEvaluationArtifacts,
    ModelTrainerArtifacts,
)
from hate.entity.config_entity import ModelEvaluationConfig
from hate.exception import CustomException
from hate.logger import logging


def _load_keras_model(path: str):
    import keras

    return keras.models.load_model(path)


def _pad_sequences(sequences, maxlen: int):
    from keras.utils import pad_sequences

    return pad_sequences(sequences, maxlen=maxlen)


def _extract_accuracy(eval_result) -> float:
    if isinstance(eval_result, (list, tuple)):
        return float(eval_result[-1])
    return float(eval_result)


class ModelEvaluation:
    def __init__(
        self,
        model_evaluation_config: ModelEvaluationConfig,
        model_trainer_artifacts: ModelTrainerArtifacts,
        data_transformation_artifacts: DataTransformationArtifacts,
    ):
        self.model_evaluation_config = model_evaluation_config
        self.model_trainer_artifacts = model_trainer_artifacts
        self.data_transformation_artifacts = data_transformation_artifacts
        self.gcloud = GCloudSync()

    def get_best_model_from_gcloud(self) -> str:
        try:
            logging.info("Entered the get_best_model_from_gcloud method of Model Evaluation class")
            os.makedirs(self.model_evaluation_config.BEST_MODEL_DIR_PATH, exist_ok=True)
            self.gcloud.sync_folder_from_gcloud(
                self.model_evaluation_config.BUCKET_NAME,
                self.model_evaluation_config.MODEL_NAME,
                self.model_evaluation_config.BEST_MODEL_DIR_PATH,
            )
            best_model_path = os.path.join(
                self.model_evaluation_config.BEST_MODEL_DIR_PATH,
                self.model_evaluation_config.MODEL_NAME,
            )
            logging.info("Exited the get_best_model_from_gcloud method of Model Evaluation class")
            return best_model_path
        except Exception as e:
            raise CustomException(e, sys) from e

    def evaluate(self, model_path: str | None = None) -> float:
        try:
            logging.info("Entering evaluate function of Model Evaluation class")
            target_path = model_path or self.model_trainer_artifacts.trained_model_path

            x_test = pd.read_csv(self.model_trainer_artifacts.x_test_path, index_col=0)
            y_test = pd.read_csv(self.model_trainer_artifacts.y_test_path, index_col=0)

            with open("tokenizer.pickle", "rb") as handle:
                tokenizer = pickle.load(handle)

            load_model = _load_keras_model(target_path)

            x_test = x_test["tweet"].fillna("").astype(str).squeeze()
            y_test = y_test.squeeze()

            test_sequences = tokenizer.texts_to_sequences(x_test)
            test_sequences_matrix = _pad_sequences(test_sequences, maxlen=MAX_LEN)

            raw_eval = load_model.evaluate(test_sequences_matrix, y_test)
            accuracy = _extract_accuracy(raw_eval)
            logging.info("Evaluated %s -> accuracy=%s", target_path, accuracy)

            lstm_prediction = load_model.predict(test_sequences_matrix)
            preds = [0 if float(pred[0]) < 0.5 else 1 for pred in lstm_prediction]
            cm = confusion_matrix(y_test, preds)
            logging.info("Confusion matrix: %s", cm)
            return accuracy
        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifacts:
        logging.info("Initiate Model Evaluation")
        try:
            trained_model_accuracy = self.evaluate(
                model_path=self.model_trainer_artifacts.trained_model_path
            )

            best_model_path = self.get_best_model_from_gcloud()
            if not os.path.isfile(best_model_path):
                is_model_accepted = True
                logging.info("No baseline model in GCS; accepting newly trained model")
            else:
                best_model_accuracy = self.evaluate(model_path=best_model_path)
                if trained_model_accuracy > best_model_accuracy:
                    is_model_accepted = True
                    logging.info(
                        "Trained model accepted (%.4f > %.4f)",
                        trained_model_accuracy,
                        best_model_accuracy,
                    )
                else:
                    is_model_accepted = False
                    logging.info(
                        "Trained model not accepted (%.4f <= %.4f)",
                        trained_model_accuracy,
                        best_model_accuracy,
                    )

            return ModelEvaluationArtifacts(is_model_accepted=is_model_accepted)
        except Exception as e:
            raise CustomException(e, sys) from e
