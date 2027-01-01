import os
import pickle
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from hate.constants import LABEL, RANDOM_STATE, TWEET
from hate.entity.artifact_entity import DataTransformationArtifacts, ModelTrainerArtifacts
from hate.entity.config_entity import ModelTrainerConfig
from hate.exception import CustomException
from hate.logger import logging


def _get_model_architecture():
    from hate.ml.model import ModelArchitecture

    return ModelArchitecture()


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifacts: DataTransformationArtifacts,
        model_trainer_config: ModelTrainerConfig,
    ):
        self.data_transformation_artifacts = data_transformation_artifacts
        self.model_trainer_config = model_trainer_config

    def spliting_data(self, csv_path, deduplicate: bool = True):
        try:
            logging.info("Entered the spliting_data function")
            df = pd.read_csv(csv_path, index_col=False)
            df[TWEET] = df[TWEET].fillna("").astype(str)
            if deduplicate:
                df = df.drop_duplicates(subset=[TWEET]).reset_index(drop=True)

            x = df[TWEET]
            y = df[LABEL]
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=0.3, random_state=RANDOM_STATE
            )
            logging.info("Split data into %d train and %d test rows", len(x_train), len(x_test))
            return x_train, x_test, y_train, y_test
        except Exception as e:
            raise CustomException(e, sys) from e

    def tokenizing(self, x_train):
        try:
            from keras.preprocessing.text import Tokenizer
            from keras.utils import pad_sequences

            logging.info("Applying tokenization on the data")
            tokenizer = Tokenizer(num_words=self.model_trainer_config.MAX_WORDS)
            tokenizer.fit_on_texts(x_train)
            sequences = tokenizer.texts_to_sequences(x_train)
            sequences_matrix = pad_sequences(sequences, maxlen=self.model_trainer_config.MAX_LEN)
            return sequences_matrix, tokenizer
        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifacts:
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")
        try:
            x_train, x_test, y_train, y_test = self.spliting_data(
                csv_path=self.data_transformation_artifacts.transformed_data_path
            )
            model_architecture = _get_model_architecture()
            model = model_architecture.get_model()

            sequences_matrix, tokenizer = self.tokenizing(x_train)

            model.fit(
                sequences_matrix,
                y_train,
                batch_size=self.model_trainer_config.BATCH_SIZE,
                epochs=self.model_trainer_config.EPOCH,
                validation_split=self.model_trainer_config.VALIDATION_SPLIT,
            )

            with open("tokenizer.pickle", "wb") as handle:
                pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
            os.makedirs(self.model_trainer_config.TRAINED_MODEL_DIR, exist_ok=True)

            model.save(self.model_trainer_config.TRAINED_MODEL_PATH)
            x_test.to_csv(self.model_trainer_config.X_TEST_DATA_PATH)
            y_test.to_csv(self.model_trainer_config.Y_TEST_DATA_PATH)
            x_train.to_csv(self.model_trainer_config.X_TRAIN_DATA_PATH)

            return ModelTrainerArtifacts(
                trained_model_path=self.model_trainer_config.TRAINED_MODEL_PATH,
                x_test_path=self.model_trainer_config.X_TEST_DATA_PATH,
                y_test_path=self.model_trainer_config.Y_TEST_DATA_PATH,
            )
        except Exception as e:
            raise CustomException(e, sys) from e
