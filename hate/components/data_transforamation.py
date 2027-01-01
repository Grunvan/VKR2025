import os
import re
import string
import sys

import nltk
import pandas as pd
from nltk.corpus import stopwords

from ai_qa.normalization import normalize_adversarial_text
from hate.entity.artifact_entity import DataIngestionArtifacts, DataTransformationArtifacts
from hate.entity.config_entity import DataTransformationConfig
from hate.exception import CustomException
from hate.logger import logging

_FALLBACK_ENGLISH_STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "ain", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been", "before",
        "being", "below", "between", "both", "but", "by", "can", "couldn", "d", "did",
        "didn", "do", "does", "doesn", "doing", "don", "down", "during", "each", "few",
        "for", "from", "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
        "if", "in", "into", "is", "isn", "it", "its", "itself", "just", "ll", "m", "ma",
        "me", "mightn", "more", "most", "mustn", "my", "myself", "needn", "no", "nor",
        "not", "now", "o", "of", "off", "on", "once", "only", "or", "other", "our",
        "ours", "ourselves", "out", "over", "own", "re", "s", "same", "shan", "she",
        "should", "shouldn", "so", "some", "such", "t", "than", "that", "the", "their",
        "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "ve", "very", "was", "wasn", "we",
        "were", "weren", "what", "when", "where", "which", "while", "who", "whom", "why",
        "will", "with", "won", "wouldn", "y", "you", "your", "yours", "yourself",
        "yourselves",
    }
)

_STOPWORDS_CACHE: set[str] | None = None
_STEMMER = nltk.SnowballStemmer("english")


def _get_english_stopwords() -> set[str]:
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is not None:
        return _STOPWORDS_CACHE
    try:
        _STOPWORDS_CACHE = set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            _STOPWORDS_CACHE = set(stopwords.words("english"))
        except Exception:
            _STOPWORDS_CACHE = set(_FALLBACK_ENGLISH_STOPWORDS)
    return _STOPWORDS_CACHE


class DataTransformation:
    def __init__(
        self,
        data_transformation_config: DataTransformationConfig,
        data_ingestion_artifacts: DataIngestionArtifacts,
    ):
        self.data_transformation_config = data_transformation_config
        self.data_ingestion_artifacts = data_ingestion_artifacts

    def imbalance_data_cleaning(self):
        try:
            logging.info("Entered into the imbalance_data_cleaning function")
            imbalance_data = pd.read_csv(self.data_ingestion_artifacts.imbalance_data_file_path)
            imbalance_data = imbalance_data.drop(
                self.data_transformation_config.ID,
                axis=self.data_transformation_config.AXIS,
            )
            logging.info("Exited the imbalance_data_cleaning function")
            return imbalance_data
        except Exception as e:
            raise CustomException(e, sys) from e

    def raw_data_cleaning(self):
        try:
            logging.info("Entered into the raw_data_cleaning function")
            raw_data = pd.read_csv(self.data_ingestion_artifacts.raw_data_file_path)
            raw_data = raw_data.drop(
                self.data_transformation_config.DROP_COLUMNS,
                axis=self.data_transformation_config.AXIS,
            )

            class_col = self.data_transformation_config.CLASS
            raw_data[class_col] = raw_data[class_col].replace({0: 1, 2: 0})
            raw_data = raw_data.rename(
                columns={class_col: self.data_transformation_config.LABEL},
            )
            logging.info("Exited the raw_data_cleaning function")
            return raw_data
        except Exception as e:
            raise CustomException(e, sys) from e

    def concat_dataframe(self):
        try:
            logging.info("Entered into the concat_dataframe function")
            frame = [self.raw_data_cleaning(), self.imbalance_data_cleaning()]
            df = pd.concat(frame, ignore_index=True)
            logging.info("Returned concatenated dataframe with %d rows", len(df))
            return df
        except Exception as e:
            raise CustomException(e, sys) from e

    def concat_data_cleaning(self, words, normalize_adversarial: bool = True):
        try:
            stopword = _get_english_stopwords()
            raw = normalize_adversarial_text(str(words), target_script="lat") if normalize_adversarial else str(words)
            text = raw.lower()
            text = re.sub(r"\[.*?\]", "", text)
            text = re.sub(r"https?://\S+|www\.\S+", "", text)
            text = re.sub(r"<.*?>+", "", text)
            text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
            text = re.sub(r"\n", " ", text)
            text = re.sub(r"\w*\d\w*", "", text)
            tokens = [word for word in text.split() if word not in stopword]
            tokens = [_STEMMER.stem(word) for word in tokens]
            return " ".join(tokens)
        except Exception as e:
            raise CustomException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifacts:
        try:
            logging.info("Entered the initiate_data_transformation method")
            df = self.concat_dataframe()
            df[self.data_transformation_config.TWEET] = df[
                self.data_transformation_config.TWEET
            ].apply(self.concat_data_cleaning)

            os.makedirs(
                self.data_transformation_config.DATA_TRANSFORMATION_ARTIFACTS_DIR,
                exist_ok=True,
            )
            df.to_csv(
                self.data_transformation_config.TRANSFORMED_FILE_PATH,
                index=False,
                header=True,
            )

            return DataTransformationArtifacts(
                transformed_data_path=self.data_transformation_config.TRANSFORMED_FILE_PATH
            )
        except Exception as e:
            raise CustomException(e, sys) from e
