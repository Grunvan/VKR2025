from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from hate.components.data_transforamation import DataTransformation
from hate.entity.artifact_entity import DataIngestionArtifacts
from hate.entity.config_entity import DataTransformationConfig
from hate.pipeline.prediction_pipeline import PredictionPipeline

DEFAULT_DATA_DIR = Path("data/dataset")


@dataclass
class BaselineBundle:
    model: Pipeline
    pipeline: PredictionPipeline
    eval_texts: list[str]
    eval_labels: list[int]


def build_offline_baseline(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    max_per_class: int = 3000,
    random_state: int = 42,
) -> BaselineBundle:
    data_path = Path(data_dir)
    transformer = DataTransformation(
        data_transformation_config=DataTransformationConfig(),
        data_ingestion_artifacts=DataIngestionArtifacts(
            imbalance_data_file_path=str(data_path / "imbalanced_data.csv"),
            raw_data_file_path=str(data_path / "raw_data.csv"),
        ),
    )

    df = transformer.concat_dataframe()
    df["tweet"] = df["tweet"].fillna("").astype(str)
    df = df.drop_duplicates(subset=["tweet"]).reset_index(drop=True)

    parts = []
    for label_val in (0, 1):
        subset = df[df["label"] == label_val]
        n = min(len(subset), max_per_class)
        parts.append(subset.sample(n=n, random_state=random_state))
    sampled = pd.concat(parts, ignore_index=True)

    sampled["cleaned"] = sampled["tweet"].apply(transformer.concat_data_cleaning)
    sampled = sampled[sampled["cleaned"].str.len() > 0].drop_duplicates(subset=["cleaned"])

    x_train, x_eval, y_train, y_eval = train_test_split(
        sampled["cleaned"],
        sampled["label"].astype(int),
        test_size=0.2,
        random_state=random_state,
        stratify=sampled["label"].astype(int),
    )

    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
            ("lr", LogisticRegression(max_iter=500, C=2.0, random_state=random_state)),
        ]
    )
    clf.fit(x_train, y_train)

    def _score(cleaned_text: str) -> float:
        if not cleaned_text.strip():
            return 0.0
        return float(clf.predict_proba([cleaned_text])[0][1])

    pred_pipeline = PredictionPipeline(predictor=_score)
    return BaselineBundle(
        model=clf,
        pipeline=pred_pipeline,
        eval_texts=x_eval.tolist(),
        eval_labels=y_eval.tolist(),
    )
