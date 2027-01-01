from pathlib import Path

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from hate.components.data_transforamation import DataTransformation
from hate.entity.artifact_entity import DataIngestionArtifacts
from hate.entity.config_entity import DataTransformationConfig

DATA_DIR = Path("data/dataset")
IMBALANCED_CSV = DATA_DIR / "imbalanced_data.csv"
RAW_CSV = DATA_DIR / "raw_data.csv"


@pytest.fixture(scope="module")
def imbalanced_df():
    return pd.read_csv(IMBALANCED_CSV)


@pytest.fixture(scope="module")
def raw_df():
    return pd.read_csv(RAW_CSV)


@pytest.fixture(scope="module")
def merged_df():
    transformer = DataTransformation(
        data_transformation_config=DataTransformationConfig(),
        data_ingestion_artifacts=DataIngestionArtifacts(
            imbalance_data_file_path=str(IMBALANCED_CSV),
            raw_data_file_path=str(RAW_CSV),
        ),
    )
    return transformer.concat_dataframe()


@pytest.mark.data
def test_dataset_files_exist_and_non_empty():
    assert IMBALANCED_CSV.is_file() and IMBALANCED_CSV.stat().st_size > 0
    assert RAW_CSV.is_file() and RAW_CSV.stat().st_size > 0


@pytest.mark.data
def test_imbalanced_schema_and_dtypes(imbalanced_df):
    assert list(imbalanced_df.columns) == ["id", "label", "tweet"]
    assert pd.api.types.is_integer_dtype(imbalanced_df["id"])
    assert pd.api.types.is_integer_dtype(imbalanced_df["label"])
    assert pd.api.types.is_string_dtype(imbalanced_df["tweet"])


@pytest.mark.data
def test_raw_schema_and_dtypes(raw_df):
    expected = [
        "Unnamed: 0",
        "count",
        "hate_speech",
        "offensive_language",
        "neither",
        "class",
        "tweet",
    ]
    assert list(raw_df.columns) == expected
    for col in ("count", "hate_speech", "offensive_language", "neither", "class"):
        assert pd.api.types.is_integer_dtype(raw_df[col])
    assert pd.api.types.is_string_dtype(raw_df["tweet"])


@pytest.mark.data
def test_no_missing_values_in_either_dataset(imbalanced_df, raw_df):
    assert imbalanced_df.isna().sum().sum() == 0
    assert raw_df.isna().sum().sum() == 0


@pytest.mark.data
def test_imbalanced_ids_are_unique_and_positive(imbalanced_df):
    assert imbalanced_df["id"].is_unique
    assert (imbalanced_df["id"] > 0).all()


@pytest.mark.data
def test_label_domains_are_valid(imbalanced_df, raw_df):
    assert set(imbalanced_df["label"].unique()) == {0, 1}
    assert set(raw_df["class"].unique()) == {0, 1, 2}


@pytest.mark.data
def test_raw_annotator_votes_sum_to_count(raw_df):
    vote_sum = raw_df["hate_speech"] + raw_df["offensive_language"] + raw_df["neither"]
    assert (vote_sum == raw_df["count"]).all()
    assert (raw_df["count"] >= 3).all()


@pytest.mark.data
def test_imbalanced_class_ratio_within_expected_bounds(imbalanced_df):
    pos_ratio = imbalanced_df["label"].mean()
    # Imbalanced source is ~7% positive
    assert 0.03 <= pos_ratio <= 0.15


@pytest.mark.data
def test_merged_dataset_class_balance_is_reasonable(merged_df):
    assert set(merged_df["label"].unique()) == {0, 1}
    pos_ratio = merged_df["label"].mean()
    # Combined dataset balances out to ~40% positive
    assert 0.30 <= pos_ratio <= 0.55


@pytest.mark.data
def test_text_length_bounds_and_non_blank(imbalanced_df, raw_df):
    for name, df in (("imbalanced", imbalanced_df), ("raw", raw_df)):
        stripped = df["tweet"].str.strip()
        assert (stripped.str.len() > 0).all(), f"Blank tweets found in {name}"
        lengths = stripped.str.len()
        assert lengths.median() >= 20
        assert lengths.max() <= 2000


@pytest.mark.data
def test_duplicate_rate_within_known_threshold(imbalanced_df, raw_df):
    imb_dup_rate = imbalanced_df["tweet"].duplicated().mean()
    raw_dup_rate = raw_df["tweet"].duplicated().mean()
    assert imb_dup_rate < 0.10
    assert raw_dup_rate < 0.01


@pytest.mark.data
def test_deduplicated_train_test_split_has_zero_leakage(merged_df):
    dedup = merged_df.drop_duplicates(subset=["tweet"]).reset_index(drop=True)
    x_train, x_test = train_test_split(dedup["tweet"], test_size=0.3, random_state=42)
    assert set(x_train).isdisjoint(set(x_test))


@pytest.mark.data
def test_merged_dataset_minimum_row_count(merged_df):
    assert len(merged_df) >= 55000
