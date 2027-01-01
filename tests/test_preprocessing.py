import pandas as pd
import pytest

from hate.components.data_transforamation import DataTransformation
from hate.entity.artifact_entity import DataIngestionArtifacts
from hate.entity.config_entity import DataTransformationConfig


@pytest.fixture
def transformer(tmp_path):
    imb_path = tmp_path / "imbalanced_data.csv"
    raw_path = tmp_path / "raw_data.csv"

    pd.DataFrame(
        {
            "id": [1, 2, 3],
            "label": [0, 1, 0],
            "tweet": [
                "Have a wonderful day everyone!",
                "You are an idiot and terrible person",
                "Check https://example.com/page [quote] 12345",
            ],
        }
    ).to_csv(imb_path, index=False)

    pd.DataFrame(
        {
            "Unnamed: 0": [0, 1, 2],
            "count": [3, 3, 3],
            "hate_speech": [3, 0, 0],
            "offensive_language": [0, 3, 0],
            "neither": [0, 0, 3],
            "class": [0, 1, 2],
            "tweet": [
                "Explicit hate speech sample",
                "Offensive language sample",
                "Neutral everyday message",
            ],
        }
    ).to_csv(raw_path, index=False)

    cfg = DataTransformationConfig()
    cfg.DATA_TRANSFORMATION_ARTIFACTS_DIR = str(tmp_path / "out")
    cfg.TRANSFORMED_FILE_PATH = str(tmp_path / "out" / "final.csv")
    artifacts = DataIngestionArtifacts(
        imbalance_data_file_path=str(imb_path),
        raw_data_file_path=str(raw_path),
    )
    return DataTransformation(cfg, artifacts)


@pytest.mark.unit
def test_cleaning_removes_english_stopwords(transformer):
    cleaned = transformer.concat_data_cleaning("this is a simple test of the filter")
    tokens = cleaned.split()
    for stop in ("this", "is", "a", "of", "the"):
        assert stop not in tokens
    assert "simpl" in tokens
    assert "test" in tokens
    assert "filter" in tokens


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_text", "forbidden"),
    [
        ("Visit https://example.org/test now", "https"),
        ("Go to www.example.com/path today", "examplecom"),
        ("Hello <b>world</b> <script>x</script>", "script"),
        ("Quoted [removed text] stays clean", "removed"),
        ("Order 12345 and item99 shipped", "12345"),
        ("Punctuation!!! ??? ... ;;;", "!"),
    ],
)
def test_cleaning_strips_noise_patterns(transformer, raw_text, forbidden):
    cleaned = transformer.concat_data_cleaning(raw_text)
    assert forbidden not in cleaned


@pytest.mark.unit
def test_cleaning_lowercases_and_stems(transformer):
    cleaned = transformer.concat_data_cleaning("RUNNING Faster JUMPED")
    assert cleaned == cleaned.lower()
    assert "run" in cleaned
    assert "jump" in cleaned


@pytest.mark.unit
@pytest.mark.parametrize("raw_text", ["", "   ", "12345 !!!", "https://t.co/abc"])
def test_cleaning_handles_empty_or_noise_only_inputs(transformer, raw_text):
    cleaned = transformer.concat_data_cleaning(raw_text)
    assert isinstance(cleaned, str)
    assert cleaned == ""


@pytest.mark.unit
def test_cleaning_handles_newlines_and_extra_spaces(transformer):
    cleaned = transformer.concat_data_cleaning("hello\n   world\t  again")
    assert "\n" not in cleaned
    assert "  " not in cleaned


@pytest.mark.unit
def test_cleaning_handles_non_string_and_unicode(transformer):
    assert isinstance(transformer.concat_data_cleaning(None), str)
    assert isinstance(transformer.concat_data_cleaning(42), str)
    cleaned = transformer.concat_data_cleaning("Привет мир 🔥 hello")
    assert "hello" in cleaned


@pytest.mark.unit
def test_imbalance_data_cleaning_drops_id_column(transformer):
    df = transformer.imbalance_data_cleaning()
    assert "id" not in df.columns
    assert list(df.columns) == ["label", "tweet"]
    assert len(df) == 3


@pytest.mark.unit
def test_raw_data_cleaning_remaps_classes_to_binary_labels(transformer):
    df = transformer.raw_data_cleaning()
    assert "class" not in df.columns
    assert "label" in df.columns
    assert set(df.columns) == {"label", "tweet"}
    # class 0 (hate) -> 1, class 1 (offensive) -> 1, class 2 (neither) -> 0
    assert df["label"].tolist() == [1, 1, 0]


@pytest.mark.unit
def test_concat_dataframe_combines_both_sources(transformer):
    df = transformer.concat_dataframe()
    assert len(df) == 6
    assert set(df["label"].unique()).issubset({0, 1})
    assert list(df.columns) == ["label", "tweet"]


@pytest.mark.unit
def test_initiate_data_transformation_writes_final_csv(transformer):
    artifact = transformer.initiate_data_transformation()
    out_df = pd.read_csv(artifact.transformed_data_path)
    assert len(out_df) == 6
    assert set(out_df.columns) == {"label", "tweet"}
    assert set(out_df["label"].unique()) == {0, 1}
