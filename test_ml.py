import numpy as np
import pandas as pd
import pytest

from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

CAT_FEATURES = ["workclass", "education", "sex"]


@pytest.fixture
def sample_dataframe():
    """Return a small labeled DataFrame that mirrors the census schema."""
    return pd.DataFrame(
        {
            "age": [39, 50, 38, 53, 28, 37, 52, 31],
            "hours-per-week": [40, 13, 40, 40, 40, 40, 45, 50],
            "workclass": [
                "State-gov",
                "Self-emp-not-inc",
                "Private",
                "Private",
                "Private",
                "Private",
                "Self-emp-not-inc",
                "Private",
            ],
            "education": [
                "Bachelors",
                "Bachelors",
                "HS-grad",
                "11th",
                "Bachelors",
                "Masters",
                "HS-grad",
                "Masters",
            ],
            "sex": [
                "Male",
                "Male",
                "Male",
                "Male",
                "Female",
                "Female",
                "Male",
                "Female",
            ],
            "salary": [
                "<=50K",
                "<=50K",
                "<=50K",
                "<=50K",
                "<=50K",
                ">50K",
                ">50K",
                ">50K",
            ],
        }
    )


def test_process_data_training_and_inference(sample_dataframe):
    """Verify process_data encodes features consistently for train and inference."""
    X_train, y_train, encoder, lb = process_data(
        sample_dataframe,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )

    assert X_train.shape[0] == len(sample_dataframe)
    assert y_train.shape == (len(sample_dataframe),)
    assert set(y_train).issubset({0, 1})

    # Inference mode drops the label and must preserve the training feature width.
    inference_df = sample_dataframe.drop(columns=["salary"])
    X_infer, y_infer, _, _ = process_data(
        inference_df,
        categorical_features=CAT_FEATURES,
        training=False,
        encoder=encoder,
    )

    assert X_infer.shape == X_train.shape
    assert len(y_infer) == 0


def test_train_model_and_inference(sample_dataframe):
    """Verify train_model returns a fitted estimator and inference outputs binary labels."""
    X, y, _, _ = process_data(
        sample_dataframe,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )

    model = train_model(X, y)
    preds = inference(model, X)

    assert preds.shape == y.shape
    assert set(preds).issubset({0, 1})
    assert apply_label(np.array([1])) == ">50K"
    assert apply_label(np.array([0])) == "<=50K"


def test_compute_model_metrics():
    """Verify precision, recall, and F1 match hand-calculated values."""
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([1, 0, 1, 0])

    precision, recall, fbeta = compute_model_metrics(y_true, y_pred)

    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)

    p_perfect, r_perfect, fb_perfect = compute_model_metrics(y_true, y_true)
    assert (p_perfect, r_perfect, fb_perfect) == (1.0, 1.0, 1.0)


def test_save_and_load_model(sample_dataframe, tmp_path):
    """Verify a pickled model reloads and reproduces the exact same predictions."""
    X, y, encoder, _ = process_data(
        sample_dataframe,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    model = train_model(X, y)
    original_preds = inference(model, X)

    model_file = tmp_path / "model.pkl"
    encoder_file = tmp_path / "encoder.pkl"
    save_model(model, model_file)
    save_model(encoder, encoder_file)

    assert model_file.exists()
    assert encoder_file.exists()

    reloaded_model = load_model(model_file)
    reloaded_encoder = load_model(encoder_file)
    assert np.array_equal(inference(reloaded_model, X), original_preds)
    assert len(reloaded_encoder.categories_) == len(CAT_FEATURES)


def test_performance_on_categorical_slice(sample_dataframe):
    """Verify slice evaluation returns bounded precision, recall, and F1 scores."""
    X, y, encoder, lb = process_data(
        sample_dataframe,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    model = train_model(X, y)

    precision, recall, fbeta = performance_on_categorical_slice(
        sample_dataframe,
        column_name="sex",
        slice_value="Female",
        categorical_features=CAT_FEATURES,
        label="salary",
        encoder=encoder,
        lb=lb,
        model=model,
    )

    for metric in (precision, recall, fbeta):
        assert isinstance(metric, float)
        assert 0.0 <= metric <= 1.0
