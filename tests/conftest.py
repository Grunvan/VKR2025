import pytest
from fastapi.testclient import TestClient

import app as app_module
from hate.ml.baseline import BaselineBundle, build_offline_baseline


@pytest.fixture(scope="session")
def baseline_bundle() -> BaselineBundle:
    return build_offline_baseline()


@pytest.fixture(scope="session")
def prediction_pipeline(baseline_bundle: BaselineBundle):
    return baseline_bundle.pipeline


@pytest.fixture
def api_client(prediction_pipeline):
    app_module.app.dependency_overrides[app_module.get_prediction_pipeline] = (
        lambda: prediction_pipeline
    )
    with TestClient(app_module.app) as client:
        yield client
    app_module.app.dependency_overrides.clear()
