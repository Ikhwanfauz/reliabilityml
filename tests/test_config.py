import pytest

from reliabilityml import config


def test_configuration_defaults(monkeypatch):
    monkeypatch.delenv("RELIABILITYML_MODEL_URI", raising=False)
    monkeypatch.delenv("RELIABILITYML_MONITORING_DB", raising=False)

    assert config.get_model_uri() is None
    assert config.get_model_uri("unset") == "unset"
    assert config.get_monitoring_db() is None
    assert config.MLFLOW_TRACKING_URI == "sqlite:///mlflow.db"


@pytest.mark.parametrize("value", ["models:/ReliabilityML-FD001-RUL/2", ""])
def test_environment_takes_precedence_and_is_read_on_demand(monkeypatch, value):
    monkeypatch.setenv("RELIABILITYML_MODEL_URI", "previous-model")
    monkeypatch.setenv("RELIABILITYML_MONITORING_DB", "previous.db")
    assert config.get_model_uri() == "previous-model"
    assert config.get_monitoring_db() == "previous.db"

    monkeypatch.setenv("RELIABILITYML_MODEL_URI", value)
    monkeypatch.setenv("RELIABILITYML_MONITORING_DB", value)
    assert config.get_model_uri("unset") == value
    assert config.get_monitoring_db() == value
