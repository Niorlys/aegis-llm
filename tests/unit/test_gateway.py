import pytest

from aegis_llm.gateway import build_gateway
from fakes import FakeProvider, config, deployment, result


def test_rejects_deployments_without_an_adapter() -> None:
    settings = config(deployment("ready"), deployment("forgotten"))

    with pytest.raises(ValueError, match="forgotten"):
        build_gateway(settings, {"ready": FakeProvider(result("ok"))})
