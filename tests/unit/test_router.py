import pytest

from aegis_llm.constants import DeliveryMode, ErrorKind
from aegis_llm.errors import GatewayError
from aegis_llm.models import InferenceRequest
from aegis_llm.router import Router
from fakes import MODEL, REQUEST, TEXT, TEXT_STREAM, config, deployment


def test_ranks_by_priority_then_route_order() -> None:
    router = Router(
        config(
            deployment("last", priority=2),
            deployment("tied-first", priority=1),
            deployment("tied-second", priority=1),
        )
    )

    ids = [d.id for d in router.select(REQUEST)]

    assert ids == ["tied-first", "tied-second", "last"]


def test_excludes_deployments_that_cannot_stream() -> None:
    router = Router(
        config(
            deployment("single-only", capabilities=[TEXT]),
            deployment("both", capabilities=[TEXT, TEXT_STREAM]),
        )
    )

    selected = router.select(
        InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM)
    )

    assert [d.id for d in selected] == ["both"]


@pytest.mark.parametrize(
    ("request_", "kind"),
    [
        (InferenceRequest("missing", REQUEST.input), ErrorKind.UNKNOWN_MODEL),
        (
            InferenceRequest(MODEL, REQUEST.input, DeliveryMode.STREAM),
            ErrorKind.UNSUPPORTED_CAPABILITY,
        ),
    ],
)
def test_rejects_requests_it_cannot_route(
    request_: InferenceRequest, kind: ErrorKind
) -> None:
    router = Router(config(deployment("single-only")))

    with pytest.raises(GatewayError) as caught:
        router.select(request_)

    assert caught.value.kind == kind
