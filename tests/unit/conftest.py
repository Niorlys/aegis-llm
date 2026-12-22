from asyncio import AbstractEventLoop
from collections.abc import Callable, Mapping

from virtual_time import VirtualTimeLoop


def pytest_asyncio_loop_factories() -> Mapping[str, Callable[[], AbstractEventLoop]]:
    """Run async unit tests on virtual time. Tests elsewhere use a real loop."""
    return {"virtual_time": VirtualTimeLoop}
