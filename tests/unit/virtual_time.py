"""An event loop whose clock moves only when every task is waiting."""

import asyncio
import selectors


class _SkippingSelector(selectors.DefaultSelector):
    """Jumps to the next timer instead of sleeping until it is due."""

    def __init__(self) -> None:
        super().__init__()
        self.now = 0.0

    def select(
        self, timeout: float | None = None
    ) -> list[tuple[selectors.SelectorKey, int]]:
        events = super().select(0)
        if not events:
            if timeout is None:
                raise RuntimeError("The test is waiting for something that never comes")
            self.now += timeout
        return events


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        self._skipping_selector = _SkippingSelector()
        super().__init__(self._skipping_selector)

    def time(self) -> float:
        return self._skipping_selector.now

    def advance(self, seconds: float) -> None:
        """Pass time without running other tasks, as blocking code would."""
        self._skipping_selector.now += seconds
