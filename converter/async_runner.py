"""Thread-local reusable asyncio event loop.

`asyncio.run()` creates and closes a new loop for every call. In the generator
and the editor reprocess worker that happened once per scene / per refined
scene, tearing down the loop (and any executor attached to it) every time.
This helper keeps one loop alive per thread and reuses it.
"""

import asyncio
import threading

_local = threading.local()


def run(coro):
    """Run a coroutine on this thread's persistent event loop."""
    loop = getattr(_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _local.loop = loop
    return loop.run_until_complete(coro)


def get_loop() -> asyncio.AbstractEventLoop:
    loop = getattr(_local, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _local.loop = loop
    return loop


def close_thread_loop() -> None:
    """Close the current thread's loop (tests / clean shutdown)."""
    loop = getattr(_local, "loop", None)
    if loop is not None and not loop.is_closed():
        loop.close()
    _local.loop = None
