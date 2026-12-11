"""Native libraries some tests need, and skipping where one can't load.

pipecat's Tavus transport (and the Avatar stages built on it) imports
`daily`, whose Linux arm64 wheel needs a newer libgcc than Debian bookworm
ships (`undefined symbol: __arm_tpidr2_save`). The software factory's sandbox
runs Linux arm64 on an Apple Silicon Mac, so there those tests skip, saying
why; CI (x86) runs them. A `daily` that isn't installed at all is not skipped:
that is a broken environment, and the tests fail as they would.
"""

import functools

import pytest


@functools.cache
def daily_unloadable() -> str | None:
    """Why `daily` is installed but can't load here, or None when it loads."""
    try:
        import daily  # noqa: F401
    except ModuleNotFoundError:
        return None
    except ImportError as error:
        return f"daily is installed but its native library can't load here ({error}); CI runs this"
    return None


def skip_without_daily(*, module: bool = False) -> None:
    """Skip the test (or, with `module`, the whole file) when `daily` can't load."""
    reason = daily_unloadable()
    if reason is not None:
        pytest.skip(reason, allow_module_level=module)
