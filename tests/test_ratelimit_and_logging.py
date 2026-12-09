"""Rate limiting for the public demo and secret redaction in logs."""
import io
import json
import logging

import pytest

from src import config, logging_utils
from src.ratelimit import SlidingWindowRateLimiter


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_rate_limiter_allows_up_to_limit_then_blocks_until_window_passes():
    clock = FakeClock()
    rl = SlidingWindowRateLimiter(3, 60, clock=clock)
    assert [rl.check("ip")[0] for _ in range(3)] == [True, True, True]
    allowed, retry_after = rl.check("ip")
    assert not allowed and 0 < retry_after <= 60
    assert rl.check("other-ip")[0]  # limits are per key
    clock.t += 61
    assert rl.check("ip")[0]


def test_rate_limiter_rejects_invalid_limit():
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(0)


def test_redact_masks_configured_secrets_and_key_shapes(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-abcdefghijklmnop")
    text = ("calling with key tvly-abcdefghijklmnop and gsk_ABCDEFGHIJKLMNOP1234 "
            "and AIzaSyA1234567890abcdefghijk api_key=hunter2hunter2")
    out = logging_utils.redact(text)
    for secret in ("tvly-abcdefghijklmnop", "gsk_ABCDEFGHIJKLMNOP1234", "AIzaSyA1234567890abcdefghijk",
                   "hunter2hunter2"):
        assert secret not in out
    assert logging_utils.REDACTED in out


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_log_records_are_redacted_in_both_formats(monkeypatch, fmt):
    monkeypatch.setattr(config, "LOG_FORMAT", fmt)
    logging_utils.configure_logging(force=True)
    logger = logging_utils.get_logger("test")
    stream = io.StringIO()
    handler = logging.getLogger(logging_utils.ROOT_LOGGER).handlers[0]
    handler.setStream(stream)
    logging_utils.log_event(logger, "provider error gsk_ABCDEFGHIJKLMNOP1234", user="u1")
    out = stream.getvalue()
    assert "gsk_ABCDEFGHIJKLMNOP1234" not in out and "user" in out
    if fmt == "json":
        assert json.loads(out.strip())["user"] == "u1"
    monkeypatch.setattr(config, "LOG_FORMAT", "text")
    logging_utils.configure_logging(force=True)
