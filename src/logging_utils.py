"""
Structured application logging with secret redaction.

`get_logger(__name__)` returns a standard library logger. The first call
configures the "docanswer" logger tree once: text or JSON lines on stderr
(LOG_FORMAT), level from LOG_LEVEL, and a filter that masks credentials so
an exception message that happens to echo a header or key never reaches
the logs.
"""
import json
import logging
import os
import re
import sys
import time

from . import config

ROOT_LOGGER = "docanswer"

# Common key shapes: Groq (gsk_), Google (AIza), Tavily (tvly-), HuggingFace
# (hf_), OpenAI/Anthropic style (sk-), and bearer tokens.
_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"tvly-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{10,}"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret)[\"']?\s*[:=]\s*[\"']?)[^\s\"',;]{6,}"),
]
REDACTED = "[REDACTED]"


def redact(text: str) -> str:
    """Mask configured secret values and anything shaped like an API key."""
    if not text:
        return text
    for var in config.SECRET_ENV_VARS:
        value = os.getenv(var)
        if value and len(value) >= 6:
            text = text.replace(value, REDACTED)
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            record.fields = {k: redact(v) if isinstance(v, str) else v for k, v in fields.items()}
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict) and fields:
            base += " " + " ".join(f"{k}={v}" for k, v in fields.items())
        if record.exc_info and "Traceback" in base:
            base = redact(base)
        return base


_configured = False


def configure_logging(force: bool = False):
    global _configured
    if _configured and not force:
        return
    logger = logging.getLogger(ROOT_LOGGER)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    if config.LOG_FORMAT == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(TextFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    level = config.LOG_LEVEL if config.LOG_LEVEL in logging._nameToLevel else "INFO"
    logger.setLevel(level)
    logger.propagate = False
    _configured = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    short = name.split(".")[-1]
    return logging.getLogger(f"{ROOT_LOGGER}.{short}")


def log_event(logger: logging.Logger, msg: str, level: int = logging.INFO, **fields):
    """Log a message with structured key/value fields."""
    logger.log(level, msg, extra={"fields": fields})
