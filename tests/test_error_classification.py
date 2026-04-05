from acty_openai.executor import OpenAIErrorCategory, classify_openai_error


class DummyError(Exception):
    def __init__(self, status_code: int | None = None, message: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code


def test_classify_openai_error_status_codes() -> None:
    assert classify_openai_error(DummyError(status_code=401)) is OpenAIErrorCategory.FATAL
    assert classify_openai_error(DummyError(status_code=403)) is OpenAIErrorCategory.FATAL
    assert classify_openai_error(DummyError(status_code=429)) is OpenAIErrorCategory.TRANSIENT
    assert classify_openai_error(DummyError(status_code=503)) is OpenAIErrorCategory.TRANSIENT


def test_classify_openai_error_message_fallbacks() -> None:
    assert classify_openai_error(DummyError(message="rate limit exceeded")) is OpenAIErrorCategory.TRANSIENT
    assert classify_openai_error(DummyError(message="authentication failed")) is OpenAIErrorCategory.FATAL
