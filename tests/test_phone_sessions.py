import pytest

from phone_sessions import PhoneSessionError, PhoneSessionStore


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_code_is_six_letters_and_only_one_phone_can_join():
    store = PhoneSessionStore()
    code = store.create()

    assert len(code) == 6
    assert code.isalpha()
    assert code.isupper()

    store.join(code.lower(), "phone-a")
    with pytest.raises(PhoneSessionError, match="another phone"):
        store.join(code, "phone-b")


def test_phone_can_publish_a_report_and_host_can_read_it():
    store = PhoneSessionStore()
    code = store.create()
    store.join(code, "phone-a")

    result = store.publish_result(
        code,
        "phone-a",
        {
            "diagnosis": "Tomato - Late blight",
            "confidence": "85.00%",
            "severity": "Medium",
            "routing": "Caution",
        },
        b"%PDF-1.4 test report",
    )

    snapshot = store.get(code)
    assert snapshot.phone_connected
    assert snapshot.result == result
    assert snapshot.result.report_pdf.startswith(b"%PDF-")


def test_expired_code_and_closed_code_cannot_be_used():
    clock = FakeClock()
    store = PhoneSessionStore(ttl_seconds=60, clock=clock)
    code = store.create()
    clock.now += 60

    with pytest.raises(PhoneSessionError, match="invalid or has expired"):
        store.join(code, "phone-a")

    active_code = store.create()
    assert store.close(active_code)
    with pytest.raises(PhoneSessionError, match="invalid or has expired"):
        store.get(active_code)


def test_non_pdf_report_is_rejected():
    store = PhoneSessionStore()
    code = store.create()
    store.join(code, "phone-a")

    with pytest.raises(ValueError, match="valid PDF"):
        store.publish_result(
            code,
            "phone-a",
            {
                "diagnosis": "Tomato - Late blight",
                "confidence": "85.00%",
                "severity": "Medium",
                "routing": "Caution",
            },
            b"not a PDF",
        )
