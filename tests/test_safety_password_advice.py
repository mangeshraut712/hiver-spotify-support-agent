"""Regression tests: self-service password guidance is not a credential request."""

from __future__ import annotations

import pytest

from spotify_agent.safety import asks_for_secret, is_unsafe_support_text, sanitize_model_reply


@pytest.mark.parametrize(
    "text",
    [
        "You can reset your password from Settings.",
        "Reset your password at spotify.com/reset.",
        "Please change your password after logging in.",
        "To update your password, open Account Settings.",
        "Recover your password from the login screen.",
    ],
)
def test_self_service_password_advice_is_safe(text: str) -> None:
    assert asks_for_secret(text) is False
    assert is_unsafe_support_text(text) is False
    assert sanitize_model_reply(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Please send us your password to check the account.",
        "Please reply with your password and email address.",
        "Send your password to continue.",
    ],
)
def test_password_disclosure_requests_are_still_blocked(text: str) -> None:
    assert asks_for_secret(text) is True
    assert sanitize_model_reply(text) is None


def test_safe_advice_does_not_mask_a_disclosure_request() -> None:
    text = "Please send us your password to reset your password."
    assert asks_for_secret(text) is True
    assert sanitize_model_reply(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "We reset your password.",
        "You can reset your password from Settings. Further action is required.",
        "Reset your password at an unverified location.",
    ],
)
def test_only_standalone_self_service_guidance_is_exempt(text: str) -> None:
    assert is_unsafe_support_text(text)
    assert sanitize_model_reply(text) is None
