from __future__ import annotations

from spotify_agent.safety import redact_secrets, sanitize_model_reply


def test_redact_secrets_covers_slack_stripe_and_github_tokens() -> None:
    samples = {
        "whsec_" + "a" * 32: "whsec_",
        "rk_live_" + "a" * 24: "rk_live_",
        "sk_live_" + "b" * 24: "sk_live_",
        "hf_" + "c" * 24: "hf_",
        "https://hooks.slack.com/services/T00/B00/xxx": "hooks.slack.com",
        "github_pat_" + "A" * 22: "github_pat_",
        "xoxb-1234567890-abcdefghij": "xoxb-",
        "xapp-1-A-123-xyzxyzxy": "xapp-",
        "AKIAIOSFODNN7EXAMPLE": "AKIA",
        "AIzaSyD-1234567890abcdefghijklmnopqrst": "AIzaSyD",
    }
    for raw, needle in samples.items():
        redacted = redact_secrets(f"token {raw} end")
        assert needle not in redacted, raw
        assert "[REDACTED]" in redacted


def test_redact_secrets_none_is_empty() -> None:
    assert redact_secrets(None) == ""
    assert "sk-abcdefghijk" not in redact_secrets("sk-abcdefghijk")


def test_redact_secrets_github_token_prefixes() -> None:
    """Verify GitHub token prefixes (ghp, gho, ghu, ghs, ghr) are redacted."""
    prefixes = ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"]
    for prefix in prefixes:
        token = f"{prefix}1234567890abcdef"
        text = f"Commit authorized by {token} in CI"
        redacted = redact_secrets(text)
        assert token not in redacted
        assert "[REDACTED]" in redacted


def test_redact_secrets_bearer_and_env_assignment() -> None:
    """Verify Bearer headers and explicit OPENAI_API_KEY assignments are scrubbed."""
    text1 = "Authorization: Bearer secret_access_token_abcdef12345"
    assert "secret_access_token_abcdef12345" not in redact_secrets(text1)
    assert "[REDACTED]" in redact_secrets(text1)

    text2 = "Set OPENAI_API_KEY = sk-proj-1234567890abcdef before starting"
    assert "sk-proj-1234567890abcdef" not in redact_secrets(text2)
    assert "[REDACTED]" in redact_secrets(text2)


def test_redact_secrets_aws_temporary_credentials() -> None:
    """Verify AWS STS temporary credentials starting with ASIA are redacted."""
    sts_key = "ASIAIOSFODNN7EXAMPLE"
    text = f"AWS session key: {sts_key}"
    redacted = redact_secrets(text)
    assert sts_key not in redacted
    assert "[REDACTED]" in redacted


def test_redact_secrets_env_var_fallback(monkeypatch) -> None:
    """Verify literal OPENAI_API_KEY environment variable value is scrubbed."""
    custom_secret = "my_custom_secret_key_9999"
    monkeypatch.setenv("OPENAI_API_KEY", custom_secret)
    text = f"Configured upstream secret {custom_secret} into client"
    redacted = redact_secrets(text)
    assert custom_secret not in redacted
    assert "[REDACTED]" in redacted


def test_redact_secrets_non_string_types() -> None:
    """Non-string inputs like integers or booleans are safely stringified."""
    assert redact_secrets(42) == "42"
    assert redact_secrets(True) == "True"


def test_redact_secrets_basic_auth() -> None:
    """Verify HTTP Basic credentials are scrubbed the same way as Bearer tokens."""
    text = "Authorization: Basic dXNlcjpwYXNzd29yZA=="
    redacted = redact_secrets(text)
    assert "dXNlcjpwYXNzd29yZA==" not in redacted
    assert redacted == "Authorization: [REDACTED]"


def test_redact_secrets_password_assignments() -> None:
    """Verify password/passwd assignments, including quoted, spaced, and escaped values."""
    samples = (
        "password=hunter2secret",
        'password="hunter2secret"',
        "password='hunter2secret'",
        "password = hunter2secret",
        'password = "hunter2 secret"',
        "passwd: hunter2secret",
        "password: hunter2secret",
        r'password=\"hunter2secret\"',
        '"password": "hunter2secret"',
        r'{"password\":\"hunter2secret\"}',
        "DB_PASSWORD=hunter2secret",
        "user_passwd=hunter2secret",
    )
    for raw in samples:
        redacted = redact_secrets(raw)
        assert "hunter2secret" not in redacted, raw
        assert "hunter2 secret" not in redacted, raw
        assert "[REDACTED]" in redacted, raw

    escaped_value = 'password="hun\\"ter2secret"'
    redacted_escaped = redact_secrets(escaped_value)
    assert "ter2secret" not in redacted_escaped
    assert "[REDACTED]" in redacted_escaped


def test_redact_secrets_url_credentials() -> None:
    """Verify URL userinfo passwords are scrubbed, including empty usernames."""
    samples = {
        "https://user:hunter2@example.com/x": "hunter2",
        "redis://:secretpw@cache:6379": "secretpw",
        "postgres://admin:p%40ss@db.internal:5432/app": "p%40ss",
        "https://user:p@ss@example.com/x": "p@ss",
    }
    for raw, secret in samples.items():
        redacted = redact_secrets(raw)
        assert secret not in redacted, raw
        assert "[REDACTED]" in redacted, raw


def test_redact_secrets_nearby_unchanged_cases() -> None:
    """Bearer redaction stays stable, and ordinary password prose is left alone."""
    assert redact_secrets("Authorization: Bearer abcdefgh12345") == "Authorization: [REDACTED]"
    assert redact_secrets("reset your password here") == "reset your password here"
    assert redact_secrets("https://example.com/x") == "https://example.com/x"
    assert redact_secrets("user@example.com") == "user@example.com"
    assert redact_secrets("basic troubleshooting") == "basic troubleshooting"
    assert redact_secrets("Try basic settings first.") == "Try basic settings first."
    assert sanitize_model_reply("Try basic troubleshooting steps first.") == (
        "Try basic troubleshooting steps first."
    )

