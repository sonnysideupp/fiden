"""Personal data and secrets never reach the model; replies keep the real values."""

import pytest

from fiden.llm import FunctionChat
from fiden.redact import RedactingChat, Redactor

# all fake: test card numbers, a reserved phone range, made-up keys
TEXT = (
    "Customer ava.lee+vip@example.com (alt AVA.LEE+VIP@example.com) called from (555) 123-4567 and "
    "+44 20 7946 0958 about card 4111 1111 1111 1111, SSN 123-45-6789, from 203.0.113.7. "
    "Header: Authorization: Bearer abcdefghijklmnop1234567890. key sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUV "
    "and ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789. jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.sig_abcdefgh123"
)
NOT_PII = (
    "Order 1234 5678 9012 3456 (fails Luhn) placed 2022-04-15 at 10:00:01, ts 1798331247.8394072, "
    "salary 142000, refund $1,234.50 for o1, version 3.12, 25 rows."
)


def test_redacts_each_kind_and_restores():
    r = Redactor()
    out = r.redact(TEXT)
    for secret in [
        "ava.lee",
        "555) 123",
        "7946",
        "4111",
        "123-45-6789",
        "203.0.113.7",
        "abcdefghijklmnop",
        "sk-ant",
        "ghp_",
        "eyJ",
    ]:
        assert secret not in out, secret
    assert out.count("<email_1>") == 1 and "<email_2>" in out  # different spellings are different values
    assert {"<phone_1>", "<phone_2>", "<card_1>", "<ssn_1>", "<ip_1>", "<secret_1>", "<secret_3>"} <= set(
        __import__("re").findall(r"<[a-z]+_\d+>", out)
    )
    assert r.restore(out) == TEXT
    assert r.found == {"secret": 4, "email": 2, "card": 1, "ssn": 1, "phone": 2, "ip": 1}


def test_leaves_ordinary_numbers_alone():
    assert Redactor().redact(NOT_PII) == NOT_PII


def test_same_value_same_placeholder_and_private_keys():
    r = Redactor(["email", "secret"])
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEow\nabc\n-----END RSA PRIVATE KEY-----"
    assert r.redact("a@b.co then a@b.co") == "<email_1> then <email_1>"
    assert r.redact(f"key:\n{pem}\nok") == "key:\n<secret_1>\nok"


def test_extra_patterns_and_unknown_kinds():
    assert Redactor([], extra={"account": r"ACC-\d{8}"}).redact("acct ACC-12345678") == "acct <account_1>"
    with pytest.raises(ValueError, match="unknown redaction kinds"):
        Redactor(["passport"])


def test_redacting_chat_never_sends_pii_and_restores_the_reply():
    sent = []

    def model(messages):
        sent.append(messages)
        return '{"facts": ["refund sent to <email_1>"], "phone": "<phone_1>"}'

    chat = RedactingChat(FunctionChat(model))
    reply = chat.complete(
        [
            {"role": "system", "content": "You draft tests."},
            {"role": "user", "content": "ava@example.com, 555-123-4567"},
        ]
    )
    assert sent[0][1]["content"] == "<email_1>, <phone_1>" and sent[0][0]["content"] == "You draft tests."
    assert reply == '{"facts": ["refund sent to ava@example.com"], "phone": "555-123-4567"}'
    assert chat.redacted == {"email": 1, "phone": 1}


# every value below is fake: made-up keys and passwords in the shapes real ones have. Key prefixes
# are joined at run time so no key-shaped literal sits in the repo for secret scanners to flag.
_STRIPE, _RESTRICTED, _GITLAB = "sk_" + "live_", "rk_" + "test_", "glp" + "at-"
_WEBHOOK = "whs" + "ec_"  # a Stripe webhook signing secret: whsec_ and 32 characters, no live/test part


@pytest.mark.parametrize(
    "text, kept, gone",
    [
        (f"stripe key {_STRIPE}51FAKEFAKEFAKEFAKEFAKE00 in env", "stripe key ", f"{_STRIPE}51FAKE"),
        (f"restricted {_RESTRICTED}FAKEFAKEFAKEFAKEFAKE11", "restricted ", _RESTRICTED),
        (f"gitlab {_GITLAB}FAKEfakeFAKEfake12345", "gitlab ", _GITLAB),
        (f"signing key {_WEBHOOK}FakeFakeFakeFake0123456789abcdEF set", "signing key ", _WEBHOOK),
        (f"STRIPE_WEBHOOK_SECRET={_WEBHOOK}FAKEfake0123456789FAKEfake", "STRIPE_WEBHOOK_SECRET=", _WEBHOOK),
        ("Authorization: Basic ZmFrZXVzZXI6ZmFrZXBhc3M=", "Authorization: ", "ZmFrZXVzZXI6"),
        ("password=n0t-a-real-pass&next=1", "password=", "n0t-a-real-pass"),
        ("api_key: 0123456789abcdef0123456789abcdef", "api_key: ", "0123456789abcdef"),
        ('{"client_secret": "fake-secret-value-9"}', '{"client_secret": "', "fake-secret-value-9"),
    ],
)
def test_more_secret_shapes_are_redacted_and_restored(text, kept, gone):
    r = Redactor()
    out = r.redact(text)
    assert gone not in out and out.startswith(kept) and "<secret_1>" in out
    assert r.restore(out) == text


def test_a_urls_password_is_a_secret_not_an_email():
    r = Redactor()
    text = "connect to https://user:pa55word@db.example.com/app"
    out = r.redact(text)
    assert out == "connect to https://user:<secret_1>@db.example.com/app"  # was user:<email_1>
    assert r.restore(out) == text


def test_secrets_are_found_before_emails_whatever_order_the_kinds_are_listed_in():
    out = Redactor(["email", "secret"]).redact("postgres://app:fakepass99@db.example.com/x")
    assert out == "postgres://app:<secret_1>@db.example.com/x"


def test_words_near_secret_field_names_are_left_alone():
    prose = "The token count is 5; a password: is required; see the api_key docs."
    assert Redactor().redact(prose) == prose
