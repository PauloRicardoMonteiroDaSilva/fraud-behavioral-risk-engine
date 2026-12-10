import hashlib
import hmac
import re

CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_token(value: str) -> str:
    """Remove caracteres de controle para mitigar Log Forging (CWE-117)."""
    return CONTROL_CHARS_RE.sub("", value).strip()


def pseudonymize_pii(identifier: str, secret_key: str) -> str:
    """Gera pseudônimo criptográfico determinístico via HMAC-SHA256 (LGPD)."""
    clean_id = sanitize_token(identifier)
    return hmac.new(
        secret_key.encode("utf-8"),
        clean_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def deduplicate_transactions(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Filtra transações repetidas pelo tx_id para impedir inflação artificial de histórico."""
    seen_ids: set[str] = set()
    unique: list[dict[str, object]] = []
    for item in records:
        tx_id = str(item.get("tx_id", ""))
        if tx_id and tx_id in seen_ids:
            continue
        if tx_id:
            seen_ids.add(tx_id)
        unique.append(item)
    return unique