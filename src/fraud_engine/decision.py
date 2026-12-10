from enum import Enum


class RiskAction(str, Enum):
    APPROVE = "APPROVE"
    STEP_UP_MFA = "STEP_UP_MFA"
    BLOCK = "BLOCK"


def determine_risk_action(
    fraud_probability: float,
    drivers: list[str],
    block_threshold: float,
    stepup_threshold: float,
) -> RiskAction:
    """Combina probabilidade calibrada e sinais críticos de Account Takeover."""
    has_ato_combo = (
        "NEW_UNRECOGNIZED_DEVICE" in drivers and "NEW_GEOLOCATION_COUNTRY" in drivers
    )

    if fraud_probability >= block_threshold or (
        fraud_probability >= stepup_threshold and has_ato_combo
    ):
        return RiskAction.BLOCK
    if fraud_probability >= stepup_threshold:
        return RiskAction.STEP_UP_MFA
    return RiskAction.APPROVE