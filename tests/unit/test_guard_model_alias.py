"""Guard the model ID selected by the SenseVoice alias stored in PureSubs."""

from src.core.model_registry import lookup


def test_stored_sensevoice_alias_resolves_to_small_model() -> None:
    assert lookup("sensevoice-small").model_id == "iic/SenseVoiceSmall"
