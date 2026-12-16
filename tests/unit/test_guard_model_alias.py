"""Guard retirement of the SenseVoice alias stored in PureSubs."""

import pytest

from src.core.model_registry import RetiredModelError, lookup


def test_stored_sensevoice_alias_is_rejected_as_retired() -> None:
    with pytest.raises(RetiredModelError, match="Model 'sensevoice-small' was retired"):
        lookup("sensevoice-small")
