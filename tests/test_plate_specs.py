"""Unit tests for plate validation rule functions."""

import pytest

from app.services.plate_rules import is_decal_word


@pytest.mark.parametrize(("text", "decal"), [("MH12AB1234", False), ("GOODS CARRIER", True), ("9876543210", True)])
def test_is_decal_word(text, decal):
    assert is_decal_word(text) is decal
