"""Unit tests for plate validation rule functions."""

from app.services.plate_rules.parser import is_valid_plate_format, is_valid_state_prefix
from app.services.plate_rules.resolver import is_non_decal


def test_is_non_decal():
    assert is_non_decal("MH12AB1234") is True
    assert is_non_decal("GOODS CARRIER") is False
    assert is_non_decal("9876543210") is False


def test_is_valid_state_prefix():
    assert is_valid_state_prefix("DL01AB1234") is True
    assert is_valid_state_prefix("RJ09GA0165") is True
    assert is_valid_state_prefix("ZZ01AB1234") is False
    assert is_valid_state_prefix("A") is False


def test_is_valid_plate_format():
    assert is_valid_plate_format("DL01AB1234") is True
    assert is_valid_plate_format("RJ09GA0165") is True
    assert is_valid_plate_format("INVALID123") is False
