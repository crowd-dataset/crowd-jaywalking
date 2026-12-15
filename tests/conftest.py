"""Tests run on made-up data, so the rules of the final data (configs/final_rules.json, in force) are switched off
for them through the environment variable; a test that checks the rules sets or removes the variable itself."""
import pytest


@pytest.fixture(autouse=True)
def _final_rules_off(monkeypatch):
    monkeypatch.setenv("CROWD_FINAL_RULES", "off")
