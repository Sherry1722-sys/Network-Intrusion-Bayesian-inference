import pytest
from src.bayesian_engine import update_risk

def test_no_evidence_returns_prior():
    posterior, details = update_risk(0.2, [])
    assert posterior == pytest.approx(0.2)
    assert details == []

def test_positive_evidence_increases_risk():
    posterior, _ = update_risk(0.2, ["failed_logins"])
    assert posterior > 0.2

def test_multiple_evidence_increases_more():
    one, _ = update_risk(0.2, ["failed_logins"])
    two, _ = update_risk(0.2, ["failed_logins", "traffic_spike"])
    assert two > one

def test_invalid_prior_rejected():
    with pytest.raises(ValueError):
        update_risk(1.0, [])

def test_unknown_signal_rejected():
    with pytest.raises(KeyError):
        update_risk(0.2, ["not_a_signal"])
