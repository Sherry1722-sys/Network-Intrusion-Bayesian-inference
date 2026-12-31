import pytest
from src.bayesian_engine import update_risk, risk_level

def test_no_evidence_returns_prior():
    posterior, details = update_risk(0.2, [])
    assert posterior == pytest.approx(0.2)
    assert details == []

def test_positive_evidence_increases_risk():
    posterior, details = update_risk(0.2, ["failed_logins"])
    assert posterior > 0.2
    assert details[0]["Category"] == "Identity"

def test_more_positive_evidence_increases_posterior():
    one, _ = update_risk(0.2, ["failed_logins"])
    two, _ = update_risk(0.2, ["failed_logins", "traffic_spike"])
    assert two > one

def test_duplicate_evidence_is_counted_once():
    one, _ = update_risk(0.2, ["failed_logins"])
    duplicate, details = update_risk(0.2, ["failed_logins", "failed_logins"])
    assert duplicate == pytest.approx(one)
    assert len(details) == 1

def test_invalid_prior_rejected():
    with pytest.raises(ValueError):
        update_risk(1.0, [])

def test_unknown_signal_rejected():
    with pytest.raises(KeyError):
        update_risk(0.2, ["not_a_signal"])

def test_risk_classification():
    assert risk_level(0.2) == "Low"
    assert risk_level(0.5) == "Moderate"
    assert risk_level(0.9) == "High"
