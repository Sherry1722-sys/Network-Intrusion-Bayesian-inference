"""Explainable Bayesian risk engine using illustrative likelihood ratios.

These values are demonstration assumptions, not empirical UNSW-NB15 estimates.
"""
EVIDENCE = {
    "failed_logins": {"label": "Repeated failed logins", "category": "Identity", "lr": 4.0, "description": "Multiple authentication failures in a short period."},
    "unknown_device": {"label": "Unrecognized device", "category": "Identity", "lr": 2.5, "description": "A device not present in the known asset inventory."},
    "privilege_change": {"label": "Unexpected privilege change", "category": "Identity", "lr": 3.5, "description": "A permission or role change outside the expected workflow."},
    "traffic_spike": {"label": "Unusual traffic spike", "category": "Network", "lr": 3.0, "description": "Traffic volume differs materially from its baseline."},
    "port_scan": {"label": "Port-scan indicator", "category": "Network", "lr": 4.5, "description": "Monitoring indicates unusual connection probing."},
    "unusual_dns": {"label": "Unusual DNS activity", "category": "Network", "lr": 2.0, "description": "DNS requests differ from the normal environment profile."},
    "security_alert": {"label": "Correlated security alert", "category": "Monitoring", "lr": 5.0, "description": "A security control has raised a relevant alert."},
    "off_hours": {"label": "Unexpected off-hours access", "category": "Behaviour", "lr": 1.8, "description": "Access occurred outside the account's normal pattern."},
    "data_transfer": {"label": "Unusual outbound data volume", "category": "Behaviour", "lr": 3.2, "description": "Outbound transfer volume differs from the expected baseline."},
    "endpoint_warning": {"label": "Endpoint protection warning", "category": "Monitoring", "lr": 4.2, "description": "An endpoint security tool reported suspicious behaviour."},
    "geo_anomaly": {"label": "Unusual sign-in location", "category": "Behaviour", "lr": 2.2, "description": "A sign-in location is atypical for the account."},
    "service_change": {"label": "Unexpected service configuration change", "category": "System", "lr": 2.8, "description": "A system service configuration changed unexpectedly."},
}

PRESETS = {
    "Routine activity": [],
    "Authentication anomaly": ["failed_logins", "unknown_device", "off_hours"],
    "Network anomaly": ["traffic_spike", "port_scan", "unusual_dns"],
    "Multiple monitoring alerts": ["security_alert", "endpoint_warning", "data_transfer"],
}

def risk_level(probability, medium=0.35, high=0.75):
    if probability >= high:
        return "High"
    if probability >= medium:
        return "Moderate"
    return "Low"

def update_risk(prior, observed):
    """Return posterior probability and a transparent per-signal explanation."""
    if not 0 < prior < 1:
        raise ValueError("prior must be strictly between 0 and 1")
    odds = prior / (1 - prior)
    details = []
    seen = set()
    for key in observed:
        if key not in EVIDENCE:
            raise KeyError(f"Unknown evidence: {key}")
        if key in seen:
            continue
        seen.add(key)
        item = EVIDENCE[key]
        odds_before = odds
        odds *= item["lr"]
        details.append({
            "Evidence": item["label"],
            "Category": item["category"],
            "Likelihood ratio (illustrative)": item["lr"],
            "Description": item["description"],
            "Odds before": odds_before,
            "Odds after": odds,
        })
    posterior = odds / (1 + odds)
    return posterior, details
