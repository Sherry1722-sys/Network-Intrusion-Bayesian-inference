"""Transparent Bayesian update using illustrative likelihood ratios."""
EVIDENCE = {
    "failed_logins": {"label": "Repeated failed login attempts", "lr": 4.0},
    "traffic_spike": {"label": "Unusual traffic spike", "lr": 3.0},
    "unknown_device": {"label": "Unknown device observed", "lr": 2.5},
    "security_alert": {"label": "Security monitoring alert", "lr": 5.0},
    "port_scan": {"label": "Unexpected port-scan indicator", "lr": 4.5},
    "unusual_dns": {"label": "Unusual DNS activity", "lr": 2.0},
    "off_hours": {"label": "Unexpected off-hours access", "lr": 1.8},
    "privilege_change": {"label": "Unexpected privilege change", "lr": 3.5},
}

def update_risk(prior, observed):
    if not 0 < prior < 1:
        raise ValueError("prior must be between 0 and 1")
    odds = prior / (1 - prior)
    details = []
    for key in observed:
        if key not in EVIDENCE:
            raise KeyError(f"Unknown evidence: {key}")
        lr = EVIDENCE[key]["lr"]
        odds *= lr
        details.append({"Evidence": EVIDENCE[key]["label"], "Illustrative likelihood ratio": lr})
    posterior = odds / (1 + odds)
    return posterior, details
