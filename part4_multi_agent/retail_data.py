"""Small, fixed retail dataset shared by the Part 4 examples.

Weekly units by retailer, oldest week first. Northwind's last week is the
same 30.6% drop used in Part 3, so the series stays consistent.
"""

WEEKLY_UNITS = {
    "northwind": [3170, 2980, 3410, 2210],
    "contoso": [1200, 1180, 1250, 1240],
    "fabrikam": [860, 900, 880, 610],
}

# Retailers whose data-sharing agreement forbids store-level detail in reports.
RESTRICTED_RETAILERS = {"fabrikam"}

# Store-level units for the latest week, used by the swarm example.
# Two stores have real drops (S03, S09). Everything else is within normal range.
STORE_UNITS_LATEST = {
    "S01": 410, "S02": 395, "S03": 120, "S04": 402, "S05": 388, "S06": 415,
    "S07": 399, "S08": 391, "S09": 140, "S10": 405, "S11": 397, "S12": 409,
}
STORE_UNITS_BASELINE = {store: 400 for store in STORE_UNITS_LATEST}


def change_vs_prior_avg_pct(series: list[int]) -> float:
    """Percent change of the last value against the average of the ones before it."""
    *prior, latest = series
    baseline = sum(prior) / len(prior)
    return round((latest - baseline) / baseline * 100, 1)
