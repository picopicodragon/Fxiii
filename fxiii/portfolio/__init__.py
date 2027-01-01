"""Currency forecasts and paper accounting. There is no order transport."""

VERSION = "currency-portfolio-1"
CURRENCIES = ("AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NZD", "USD")
ANCHORS = tuple(c + "JPY" for c in CURRENCIES if c != "JPY")
# Intersection of the research universe and directly listed Rakuten MT4 instruments.
SYMBOLS = tuple(sorted(ANCHORS + (
    "EURUSD", "GBPUSD", "AUDUSD", "NZDUSD", "USDCHF", "GBPCHF", "EURGBP",
    "EURCHF", "AUDCHF", "NZDCHF", "AUDNZD", "USDCAD", "EURAUD", "GBPAUD",
)))
ARMS = ("ridge", "momentum", "permuted", "cash")
