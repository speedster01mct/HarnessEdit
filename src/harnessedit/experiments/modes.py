"""Four execution modes; objective and memory origin are independent."""
MODES = ("direct", "cold-frozen", "warm-frozen", "warm-online")
WARM_MODES = ("warm-frozen", "warm-online")
QUALITY = "warm-online-quality"
FULL = "warm-online-full"
SUITE_MODES = ("direct", "cold-frozen", "warm-frozen", QUALITY, FULL)


def canonical_mode(mode):
    return {QUALITY: "warm-online", FULL: "warm-online", "no-cost": "warm-online"}.get(mode, mode)


def routing_objective(mode):
    return "quality" if mode in {QUALITY, "no-cost"} else "full"


def is_online_mode(mode):
    return canonical_mode(mode) in {"warm-online", "cold-online"}


def method_label(mode, objective="full", *, transfer=False):
    if mode == "warm-online":
        return f"warm-online-{objective}"
    return "warm-frozen-transfer" if mode == "warm-frozen" and transfer else mode
