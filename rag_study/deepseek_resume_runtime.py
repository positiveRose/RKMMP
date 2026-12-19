"""Allow an explicitly registered judge-only transition between frozen versions.

The distribution contains no legacy plan IDs or local source manifests.
"""
PLANS = set()
BEFORE = {}
AFTER = {}


def permits_frozen_judge(plan, current):
    sources = current["source_sha256"]
    if plan["experiment_id"] not in PLANS or any(sources.get(name) != sha for name, sha in AFTER.items()):
        return False
    before_fix = current | {"source_sha256": sources | BEFORE}
    return before_fix == plan["runtime"]
