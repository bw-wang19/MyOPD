"""Reward interventions, independent of torch/veRL; no gradients or denominators changed.

Matching is local to the reward worker's input shard, in strata
(domain, reward sign, absolute response-position bin). All arms use the same
teacher observations. Caller retains every valid response token in loss reduction.
"""
from __future__ import annotations

from collections import defaultdict
import math
import random

ARMS = ("routed_opd", "routed_binary", "consensus", "random_mask", "eos_protect")


def apply_policy(domain_ratios, other_min, other_max, responses, response_mask,
                 domains, eos_ids, *, arm, epsilon=0.8, seed=42,
                 position_bin_size=256, if_domain="if"):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    if position_bin_size < 1:
        raise ValueError("position_bin_size must be positive")
    eos_ids = frozenset(eos_ids)
    if not eos_ids or any(not isinstance(x, int) or x < 0 for x in eos_ids):
        raise ValueError("Provide nonnegative EOS token IDs")
    rows = len(responses)
    arrays = (domain_ratios, other_min, other_max, response_mask)
    if any(len(x) != rows for x in arrays) or len(domains) != rows:
        raise ValueError("Mismatched batch dimensions")
    baseline, consensus = [], []
    groups = defaultdict(list)
    stats = defaultdict(lambda: defaultdict(int))
    for b, ids in enumerate(responses):
        if any(len(x[b]) != len(ids) for x in arrays):
            raise ValueError("Mismatched response dimensions")
        baseline.append([0.0] * len(ids))
        consensus.append([0.0] * len(ids))
        domain = str(domains[b])
        if domain not in ("math", "code", "if"):
            raise ValueError(f"Unexpected domain: {domain}")
        for t, token in enumerate(ids):
            if not response_mask[b][t]:
                continue
            ell, lo, hi = domain_ratios[b][t], other_min[b][t], other_max[b][t]
            if not all(math.isfinite(x) for x in (ell, lo, hi)):
                raise ValueError("Nonfinite teacher/student log-ratio on a valid token")
            sign = int(ell > 0) - int(ell < 0)
            keep = (sign > 0 and lo > -epsilon) or (sign < 0 and hi < epsilon)
            baseline[b][t] = float(sign)
            consensus[b][t] = float(sign if keep else 0)
            position = t // position_bin_size
            bucket = stats[(domain, position)]
            bucket["valid"] += 1
            bucket["domain_positive"] += sign > 0
            bucket["domain_negative"] += sign < 0
            bucket["domain_tie"] += sign == 0
            bucket["consensus_kept"] += keep
            bucket["vetoed_positive"] += sign > 0 and not keep
            bucket["vetoed_negative"] += sign < 0 and not keep
            is_eos = token in eos_ids
            bucket["sampled_eos"] += is_eos
            bucket["sampled_eos_positive"] += is_eos and sign > 0
            bucket["sampled_eos_positive_vetoed"] += is_eos and sign > 0 and not keep
            bucket["ordinary_positive"] += not is_eos and sign > 0
            bucket["ordinary_positive_vetoed"] += not is_eos and sign > 0 and not keep
            if sign:
                groups[(domain, sign, position)].append((b, t))
    rewards = [row[:] for row in consensus]
    rng = random.Random(int(seed))
    if arm == "routed_binary":
        rewards = [row[:] for row in baseline]
    elif arm == "routed_opd":
        rewards = [[float(x) if response_mask[b][t] else 0.0
                    for t, x in enumerate(row)] for b, row in enumerate(domain_ratios)]
    elif arm == "random_mask":
        rewards = [[0.0] * len(row) for row in responses]
        for group in sorted(groups):
            positions = groups[group]
            count = sum(consensus[b][t] != 0 for b, t in positions)
            for b, t in rng.sample(positions, count):
                rewards[b][t] = baseline[b][t]
    elif arm == "eos_protect":
        # Restore only sampled positive EOS in IF. Donors must be ordinary,
        # positive, originally retained tokens in exactly the same stratum.
        # No cross-bin fallback, no new EOS loss, no extra effective tokens.
        for (domain, sign, position), positions in sorted(groups.items()):
            if domain != if_domain or sign != 1:
                continue
            targets = [(b, t) for b, t in positions
                       if responses[b][t] in eos_ids and consensus[b][t] == 0]
            donors = [(b, t) for b, t in positions
                      if responses[b][t] not in eos_ids and consensus[b][t] == 1]
            count = min(len(targets), len(donors))
            for b, t in rng.sample(targets, count):
                rewards[b][t] = 1.0
            for b, t in rng.sample(donors, count):
                rewards[b][t] = 0.0
            bucket = stats[(domain, position)]
            bucket["eos_restore_candidates"] += len(targets)
            bucket["eos_restored"] += count
            bucket["ordinary_donors_removed"] += count
            bucket["eos_unmatched"] += len(targets) - count
    strata = []
    for (domain, sign, position), positions in sorted(groups.items()):
        before = sum(consensus[b][t] != 0 for b, t in positions)
        after = sum(rewards[b][t] != 0 for b, t in positions)
        if arm in ("random_mask", "eos_protect") and before != after:
            raise AssertionError("Matched-count intervention changed stratum budget")
        strata.append({"domain": domain, "sign": sign, "position_bin": position,
                       "eligible": len(positions), "consensus_kept": before,
                       "actual_kept": after})
    for b, ids in enumerate(responses):
        for t, value in enumerate(rewards[b]):
            if response_mask[b][t]:
                bucket = stats[(str(domains[b]), t // position_bin_size)]
                bucket["actual_kept"] += value != 0
                bucket["actual_eos_positive"] += value > 0 and ids[t] in eos_ids
                bucket["reward_absolute_sum"] += abs(value)
    return rewards, {"arm": arm, "epsilon": epsilon, "seed": int(seed),
                     "position_bin_size": position_bin_size,
                     "matching_unit": "reward-worker input shard",
                     "strata": strata,
                     "buckets": [{"domain": d, "position_bin": p, **dict(v)}
                                 for (d, p), v in sorted(stats.items())]}
