"""Deterministic matched-budget corruption suite (random, block, whole-channel).

Preserves the exact subset-sum whole-channel planner and matched-budget random/block
deletion logic audited against all 27 P12 Split-1 reference SHA-256 checksums.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def copy_part(part):
    return {k: v.copy() if k in ["values", "mask"] else v for k, v in part.items()}


def whole_channels(mask, target_rate, rng):
    """Nearest attainable whole-channel count per patient via exact integer bitset subset-sum.

    No channel is partially dropped, and no test label or model prediction is ever used.
    """
    counts = mask.sum(0).astype(int)
    order = rng.permutation(len(counts))
    prefixes = [1]
    for c in order:
        prefixes.append(prefixes[-1] | (prefixes[-1] << int(counts[c])))
    total = int(counts.sum())
    target = int(np.floor(total * target_rate + 0.5))
    attainable = prefixes[-1]
    count = None
    for gap in range(total + 1):
        for candidate in sorted({target - gap, target + gap}):
            if 0 <= candidate <= total and ((attainable >> candidate) & 1):
                count = candidate
                break
        if count is not None:
            break
    remaining = count
    selected = []
    for j in range(len(order) - 1, -1, -1):
        if (prefixes[j] >> remaining) & 1:
            continue
        c = order[j]
        selected.append(int(c))
        remaining -= int(counts[c])
    if remaining:
        raise AssertionError("Subset-sum reconstruction failed.")
    deleted = np.zeros_like(mask, dtype=bool)
    deleted[:, selected] = mask[:, selected].astype(bool)
    return deleted


def removal_plans(part, target_rate, seed):
    """Generate matched-budget random, contiguous block, and whole-channel deletion masks."""
    rng = np.random.default_rng(seed)
    mask = part["mask"]
    plans = {key: np.zeros_like(mask, dtype=bool) for key in ["random", "block", "channel"]}
    for i in range(len(mask)):
        channel = whole_channels(mask[i], target_rate, rng)
        plans["channel"][i] = channel
        k = int(channel.sum())
        observed = np.argwhere(mask[i] == 1)
        if not k:
            continue
        random_indices = rng.choice(len(observed), k, replace=False)
        cell = observed[random_indices]
        plans["random"][i, cell[:, 0], cell[:, 1]] = True
        # Contiguous interval in physical time; at most the two boundary rows are
        # partially removed to enforce identical deleted cell count per patient.
        order = np.lexsort((rng.random(len(observed)), part["time"][i, observed[:, 0]]))
        start = int(rng.integers(0, len(observed) - k + 1))
        cell = observed[order[start : start + k]]
        plans["block"][i, cell[:, 0], cell[:, 1]] = True
    counts = {key: val.sum((1, 2)) for key, val in plans.items()}
    if not all(np.array_equal(counts["channel"], v) for v in counts.values()):
        raise AssertionError("Unmatched deletion counts.")
    return plans


def delete_observations(part, deleted):
    """Synchronously delete values and masks strictly on genuinely observed cells."""
    if np.any(deleted & (part["mask"] == 0)) or np.any(deleted & ~part["valid"][..., None]):
        raise ValueError("Can only delete genuinely observed cells, not padding.")
    result = copy_part(part)
    result["values"][deleted] = 0.0
    result["mask"][deleted] = 0.0
    return result


def planner_part(part):
    return {**part, "valid": part["mask"].any(-1)}


def iter_test_plans(test):
    """Yield all 27 fixed corruption plans (3 modes x 3 rates x 3 repeats)."""
    part = planner_part(test)
    for repeat in range(3):
        for rate in (0.1, 0.3, 0.5):
            seed = 42 + repeat * 10000 + int(rate * 1000)
            for mode, plan in removal_plans(part, rate, seed).items():
                yield f"{mode}:{rate}:{repeat}", rate, repeat, mode, seed, plan


def verify_test_plans(test, split_id=1, synthetic=False, expected_path=None, dataset="p12"):
    """Compute SHA-256 of all 27 plans and verify against reference hashes for P12 Split 1."""
    if expected_path is None:
        expected_path = Path(__file__).resolve().parent / "assets" / "expected_plans_p12_s1.json"
    if not synthetic and dataset == "p12" and split_id == 1 and not Path(expected_path).is_file():
        raise FileNotFoundError("P12 Split 1 reference checksums are required for verification.")
    expected = json.loads(Path(expected_path).read_text()) if Path(expected_path).exists() else {}
    if not synthetic and dataset == "p12" and split_id == 1 and len(expected) != 27:
        raise ValueError("P12 Split 1 requires exactly 27 reference checksums.")
    found = {}
    for key, _, _, _, _, plan in iter_test_plans(test):
        digest = hashlib.sha256(plan.tobytes()).hexdigest()
        if not synthetic and dataset == "p12" and split_id == 1 and expected and digest != expected[key]:
            raise ValueError(f"Fixed test deletion plan mismatch: {key}")
        found[key] = digest
    assert len(found) == 27
    return found
