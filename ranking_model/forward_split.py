"""A reproducible final ID-window holdout for prescription-group validation."""


def forward_split(labels):
    """Use the last 12% of labeled IDs and purge their complete herb sets."""
    ordered = sorted(labels)
    boundary = len(ordered) * 88 // 100
    held = ordered[boundary:]
    excluded = {tuple(sorted(labels[u])) for u in held}
    train = [u for u in ordered[:boundary] if tuple(sorted(labels[u])) not in excluded]
    return train, held


def forward_calibration_split(labels):
    """Hold out calibration prescription groups inside the pre-tail source."""
    from multistage import group_folds

    source, _ = forward_split(labels)
    return group_folds(source, labels, (0.86, 0.14), 9471)
