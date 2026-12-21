"""C1-Original: current-task selection after official Gateway matching."""
import logging

import numpy as np
import torch


def select_concepts(prefix, boundaries, class_order, offset, features, labels, texts):
    """Return candidate IDs in Gateway order, owners (incremental IDs) and aliases."""
    bounds = np.asarray(boundaries)
    if (len(bounds) != len(class_order) + 1 or bounds[0] != 0 or
            bounds[-1] != len(texts) or np.any(np.diff(bounds) < 0) or
            len(set(class_order)) != len(class_order)):
        raise ValueError("Invalid concept boundaries or original class order")
    # DataManager concatenates phrases by original ID in task order. Image labels
    # have already been remapped, so the interval position gives the local ID.
    local = np.repeat(np.arange(len(class_order)), np.diff(bounds))[prefix]
    scores = torch.as_tensor(features).float() @ texts[prefix].float().T
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite PS-CBM activation")
    labels = torch.as_tensor(labels)
    if not torch.equal(labels.unique(), torch.arange(offset, offset + len(class_order))):
        raise ValueError("Missing or misaligned current-task labels")

    valid = torch.zeros(len(prefix), dtype=torch.bool)
    means = torch.zeros(len(prefix))
    for i, original in enumerate(class_order):
        columns = np.flatnonzero(local == i)
        responses = scores[labels == offset + i][:, columns]
        valid[columns] = responses.topk(min(4, len(responses)), dim=0).values.mean(0) >= .20
        means[columns] = responses.mean(0)
        logging.info("C1 original=%s label=%d prefix=%d valid=%d", original, offset+i,
                     len(columns), valid[columns].sum().item())

    positions = valid.nonzero(as_tuple=True)[0].numpy()
    active = torch.nn.functional.normalize(scores[:, positions], dim=0)
    adjacent = (active.T @ active >= .9997).numpy()
    np.fill_diagonal(adjacent, True)
    remaining = np.ones(len(positions), dtype=bool)
    degree = adjacent.sum(axis=1)
    groups = {}
    while remaining.any():
        # First maximum breaks ties by prefix rank. Remove direct neighbors only.
        center = np.argmax(np.where(remaining, degree, -1))
        covered = remaining & adjacent[center]
        members = positions[covered]
        owners = frozenset((local[members] + offset).tolist())
        groups[positions[center]] = (owners, tuple(prefix[members].tolist()))
        remaining[covered] = False
        degree -= adjacent[:, covered].sum(axis=1)

    keep = [j for j, (owners, _) in groups.items() if len(owners) > 1]
    shared = len(keep)
    for i in range(len(class_order)):
        unique = [j for j, (owners, _) in groups.items() if owners == {offset+i}]
        keep.extend(sorted(unique, key=lambda j: (-means[j].item(), j))[:5])
        if not unique:
            logging.warning("C1 label=%d has no exclusive concept", offset+i)
    keep.sort()
    logging.info("C1 prefix=%d valid=%d merged_groups=%d shared=%d added=%d",
                 len(prefix), len(positions), len(groups), shared, len(keep))
    return prefix[keep], [groups[j][0] for j in keep], [groups[j][1] for j in keep]
