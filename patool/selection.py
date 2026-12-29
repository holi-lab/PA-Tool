"""Stages 2 and 3: score candidate names and give every component a distinct one."""

import heapq

from Levenshtein import distance


def peakedness(candidates, alpha):
    """For each candidate, count the others within the edit distance tau = alpha * longest candidate."""
    tau = alpha * max(map(len, candidates))
    # Every candidate is within tau of itself.
    return [sum(distance(name, other) <= tau for other in candidates) - 1 for name in candidates]


def rank_names(component, alpha):
    """Return (name, score) pairs, the selected name first and its alternatives after it."""
    reference, candidates = component["reference"], component["candidates"]
    if not candidates:
        return [(reference or component["name"], 0)]
    scores = dict(zip(candidates, peakedness(candidates, alpha)))
    best = max(scores.values())
    # Ties go to the name closest to the greedy answer.
    selected = min((name for name in scores if scores[name] == best), key=lambda name: distance(name, reference))
    others = sorted((name for name in scores if name != selected), key=lambda name: -scores[name])
    return [(name, scores[name]) for name in (selected, *others)]


def select_names(components, alpha):
    """Add "new_name" and "score" to every component. All new names differ, also when case is ignored.

    If several components want a name, the one with the highest score gets it and the others
    try their next candidate. A component that runs out of candidates keeps its original name.
    """
    taken = set()
    rankings = [rank_names(component, alpha) for component in components]
    selected = [None] * len(components)
    queue = [(-ranking[0][1], index, 0) for index, ranking in enumerate(rankings)]
    heapq.heapify(queue)
    while queue:
        _, index, position = heapq.heappop(queue)
        name, score = rankings[index][position]
        if name.lower() not in taken:
            taken.add(name.lower())
            selected[index] = (name, score)
        elif position + 1 < len(rankings[index]):
            heapq.heappush(queue, (-rankings[index][position + 1][1], index, position + 1))

    for index, component in enumerate(components):
        if selected[index] is None:
            name, suffix = component["name"], 0
            while name.lower() in taken:
                suffix += 1
                name = f"{component['name']}_{suffix}"
            taken.add(name.lower())
            selected[index] = (name, 0)
    return [{**component, "new_name": name, "score": score}
            for component, (name, score) in zip(components, selected)]
