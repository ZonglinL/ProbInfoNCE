import random
from collections import defaultdict, deque

from .config import OPTIMAL


def reference_unique_batches(queries, size, seed, neighbours):
    rng = random.Random(seed)
    references = [query.positives[0] for query in queries]
    order = list(range(len(queries)))
    rng.shuffle(order)
    pending = deque(order)
    available = defaultdict(list)
    for index, reference in enumerate(references):
        available[reference].append(index)
    remaining_neighbours = {}
    batches, batch, batch_refs, used = [], [], set(), set()
    failures = 0
    while pending:
        index = pending.popleft()
        reference = references[index]
        if index in used or reference in batch_refs:
            if index not in used:
                pending.append(index)
            failures += 1
            if failures >= 1024:
                break
            continue
        failures = 0
        batch.append(index)
        batch_refs.add(reference)
        used.add(index)
        available[reference].remove(index)
        if len(batch) < size:
            near = remaining_neighbours.get(reference)
            if near is None:
                near = list(neighbours.get(reference, [])[:OPTIMAL.neighbour_pool])
                remaining_neighbours[reference] = near
            rest = near[32:]
            rng.shuffle(rest)
            for candidate in near[:32] + rest[:32]:
                if candidate in batch_refs or not available[candidate]:
                    continue
                choices = available[candidate].copy()
                rng.shuffle(choices)
                selected = choices[0]
                batch.append(selected)
                batch_refs.add(candidate)
                used.add(selected)
                available[candidate].remove(selected)
                near.remove(candidate)
                if len(batch) == size:
                    break
        if len(batch) == size:
            batches.append(batch)
            batch, batch_refs = [], set()
    if not batches:
        raise ValueError(f"No full batch with {size} distinct satellite references")
    return batches
