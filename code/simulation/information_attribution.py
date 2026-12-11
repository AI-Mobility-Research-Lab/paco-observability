"""Reference-conditioned, disjoint information attribution for arbitrary sets.

For nonnested onboard comparisons, the disjoint categories use B union U and
report B minus U separately. The net observability increment is gain minus loss;
it must not be called recoverable information unless loss is zero. The partition
retains the baseline information. Actual replacement cooperation U union I is
reported separately from retained cooperation B union U union I.
"""
from __future__ import annotations
import math


def attribute_information(reference, baseline, upgrade, infrastructure, weights=None):
    """Return a retained-baseline partition and explicit cooperative rates.

    ``rates.cooperative`` means replacement cooperation U union I. It equals
    ``cooperative_retained`` only when B is included in U union I. In a nonnested
    comparison, replacement_infrastructure_gain includes baseline information
    recovered by I after it was lost from U; the disjoint infrastructure category
    excludes B and therefore is a different quantity. No distinction is needed
    for the empirical nested B-subset-U case.
    """
    r, b, u, i = map(frozenset, (reference, baseline, upgrade, infrastructure))
    if not (b | u | i) <= r:
        raise ValueError('all information sets must be subsets of the reference')
    categories = {'baseline': b, 'onboard_recoverable': u - b,
                  'infrastructure_complementary': i - (b | u),
                  'unobserved': r - (b | u | i)}
    lost = b - u
    n = len(r)
    weights = {key: 1.0 for key in r} if weights is None else dict(weights)
    if set(weights) != r or any(not math.isfinite(v) or v < 0 for v in weights.values()):
        raise ValueError('weights must be finite, nonnegative, and defined on the same reference')
    total = math.fsum(weights.values())
    if n and not total:
        raise ValueError('a nonempty reference must have positive total weight')
    mass = lambda values: math.fsum(weights[key] for key in values)
    rates = {key: mass(value) / total if total else None for key, value in categories.items()}
    rates.update(upgrade=mass(u) / total if total else None,
                 cooperative=mass(u | i) / total if total else None,
                 cooperative_replacement=mass(u | i) / total if total else None,
                 cooperative_retained=mass(b | u | i) / total if total else None,
                 replacement_infrastructure_gain=mass(i - u) / total if total else None,
                 lost=mass(lost) / total if total else None,
                 net_onboard_increment=(mass(u) - mass(b)) / total if total else None)
    return {'sets': categories, 'lost_set': lost, 'rates': rates,
            'counts': {key: len(value) for key, value in categories.items()},
            'n_reference': n, 'total_reference_weight': total, 'nested': not lost}


def task_information(objects, units, predicate='all'):
    """Lift visible objects to task units with monotone AND or OR predicates.

    Units map unit ID to a nonempty collection of reference object IDs. Identical
    units and support must be used for every configuration. Empty units are
    rejected rather than becoming vacuously observable under AND.
    """
    if predicate not in {'all', 'any'}:
        raise ValueError('predicate must be all or any')
    objects = frozenset(objects)
    selected = set()
    for unit_id, members in units.items():
        members = frozenset(members)
        if not members:
            raise ValueError('task units must be nonempty')
        if (members <= objects) if predicate == 'all' else bool(members & objects):
            selected.add(unit_id)
    return selected


def cooperative_task_information(onboard_objects, infrastructure_objects, units, predicate='all'):
    """Apply a task predicate AFTER combining object-level sensing information.

    AND does not distribute over union: U={a}, I={b} can complete task {a,b}
    jointly although neither source completes it alone. ``joint_only`` reports
    this source-complementarity effect; it is a subset of ``complementary``.
    """
    u, i = frozenset(onboard_objects), frozenset(infrastructure_objects)
    onboard = task_information(u, units, predicate)
    infrastructure = task_information(i, units, predicate)
    cooperative = task_information(u | i, units, predicate)
    return {'onboard': onboard, 'infrastructure': infrastructure,
            'cooperative': cooperative, 'complementary': cooperative - onboard,
            'joint_only': cooperative - (onboard | infrastructure)}
