"""Self-contained deterministic telemetry fixture with no collected measurements."""

import numpy as np

from .features import build_panel
from .targets import TARGETS

NODES = ('node-a', 'node-b')
WORKLOADS = ('workload-a', 'workload-b', 'workload-c')


def observations(minutes=288, seed=19):
    rng = np.random.default_rng(seed)
    size = len(NODES) + len(WORKLOADS)
    minute = np.arange(minutes)
    clock = 1_700_000_040 + minute * 60
    load = (1 + .4 * np.sin(minute[:, None] / 8 + rng.uniform(0, 3, size))
            + .5 * (minute[:, None] % 41 < 9))
    centers = np.array([1000, 1200, 1000, 1200, 22, 18, .40, 2e8, .25, 1.7e8, .15, .09, .05])
    values = load[..., None] * centers * rng.lognormal(0, .09, (minutes, size, len(TARGETS)))
    values[..., 2:4] = values[..., :2]
    observed = rng.random(values.shape) > .015
    observed[:, len(NODES):, 6:8] = False
    observed[:, :len(NODES), 8:10] = False
    edges = np.zeros((minutes, len(WORKLOADS), len(NODES)), dtype=np.float32)
    for i in range(len(WORKLOADS)):
        edges[minute, i, (i + minute // 90) % len(NODES)] = 1
    return clock, values.astype(np.float32), observed, edges


def generate(output, minutes=288, seed=19):
    return build_panel(output, *observations(minutes, seed), NODES, WORKLOADS)
