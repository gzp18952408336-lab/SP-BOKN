import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    expected: int = 970
    limit: int = 0
    initial: int = 100
    groups: int = 8
    k_task: int = 20
    k_op: int = 4
    first_id: int = 1
    max_points: int = 0
    desc_count: int = 4096
    fractions: tuple = (.60, .10, .05, .05, .05, .15)
    grid: tuple = (64, 24, 12)
    modes: tuple = (5, 3, 2)
    mask_radius: float = 0.8
    q_scale: tuple = (.15, .15, .15, 300., 611.)
    rho: float = 1000.
    mu: float = .001
    diffusivity: float = 1.5e-9
    c_in: float = 611.
    c_m: float = 672.1
    op_width: int = 128
    op_depth: int = 4
    res_width: int = 100
    res_depth: int = 3
    graph_width: int = 64
    heads: int = 4
    temperature: float = 1.
    retention: float = .30
    adaptive: bool = False
    eta_min: float = .15
    eta_max: float = .50
    complexity_weight: float = .5
    density_scale: float = .05
    concentration: float = .8
    variation_weight: float = .5
    batch: int = 1024
    interior_batch: int = 512
    boundary_batch: int = 128
    eval_batch: int = 8192
    op_steps: int = 20000
    adapt_steps: int = 20000
    cons_steps: int = 500
    graph_epochs: int = 100
    refresh_epochs: int = 5
    op_lr: float = .001
    res_lr: float = .001
    cons_lr: float = .0001
    graph_lr: float = .0003
    initial_weights: tuple = (1., 1., 1.)
    adapt_weights: tuple = (1., 1., 1., .001)
    cons_weights: tuple = (1., 1., 1.)
    new_weights: tuple = (1., 1., 1.)
    replay_weight: float = .5
    drift_weight: float = .001
    graph_weights: tuple = (1., 1., 1e-6)
    cost_weight: float = .01
    gate_grid: tuple = (.25, .50, .75, 1.)
    delta_op: float = .0001
    eps_task: float = .002
    eps_history: float = .002
    replay_size: int = 8
    history_size: int = 4
    historical_probes: int = 1
    interval: int = 25
    tau_distance: float = .01
    tau_error: float = .15
    tau_seconds: float = 1800.
    new_min: int = 5
    tau_group: float = .02
    tau_mean: float = .12
    tau_max: float = .20
    lru_tasks: int = 40
    log_every: int = 500

    def __post_init__(self):
        total = self.limit or self.expected
        if not (1 <= self.k_op <= self.groups < self.initial < total <= self.expected):
            raise ValueError("Require K_O <= M0 < initial tasks < total")
        if not 0 < self.eta_min <= self.eta_max <= 1 or not 0 < self.retention <= 1:
            raise ValueError("Invalid observation budget")
        if not (0 <= self.concentration < 1 and 0 <= self.variation_weight <= 1
                and 0 <= self.complexity_weight <= 1):
            raise ValueError("Invalid sampling weights")
        if self.historical_probes < 0 or self.desc_count < 2 or not self.gate_grid or not all(0 < x <= 1 for x in self.gate_grid):
            raise ValueError("Invalid descriptor count or consolidation gates")
        if min(self.interval, self.new_min, self.batch, self.interior_batch, self.boundary_batch,
               self.eval_batch, self.op_steps, self.cons_steps, self.adapt_steps, self.graph_epochs,
               self.history_size, self.replay_size, self.k_task, self.density_scale, self.temperature,
               self.delta_op, self.lru_tasks, self.log_every) <= 0:
            raise ValueError("Steps, batch sizes and scales must be positive")

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()
