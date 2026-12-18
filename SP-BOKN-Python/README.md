# SP-BOKN · Three-Dimensional SWRO Operator Learning

This repository implements SP-BOKN for three-dimensional flow and solute transport in seawater reverse osmosis (SWRO). Each task corresponds to a COMSOL pointwise solution field. Local operators are jointly trained on grouped tasks. Subsequent tasks inherit predictions from multiple operators and independently train a task-specific residual network. Operator consolidation and expansion are performed following independent validation.

## Task Organization

The [training sequence](examples/sequence.csv) and [initial groups](examples/initial_groups.csv) were generated from 970 original solution fields using the supplied configuration. Original task identifiers are stored in `task_id`, while training positions are stored in `step`. These two identifiers are distinct and should not be used interchangeably.

1. Load `Results_<id>.csv` according to the original task identifiers, excluding corresponding `_pre` results and compressed files. The dataset contains a total of 610,259,479 mesh points.
2. Retain 4,096 descriptor points from the adaptation pool of each task. Reconstruct reference fields from the three velocity components and pressure to extract FFT, radial PSD, and POD descriptors. Concentration is included only in the five-field prediction and physics-informed losses.
3. Starting from task 1, sequentially select the nearest unprocessed task using cosine distance. The first 100 tasks are partitioned using K-medoids, while the remaining 870 tasks sequentially enter the knowledge network.
4. Train an independent local operator for each initial group. Perform 100 leave-one-out replay folds on the initial tasks. Each fold independently reconstructs the clustering, trains the source operators, and estimates graph supervision targets. The held-out task is excluded from historical statistics.
5. Retrieve four candidate operators for each incoming task. A two-layer, four-head heterogeneous graph network predicts inheritance weights and consolidation gates. Task adaptation updates only the residual network. Candidate operator updates are subsequently evaluated individually, and validated versions are committed to the knowledge network.

| Operator | Anchor Task | Initial Tasks |
|---:|---:|---:|
| 0 | 887 | 27 |
| 1 | 31 | 6 |
| 2 | 257 | 9 |
| 3 | 916 | 15 |
| 4 | 925 | 16 |
| 5 | 561 | 12 |
| 6 | 241 | 3 |
| 7 | 348 | 12 |

The 100th task is task 705, and the 101st task is task 111. Candidate operators for subsequent tasks depend on the evolving state of the knowledge network. Accordingly, fixed group assignments are provided only for the initial tasks in the sequence table.

## Installation and Smoke Testing

Python 3.10 or later is required. For GPU execution, install a PyTorch version compatible with the cluster drivers before installing the remaining dependencies.

Run all commands from the repository root. The original subdirectory structure should be retained within the data directory. CFD solution fields are not distributed with this repository.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m spbokn run --data /data/SWRO --run runs/smoke --config configs/smoke.json --workers 3
```

On Windows, replace `--data /data/SWRO` with `--data "D:\Data"`.

The smoke-test configuration selects six of the 970 solution files and samples 16,000 points from each file. A reduced number of optimization steps is used to verify the training, replay, and checkpointing workflow. This configuration is intended for implementation checks rather than accuracy reporting.

## Operating Conditions

The [original task index](examples/tasks.csv) records relative file paths and mesh point counts. The [operating conditions table](examples/conditions.csv) contains 959 tasks with confirmed operating conditions, using the following column order:

`task_id,L_tot,D1_A,D2_A,D1_B,D2_B,D_tot,alpha,U0`

Lengths are expressed in meters, angles in degrees, and velocities in m/s.

The first eight columns of the original headerless table correspond to four filament diameters, the crossing angle, the inlet velocity, the total thickness, and the unit-cell length. Rows are aligned with solution fields ordered by ascending task identifier, and missing entries are identified by verifying the coordinate spans along all three axes.

For this dataset, the geometric spans satisfy

- Δx = 10 L_tot cos α
- Δy = 2 L_tot sin α
- Δz = D_tot − 10⁻⁵ m

Forward and backward matching produce identical results, with a maximum coordinate-span discrepancy of approximately 4 × 10⁻¹² m. The `source_row` column in the [alignment records](examples/alignment.csv) uses one-based indexing. The supplied conditions table excludes the macroscopic response columns of the original table.

## HPC Execution

### Stage-Wise Execution

```bash
export DATA=/data/SWRO
export RUN=/scratch/swro/run01

python -m spbokn prepare --data "$DATA" --run "$RUN" --config configs/swro.json --workers 6 --estimate-missing
python -m spbokn initial --data "$DATA" --run "$RUN" --device cuda
python -m spbokn replay --data "$DATA" --run "$RUN" --device cuda
python -m spbokn initialize --data "$DATA" --run "$RUN" --device cuda
python -m spbokn train --data "$DATA" --run "$RUN" --device cuda
```

The `prepare` stage saves the data partition settings and task sequence. Subsequent stages load their configuration from `settings.json` in the run directory.

To reuse the supplied sequence of 970 tasks, additionally pass `--order examples/sequence.csv` during preparation. Use a new run directory whenever the solution fields, data partitions, network architecture, or operating conditions are modified.

Initial operator training can be parallelized using `initial --index 0` through `--index 7`. Leave-one-out replay can similarly be parallelized using `replay --index 0` through `--index 99`.

Replay indices denote zero-based positions in the initial task sequence. Each replay fold independently retrains eight source operators. Replay costs are accounted for separately.

To reconstruct the alignment using the original headerless operating conditions table, the preparation stage can be divided into three steps:

```bash
python -m spbokn extract --data "$DATA" --run "$RUN" --config configs/swro.json --workers 6
python -m spbokn.align --table data.csv --descriptors "$RUN/descriptors" --out "$RUN/tables"
python -m spbokn plan --data "$DATA" --run "$RUN" --config configs/swro.json --conditions "$RUN/tables/conditions.csv" --estimate-missing
```

The `extract` command supports `--shards N --shard i`, where `i` ranges from 0 to N−1. Execute `plan` once after all extraction shards have completed.

The original double-precision cache requires approximately 39.1 GB of storage. Additional space should be reserved for model checkpoints and graph records. When computing only the task sequence, use `--no-cache`. Required caches will subsequently be generated on demand during training.

### Slurm

```bash
export DATA=/data/SWRO RUN=/scratch/swro/run01
export PARALLEL=8 CHUNK=1 JOBS=1
export MODE=--estimate-missing

bash slurm/submit.sh
```

Each training process uses a single GPU on the allocated node. Initial operator training and leave-one-out replay are executed using Slurm job arrays.

Adjust the partition, account, time limit, and GPU allocation parameters according to the cluster configuration.

The default job chain completes data preparation, network initialization, and one subsequent task.

- `CHUNK` specifies the maximum number of new tasks processed by each sequential training job.
- `JOBS` specifies the number of jobs chained through `afterok` dependencies.

Processing all 870 subsequent tasks requires a cumulative coverage of 870 task steps. Only one sequential writing process may access a shared run directory at a time.

### Checkpoint Recovery and Inference

```bash
python -m spbokn train --data "$DATA" --run "$RUN" --device cuda --count 1
python -m spbokn.predict "$RUN/tasks/111/solution.pt" xyz.csv predicted.csv --device cuda
```

If initialization results are unavailable, `train` first completes the missing stages. Omitting `--count` continues training until the end of the task sequence.

Initial operators and individual replay folds are cached separately. During sequential training, the main adaptation result and each validated candidate are saved. At the completion of each task, `latest.pt` is atomically replaced.

If execution is interrupted, unfinished optimization stages are recomputed.

Inference inputs consist of spatial coordinates in meters with columns `x,y,z`. The output file additionally contains the predicted physical fields `u,v,w,p,c`.

Each task-specific model preserves the inherited operator versions, normalization parameters, and residual network weights available at the time of adaptation, allowing inference independently of subsequent operator updates.

## Physical Constraints and Training Scope

- **Network architecture.** The [network implementation](spbokn/model.py) receives three spatial coordinates and eight operating-condition variables. Each local operator uses four hidden layers of width 128 with Tanh activations, containing 51,717 parameters. The residual network additionally receives the five inherited physical fields. It uses three hidden layers of width 100 with Tanh activations, containing 22,405 parameters. Its output layer is initialized to zero.

- **Physics-informed learning.** The [physics module](spbokn/physics.py) evaluates the continuity, steady-state Navier–Stokes, and solute convection–diffusion residuals in SI coordinates. During [task adaptation](spbokn/training.py), source operator parameters, graph parameters, and inheritance weights remain frozen. First- and second-order spatial derivatives are evaluated through the complete inherited solution and residual network.

- **Graph-based operator selection.** The [graph module](spbokn/graph.py) constructs a symmetric 20-nearest-neighbor task graph with bidirectional task–operator edges. The [graph supervision module](spbokn/routing.py) computes reference inheritance weights under simplex constraints. The graph network is trained using KL divergence, squared gate prediction errors, and parameter regularization. By default, the transfer gain and computational cost of each source operator are measured on its nearest historical task outside the corresponding operator group. Missing records are distinguished using availability indicators.

- **Sequential consolidation.** The [sequential training module](spbokn/experiment.py) optimizes candidate operator copies and scales their parameter increments using the predicted consolidation gates. Accepted updates must improve the direct prediction error while limiting increases in independent readaptation errors and historical errors. Pre-update and post-update adaptation evaluations share identical observation indices, initialization, collocation sampling sequences, and optimization steps. In addition to the main task adaptation, evaluating four candidate operators requires eight controlled adaptation runs. Actual execution time must include these evaluations.

- **Data partitioning and adaptation budget.** The default proportions for the adaptation pool, consolidation set, task validation set, operator validation set, new-operator validation set, and test set are 60%, 10%, 5%, 5%, 5%, and 15%, respectively. The standard observation budget is 30% of the adaptation pool, including the descriptor points. Observations are sampled once per task and remain fixed throughout adaptation. Test points are reserved exclusively for final evaluation. Standard task adaptation uses 20,000 optimization steps. Setting `adaptive` to `true` enables observation allocation based on physical residuals and historical coverage.