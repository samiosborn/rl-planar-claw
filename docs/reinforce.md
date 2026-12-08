# REINFORCE implementation and reproducible training

This document describes the Monte Carlo REINFORCE baseline in `src/algorithms/reinforce.py`, its configurable temporal policy-gradient discounting, and the reproducible training and evaluation infrastructure in `scripts/train_reinforce.py`.

## Mathematical formulation

### Discounted return objective

For a finite-horizon episode of length $T$ with discount factor $\gamma \in [0, 1]$:

$$
J_\gamma(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T-1} \gamma^t r_t\right].
$$

### Reward-to-go

The discounted return-to-go from timestep $t$ is:

$$
G_t = \sum_{k=t}^{T-1} \gamma^{k-t} r_k.
$$

### Score-function policy-gradient estimator

Differentiating $J_\gamma(\theta)$ with respect to $\theta$ and applying causality gives:

$$
\nabla_\theta J_\gamma(\theta)
= \mathbb{E}_{\tau \sim \pi_\theta}\left[
    \sum_{t=0}^{T-1} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, G_t
\right].
$$

The leading $\gamma^t$ factor arises because reward $r_k$ enters $J_\gamma(\theta)$ with weight $\gamma^k = \gamma^t \gamma^{k-t}$. Factoring out $\gamma^t$ leaves $G_t$ multiplied by $\gamma^t$.

For the repository's factorised 6-joint multi-discrete policy:

$$
\log \pi_\theta(a_t \mid s_t) = \sum_{j=1}^{6} \log \pi_{\theta, j}(a_{t,j} \mid s_t).
$$

Minimising the loss over a batch of $N$ trajectories:

$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} \gamma^t G_{i,t} \log \pi_\theta(a_{i,t} \mid s_{i,t})
$$

performs gradient ascent on $J_\gamma(\theta)$.

### Historical estimator compatibility

The historical implementation omitted the leading $\gamma^t$ factor while still using discounted returns-to-go $G_t$:

$$
\widehat{g}_{\mathrm{historical}}
= \frac{1}{N} \sum_{i=1}^{N} \sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_{i,t} \mid s_{i,t})\, G_{i,t}.
$$

When $\gamma < 1$, $\widehat{g}_{\mathrm{historical}}$ is not equivalent to $\widehat{\nabla_\theta J_\gamma}$, nor is it the exact gradient of the undiscounted episodic objective (because $G_t$ is still discounted). When $\gamma = 1.0$, both estimators coincide.

With `GAMMA = 0.99` and `MAX_EPISODE_STEPS = 200`, the leading weight $\gamma^t$ decays from $1.000$ at $t=0$ to $0.605$ at $t=50$, $0.366$ at $t=100$, $0.221$ at $t=150$, and $0.135$ at $t=199$.

### Configuration

Select the estimator in `config/reinforce.py` or via CLI flags:

- `DISCOUNT_POLICY_GRADIENT = True` (default, `--discount-policy-gradient`): exact discounted-objective estimator with leading $\gamma^t$.
- `DISCOUNT_POLICY_GRADIENT = False` (`--no-discount-policy-gradient`): historical estimator without leading $\gamma^t$.

Both reward-to-go discounting and temporal policy-gradient weighting share `GAMMA`.

## Reproducible training and evaluation

### Seed handling

- `src/seeding.py` provides `seed_everything(seed)` for policy initialisation and main-process RNGs (`random`, `numpy`, `torch`).
- Per-episode worker seeds are deterministically derived from `(training_seed, episode_index)` via `numpy.random.SeedSequence` (`derive_episode_seed`).
- Evaluation uses an isolated seed stream (`derive_eval_seed`) and saves/restores outer `random`, `numpy`, and `torch` RNG states so periodic evaluation never perturbs training randomness.

**Reproducibility scope and limitations:** With `num_workers=1`, repeated runs with the same seed are bit-identical across updates. With `num_workers > 1`, Update 1 is bit-identical, while subsequent updates can exhibit small divergence because PyBullet's internal solver cache in long-lived worker processes depends on which prior episodes each worker executed. Bit-identical reproducibility across different hardware, dependency versions, or worker counts is not claimed.

### Structured metrics

Each training run writes to a unique Git-ignored output directory (`out/reinforce/...` by default):

- `config.json`: resolved configuration, requested/resolved episode and transition budgets, and Git/dependency provenance.
- `train_metrics.csv`: per-update metrics (`update`, `episodes_sampled`, `transitions_sampled`, mean/std discounted and undiscounted returns, last-episode and mean final absolute orientation error in radians, training rollout success rate, policy entropy in nats summed over the 6 joints and averaged over timesteps and trajectories, pre-step L2 gradient norm without clipping, mean policy loss, learning rate, `gamma`, `discount_policy_gradient`, elapsed wall-clock time, and rollout throughput in transitions/s).
- `eval_metrics.jsonl`: periodic evaluation summaries (1 deterministic greedy rollout + $K$ stochastic rollouts with fixed `eval_seed` and configurable `success_threshold`, distinguishing `final_state_success`, `momentary_success`, and `sustained_success`).
- `checkpoints/`: `torch.load(..., weights_only=True)`-compatible checkpoints (`checkpoint_format_version = 2`) storing policy/optimiser states, update/episode/transition counters, `training_seed`, resolved config, `discount_policy_gradient`, `torch_rng_state`, and Git/dependency provenance.

**Continuation scope:** Checkpoints support policy inference, weights-only continuation, and optimiser-state continuation. Exact bit-identical mid-run training continuation is not implemented because worker-process PyBullet solver states are not serialised.

## Proposed training commands

### Initial pilot (5,000 episodes / 1,000,000 transitions)

```bash
uv run python -m scripts.train_reinforce \
  --seed 0 --updates 250 --num-trajectories 20 --num-workers 8 \
  --gamma 0.99 --learning-rate 1e-3 --discount-policy-gradient \
  --checkpoint-interval 50 --eval-interval 50 --eval-episodes 25 --log-interval 10 \
  --output-dir out/reinforce/pilot_discounted_seed0
```

### Moderate run (20,000 episodes / 4,000,000 transitions)

```bash
uv run python -m scripts.train_reinforce \
  --seed 0 --updates 500 --num-trajectories 40 --num-workers 8 \
  --gamma 0.99 --learning-rate 1e-3 --discount-policy-gradient \
  --checkpoint-interval 100 --eval-interval 100 --eval-episodes 25 --log-interval 25 \
  --output-dir out/reinforce/moderate_discounted_seed0
```

### Historical PPO-equivalent budget (48,000 episodes / 9,600,000 transitions)

```bash
uv run python -m scripts.train_reinforce \
  --seed 0 --updates 1200 --num-trajectories 40 --num-workers 8 \
  --gamma 0.99 --learning-rate 1e-3 --discount-policy-gradient \
  --checkpoint-interval 200 --eval-interval 200 --eval-episodes 25 --log-interval 50 \
  --output-dir out/reinforce/ppo_equiv_discounted_seed0
```
