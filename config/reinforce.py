# config/reinforce.py

from config.simulation import PROJECT_ROOT


# --- Paths ---

# Default checkpoint directory (legacy single-directory path)
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "reinforce"

# Default base directory for structured training run outputs (Git-ignored)
OUTPUT_DIR = PROJECT_ROOT / "out" / "reinforce"


# --- Optimisation ---

# Discount factor
GAMMA = 0.99

# Apply the leading temporal discount factor gamma^t in the policy-gradient estimator
# True: exact Monte Carlo estimator for J_gamma(theta) = E[sum_t gamma^t r_t]
# False: historical estimator without leading gamma^t (still uses discounted returns-to-go G_t)
DISCOUNT_POLICY_GRADIENT = True

# Constant offset added to training rewards only (0.0 preserves original rewards)
REWARD_OFFSET = 0.0

# Monte Carlo baseline mode: "none" or "leave_one_out_timestep"
BASELINE_MODE = "none"

# Learning rate
LEARNING_RATE = 1e-3


# --- Reproducibility ---

# Default training seed (controls policy initialisation and per-episode seed derivation)
TRAINING_SEED = 0

# Default isolated evaluation seed
EVALUATION_SEED = 10000


# --- Training ---

# Number of training episodes
NUM_TRAINING_EPISODES = 50000

# Trajectories collected per rollout batch
NUM_TRAJECTORIES = 20

# Worker processes used to sample trajectories in parallel
NUM_WORKERS = 8

# Save a checkpoint every N optimiser updates
CHECKPOINT_INTERVAL_UPDATES = 200

# Run structured evaluation every N optimiser updates (0 disables periodic evaluation)
EVALUATION_INTERVAL_UPDATES = 200

# Print training progress every N updates
PRINT_INTERVAL_UPDATES = 200


# --- Evaluation ---

# Episodes shown when watching a checkpoint
EVALUATION_EPISODES = 5

# Stochastic episodes per structured evaluation pass
EVALUATION_STOCHASTIC_EPISODES = 25

# Final absolute orientation error threshold (radians) for success classification
SUCCESS_THRESHOLD_RAD = 0.05
