set -ex

# wandb api key.
# export WANDB_API_KEY=YOUR_KEY_HERE

# Pick the sandbox provider and provide the credentials.
# export DAYTONA_API_KEY=YOUR_KEY_HERE
# export MODAL_TOKEN_ID=YOUR_KEY_HERE
# export MODAL_TOKEN_SECRET=YOUR_KEY_HERE

#-----------------------
# Dataset setup
#-----------------------
# Prepare datasets first (downloads from HuggingFace and extracts tasks):
# uv run examples/train_integrations/harbor/prepare_harbor_dataset.py --dataset open-thoughts/CodeContests
# uv run examples/train_integrations/harbor/prepare_harbor_dataset.py --dataset open-thoughts/OpenThoughts-TB-dev
DATA_DIR="/local/data/shared/huggingface_cache/harbor/terminal-bench-pro-82bc46de"
TRAIN_DATA="['$DATA_DIR']"
EVAL_DATA="[]"

#-----------------------
# Directory setup
#-----------------------
RUN_NAME="tbpro-qwen35-9b-async50"
STORAGE_ROOT="${STORAGE_ROOT:-/local2/data/jc6183/skyrl_runs/$RUN_NAME}"
TRIALS_DIR="$STORAGE_ROOT/trials"
CKPTS_DIR="$STORAGE_ROOT/ckpts"
EXPORTS_DIR="$STORAGE_ROOT/exports"
LOG_DIR="$STORAGE_ROOT/logs"
export HF_HOME=/local/data/shared/huggingface_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export WANDB_DIR="$LOG_DIR"
export WANDB_MODE=online

#-----------------------
# Training setup
#-----------------------
N_SAMPLES_PER_PROMPT=8
MINI_BATCH_SIZE=16
MAX_MODEL_LEN=32768

# Algorithmic parameters
LOSS_REDUCTION="token_mean"  # with step-wise training, we have to use token_mean to be prefix-merge-invariant
GRPO_NORM_BY_STD=false
USE_KL_LOSS=false
APPLY_OVERLONG_FILTERING=true

# Off-policy correction via geometric sequence masking
SEQUENCE_MASK_METRIC=geometric
GEO_MASK_HIGH=1.01
GEO_MASK_LOW=0.99

# -------------------------
# Fully-async knobs.
# All knobs are tuned for 1x8xH100 node for Qwen3-8B, please adjust accordingly.
# Constraint: mini_batch_size <= num_parallel_generation_workers <= mini_batch_size * (max_staleness_steps + 1)
# Can increase num_parallel_generation_workers based on your hardware resources (e.g. KV cache size).
# -------------------------
MAX_STALENESS_STEPS=4
NUM_PARALLEL_GENERATION_WORKERS=$(( MINI_BATCH_SIZE * 2 ))

#----------------
# Infrastructure setup.
# All knobs are tuned for 1x8xH100 node for Qwen3-8B, please adjust accordingly.
#----------------
NUM_INFERENCE_ENGINES=2
TP_SIZE=2
NUM_POLICY_GPUS=4
ENABLE_RATE_LIMITING=true  # Enable rate/concurrency limiting for trajectory submissions
TRAJECTORIES_PER_SECOND=5  # Maximum trajectories per second (must be >= 1.0, fractional values like 1.5 are supported). null or omit to disable rate limiting
MAX_CONCURRENCY=128        # Maximum concurrent trial.run() calls allowed (must be >= 1). null or omit to disable concurrency limiting

# Run SkyRL command
uv run --isolated --extra fsdp --extra harbor -m examples.train_integrations.harbor.entrypoints.main_harbor_fully_async \
  data.train_data=$TRAIN_DATA \
  data.val_data=$EVAL_DATA \
  trainer.policy.model.path=Qwen/Qwen3.5-9B \
  generator.inference_engine.served_model_name=Qwen3.5-9B \
  harbor_trial_config.trials_dir=$TRIALS_DIR \
  trainer.export_path=$EXPORTS_DIR \
  trainer.ckpt_path=$CKPTS_DIR \
  trainer.log_path=$LOG_DIR \
  trainer.fully_async.enabled=true \
  trainer.fully_async.max_staleness_steps=$MAX_STALENESS_STEPS \
  trainer.fully_async.num_parallel_generation_workers=$NUM_PARALLEL_GENERATION_WORKERS \
  trainer.fully_async.clear_kv_cache_on_weight_sync=false \
  trainer.algorithm.policy_loss_type="rollout_is" \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.loss_reduction=$LOSS_REDUCTION \
  trainer.algorithm.grpo_norm_by_std=$GRPO_NORM_BY_STD \
  trainer.algorithm.use_kl_loss=$USE_KL_LOSS \
  trainer.algorithm.off_policy_correction.sequence_mask_metric=$SEQUENCE_MASK_METRIC \
  trainer.algorithm.off_policy_correction.geo_mask_high=$GEO_MASK_HIGH \
  trainer.algorithm.off_policy_correction.geo_mask_low=$GEO_MASK_LOW \
  trainer.placement.colocate_all=false \
  trainer.strategy=fsdp \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.ref_num_nodes=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_POLICY_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_POLICY_GPUS \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$TP_SIZE \
  generator.inference_engine.engine_init_kwargs.max_model_len=$MAX_MODEL_LEN \
  generator.inference_engine.engine_init_kwargs.enable_log_requests=false \
  trainer.epochs=3 \
  trainer.eval_batch_size=128 \
  trainer.eval_before_train=false \
  trainer.eval_interval=0 \
  trainer.update_epochs_per_batch=1 \
  trainer.train_batch_size=$MINI_BATCH_SIZE \
  trainer.policy_mini_batch_size=$MINI_BATCH_SIZE \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.ckpt_interval=5 \
  trainer.max_ckpts_to_keep=1 \
  trainer.hf_save_interval=50 \
  trainer.algorithm.max_seq_len=$MAX_MODEL_LEN \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=true \
  generator.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  generator.eval_n_samples_per_prompt=2 \
  generator.apply_overlong_filtering=$APPLY_OVERLONG_FILTERING \
  generator.inference_engine.gpu_memory_utilization=0.85 \
  trainer.logger=wandb \
  trainer.project_name=harbor \
  trainer.run_name=$RUN_NAME \
  trainer.resume_mode=latest \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.batched=false \
  generator.inference_engine.enforce_eager=false \
  generator.rate_limit.enabled=$ENABLE_RATE_LIMITING \
  generator.rate_limit.trajectories_per_second=$TRAJECTORIES_PER_SECOND \
  generator.rate_limit.max_concurrency=$MAX_CONCURRENCY \
  trainer.policy.language_model_only=true \
  generator.inference_engine.language_model_only=true \
  trainer.max_training_steps=50 \
  trainer.algorithm.zero_variance_filter=true \
  trainer.fully_async.sample_full_batch=true \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.max_tokens_per_microbatch=32768 \
  trainer.remove_microbatch_padding=true \
  generator.inference_engine.router_init_kwargs.port=18080 \
  generator.remote.endpoint=http://127.0.0.1:18081 \
  generator.remote.inference_url=http://127.0.0.1:18082/v1 \
  generator.remote.local_task_root=$DATA_DIR \
  generator.remote.remote_task_root=/mydata/local/harbor-data/Terminal-Bench-Pro \
  harbor_trial_config.environment.type=waypoint \
  harbor_trial_config.environment.kwargs.apply_image_entrypoint=true \
  harbor_trial_config.environment.kwargs.waypoint_network=private \
  harbor_trial_config.environment.kwargs.waypoint_total_memory_mb=98304 \
  harbor_trial_config.environment.kwargs.waypoint_bin=/mydata/local/waypoint/bin/waypoint \
  harbor_trial_config.environment.kwargs.waypoint_bash_init=/mydata/local/waypoint/bin/bash_init \
  harbor_trial_config.environment.kwargs.waypoint_sessions_dir=/mydata/local/wp-sessions \
  harbor_trial_config.environment.kwargs.extra_docker_compose=[] \
  harbor_trial_config.agent.override_timeout_sec=null \
  harbor_trial_config.agent.kwargs.execution_backend=headless \
  harbor_trial_config.search.enabled=true \
  harbor_trial_config.search.navigator.name=best_of_n \
  harbor_trial_config.search.navigator.kwargs.n=1 \
  harbor_trial_config.search.navigator.kwargs.parallel=false \
  harbor_trial_config.search.verification_policy.name=single_submit \
  harbor_trial_config.search.verify_on_fork=false \
  "$@"
