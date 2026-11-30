# TMax-890 训练：搭建与配置说明

整个系统分两台机器：

- **GPU 服务器**：跑 SkyRL，负责模型推理（vLLM）和参数更新。
- **CPU 服务器**：跑 ForkRL 服务，负责开做题环境、让模型做题、验题打分、算 blame。

两台机器之间只靠一条 SSH 连接通信。

---

## 第一部分：从零搭起来

### 五份代码

| 仓库 | 放在哪 | 作用 |
|---|---|---|
| `SkyRL` | GPU | 训练 |
| `forkrl-pipeline` | CPU `/mydata/local/forkrl-pipeline-jc` | 接 GPU 的请求，安排每组 rollout，算 blame |
| `harbor-StateFork` | CPU `/mydata/local/harbor-StateFork` | 做题框架：agent（Terminus 2）、验题、对接 Waypoint |
| `StateFork` | CPU `/mydata/local/StateFork` | 管理快照和 fork |
| `waypoint` | CPU `/mydata/local/waypoint` | 真正开环境、执行命令、存快照和恢复（Go 写的） |

都用 `github.com/jc-244/` 下的版本。

### 一、CPU 服务器

1. 把四份 CPU 代码放到上表的路径。
2. 编译 Waypoint，得到 `waypoint/bin/waypoint` 和 `waypoint/bin/bash_init`。
   在 `StateFork/` 下建两个同名链接指向它们。
3. 在 `harbor-StateFork/` 根目录写 `waypoint.env`（不在任何仓库里，换机器要手写）：
   ```
   HARBOR_STATEFORK_PATH=/mydata/local/StateFork
   WAYPOINT_BIN=/mydata/local/waypoint/bin/waypoint
   WAYPOINT_BASH_INIT_SRC=/mydata/local/waypoint/bin/bash_init
   WAYPOINT_CMD_PREFIX="sudo -n -E"
   WAYPOINT_SESSIONS_DIR=/mydata/local/fj
   WAYPOINT_SESSION_INFO_DIR=/mydata/local/wp-records
   WAYPOINT_ROOTFS_CACHE_DIR=/mydata/local/skyrl-rootfs
   WAYPOINT_NETWORK=private
   WAYPOINT_LOG_LEVEL=2
   SYSTEMD_BYPASS_USERDB=io.systemd.DynamicUser
   ```
4. 系统要求：`criu` 装在 `/usr/local/sbin`；当前用户可以免密 `sudo -n`。
5. 题目放到 `/mydata/local/harbor-data/`，包含 `tmax-clean-890-v1.1/` 和 `terminal-bench-2.0/`。
   做题环境的镜像可以提前构建；不提前也行，第一次用到时会自动构建，只是慢。
6. 把 `training.toml` 放到 `/mydata/local/restore-20261121/training.toml`，在 tmux 里启动服务：
   ```bash
   /mydata/local/harbor-StateFork/.venv/bin/forkrl serve --config /mydata/local/restore-20261121/training.toml
   ```
   GPU 还没连上也没关系，服务会等模型可用后再开始做题。

### 二、SSH 隧道（在 GPU 服务器上执行）

```bash
ssh -fnNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18083:127.0.0.1:18083 \
  -R 127.0.0.1:18082:127.0.0.1:18090 \
  sf-exp
```

- `-L 18083`：GPU 访问自己的 18083 = 访问 CPU 上的 ForkRL 服务（提交任务、取结果）。
- `-R 18082 → 18090`：CPU 访问自己的 18082 = 访问 GPU 上 18090 的模型（agent 每轮向模型要回答）。

检查：`curl http://127.0.0.1:18083/v0/health`

### 三、GPU 服务器

1. GPU 上也放一份同样的题目，目录就是启动脚本里的 `DATA_DIR`（下面有 `tmax-clean-890-v1.1/` 和 `terminal-bench-2.0/`）。
2. 按算法选启动脚本。SF-GRPO 用 `run_tmax890.sh`，普通 GRPO 用同目录的 `run_tmax890_grpo.sh`。在选定的脚本里核对题目目录 `DATA_DIR`、本地模型路径 `trainer.policy.model.path` 和输出目录 `STORAGE_ROOT`。两个脚本各有自己的 `RUN_NAME`，默认分别写到 `/local/data/jc6183/$RUN_NAME` 下。
3. 设好 W&B 的 key，指定 8 张卡，在 tmux 里启动：
   ```bash
   cd SkyRL
   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash examples/train_integrations/harbor/run_tmax890.sh
   ```

**顺序：CPU 服务 → SSH 隧道 → GPU 启动脚本。** 启动脚本跑起来，训练就开始了。

---

## 第二部分：加了哪些配置，为什么

### 先说一个设计选择：advantage 在 GPU 上算（Mark）

主流的 RL 框架（verl、OpenRLHF、TRL，以及 SkyRL 本身）都是在训练端算 GRPO 的 advantage，环境那边只负责打分。我们也这样分工：

- **CPU**：做题、验题打分。跑 sf-grpo 时，再找出失败的 rollout 里"该怪哪几步"（blame）。这一步要对比 CPU 硬盘上的环境快照，只能在 CPU 上做。
- **GPU**：拿分数算 GRPO 的 advantage，加上 blame 的扣分，然后更新模型。

GPU 每次提交一组 rollout 时，会发模型名、每条 rollout 的轮数上限、整组请求的截止时间和 blame 设置。是否启用 blame 由 `advantage_estimator` 决定，扣分大小由 `sf_grpo_lam` 决定。每道题给 agent 的做题时限另读 CPU 上该题的 `task.toml`。CPU 服务自己的 `training.toml` 配置端口、环境并发数、环境运行方式和推理服务地址。

ForkRL 原本的设计是 advantage 整个在 CPU 上算，实验条件全写在 CPU 的 toml 里；我们没有用这种方式。


### GPU 启动脚本

两份脚本沿用 SkyRL 官方的 `run_codecontest_fully_async.sh` 的结构，用 `advantage_estimator` 选择算法，用 `RUN_NAME` 区分实验和输出目录。

**模型和数据**

| 配置 | 值 | 为什么 |
|---|---|---|
| 模型 | `/local2/data/jc6183/models/Qwen3.5-4B` | 我们要训的模型 Qwen3.5-4B（版本 `851bf6e8`）。tea 上共享 HF 缓存里那份没有读权限，所以用这份本地拷贝 |
| `language_model_only=true`（两行） | 开 | Qwen3.5 带看图的部分，我们只用文字，不加载它，省显存。官方 Qwen3.5 示例也这么写 |
| `CHAT_TEMPLATE_PATH` | `qwen35_acc_thinking.jinja2` | 保留模型之前每轮的思考，这样每一轮的输入都是上一轮直接往后接，同一条 rollout 的各轮能拼成一条训练，速度快 5–13 倍。官方 Qwen3 示例也是同样思路 |
| `MAX_MODEL_LEN` | 65536 | 一条 rollout 最长 64k token。保留了每轮的思考，32k 大约 20–30 轮就满了；TMAX 用的也是 64k 这个量级 |
| `TRAIN_DATA` / `EVAL_DATA` | TMax 890 题 / Terminal-Bench 2.0（89 题） | 训练集 / 评测集 |

**显卡**

| 配置 | 值 | 为什么 |
|---|---|---|
| `NUM_POLICY_GPUS` / `NUM_INFERENCE_ENGINES` / `TP_SIZE` | 4 / 4 / 1 | 共 8 张卡：4 张更新参数，4 张推理。推理卡多，每轮等模型的时间就短 |
| `gpu_memory_utilization` | 0.8 | 推理引擎最多占每张卡 80% 显存 |

**算法**

| 配置 | 值 | 为什么 |
|---|---|---|
| `advantage_estimator` | `sf-grpo` 或 `grpo` | SF-GRPO 在普通 GRPO 的基础上，只给 blame 指出的步骤额外扣分 |
| `sf_grpo_lam` | 0.3 | 两份脚本都写了这个值，只有 SF-GRPO 用它扣分 |
| `zero_variance_filter` + `sample_full_batch` | 开 | 一组 8 条全对或全错时，组内没有好坏之分，GRPO 学不到东西，扔掉这组，再补采直到凑够 |
| `eps_clip_high` | 0.28（下限仍 0.2） | 允许"做对的回答"概率涨得更多一点，鼓励探索 |

**训练效率**

| 配置 | 值 | 为什么 |
|---|---|---|
| `max_tokens_per_microbatch` | 32768 | 把几条短的训练样本凑在一起算，GPU 不闲着。代价是显存峰值高一点 |
| `lm_head_tile_size` | 4096 | 训练时，模型输出层每次计算最多 4096 个 token 位置的词表分数，反向传播时再按块重算，降低峰值显存。这个值不改变 65536 token 的上下文上限 |
| `remove_microbatch_padding` | 开 | 凑在一起时不补空位，只算真实内容（官方默认就是开的，这里写明而已） |

**评测和保存**

| 配置 | 值 | 为什么 |
|---|---|---|
| `eval_before_train` / `eval_interval` | `false` / 0 | 两份脚本都配置了 TB 2.0 的 89 道评测题。默认跳过训练前评测，也不按步数自动评测 |
| `ckpt_interval` / `max_ckpts_to_keep` | 3 / 1 | 每 3 次更新保存一次可续训的 checkpoint，每个 epoch 结束和训练结束时也会保存。保留最近 1 份 |
| `hf_save_interval` | 30 | 每 30 次更新导出一次 Hugging Face 模型，每个 epoch 结束和训练结束时也会导出。模型导出独立于评测 |
| `resume_mode` | 新实验用 `none` | 从脚本指定的基础模型开始。需要接着上次的 checkpoint 训练时才用 `latest` |

**连接 CPU 服务（ForkRL）**

| 配置 | 值 | 为什么 |
|---|---|---|
| `remote.protocol` | `forkrl` | 用 ForkRL 的方式：一次把一组 8 条交给 CPU |
| `remote.endpoint` | `127.0.0.1:18083` | CPU 服务的地址（经 SSH 隧道） |
| `router_init_kwargs.port` | 18090 | GPU 上模型服务的端口，CPU 通过隧道访问它 |
| `router_init_kwargs.policy` | `cache_aware` | 请求怎么分给 4 张推理卡：同一条 rollout 的下一轮尽量回到上一轮那张卡（前面的对话不用重算），某张卡太忙时改发给最闲的卡。原来的方式要求请求带会话标签，CPU 发来的请求没有，结果全挤在一张卡上 |
| `remote.local_task_root` / `remote_task_root` | `$DATA_DIR` / `/mydata/local/harbor-data` | 同一道题在两台机器上路径不同，靠这两行换算 |
| `remote.max_turns` | 50 | 每条 rollout 最多 50 轮（**我之前没跑过tb2.0，我才知道tb2.0是不设置max turn，算题目超时的，tmax文章倒是设置了，他们设置64步，我设置50是按CUA一般的max step设置的，这个可以讨论一下怎么设或者不设**） |
| 题目时限（CPU 上 890 题的 `task.toml`） | 3600 秒 | 每条 rollout 最多做 1 小时，原来每题都是 600 秒，已直接改成 3600。以前训练时推理慢，600 秒只够走 16 轮左右，模型几乎没练过长轨迹；TB2 的题大多给 15–60 分钟。1 小时足够走满 50 轮，基本只靠轮数来停 |

模型名、轮数、要不要 blame、扣多少分，这几项只在这个脚本里设，每次请求时发给 CPU。

### `training.toml`（CPU）

只写了必须写或和默认不同的项。

| 配置 | 值 | 为什么 |
|---|---|---|
| `port` | 18083 | 服务监听的端口，和 GPU 的 `remote.endpoint` 对应 |
| `state_dir` / `trials_dir` | `/mydata/local/skyrl-runs/...` | 每组的结果记录 / 每次做题的详细日志存哪 |
| `inference_url` | `127.0.0.1:18082/v1` | CPU 去哪找模型（经 SSH 隧道到 GPU） |
| `max_sandboxes` | 256 | 最多同时开 256 个做题环境（= 32 组 × 8 条），这是 rollout 速度的上限 |
| `max_groups` | 64 | 最多同时处理 64 组；GPU 一次最多发 32 组，所以不会卡在这里 |
| `parser_name` | `xml` | 用 XML 格式从模型回答里读出要执行的命令 |
| `temperature` | 1.0 | 采样温度，训练时必须和训练端假设的一致 |
| `model_info` | 输入、输出上限都是 65536 token | 告诉 agent 模型最多能看多长、说多长，要和 GPU 的 `MAX_MODEL_LEN` 一致 |
| `detach_stdin` | 开 | 模型写的程序要读键盘输入时，立刻拿到"没有输入"，而不是卡住干等到超时（以前出过一等 700 多秒的事） |
| `waypoint_total_memory_mb` | 98304（96 GiB） | 所有做题环境合计最多用 96 GiB 内存（机器共 125 GiB），给服务本身留余量。以前出过一道题失控吃光内存、把整个服务带崩的事（10 月 31 日，一道编译 Linux 内核的题，模型把 `make -j$(nproc+2)` 写错成了不限并发的 `make -j`，开了 1,300 多个编译进程，整机内存耗尽，系统把 Harbor 服务杀了，训练随之中断）（**但是具体设置多少，或者说觉得模型这么做只是小概率事情，可以不设置，也可以讨论**） |
| `name` | `sf-grpo` | 只是个名字；用不用 blame 由 GPU 决定 |
