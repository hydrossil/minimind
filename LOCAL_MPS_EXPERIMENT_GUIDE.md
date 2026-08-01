# MiniMind 本地 MPS 缩小版实验指导

> 适用环境：Apple Silicon Mac（本机为 M5、16GB 统一内存）  
> 项目目录：`/Users/hydo/projects/minimind`  
> 基于仓库当前代码与 `README.md`，检查日期：2026-07-22

## 1. 目标、范围与结论

这份指导用于在本机依次跑通：

1. Dense Pretrain → Dense SFT；
2. 基于 Dense SFT 的 LoRA；
3. 独立的 MoE Pretrain → MoE SFT；
4. DPO；
5. GRPO；
6. CISPO；
7. PPO；
8. Agentic RL。

结论是：**M5 16GB 可以完成上述全部缩小版实验**。默认 `128 hidden × 2 layers` 配置用于兼容性烟测，目标是验证数据、前后向、优化器、保存加载和各算法代码路径，不是训练出有用模型。后文另给出 `512 × 8` 的可观察学习配置，它会慢得多，但更有机会看到损失或行为变化。

本指导不声称可以在这台机器上原样复现仓库全部正式训练：

- 原始 Mini 数据已有数 GB，完整数据约数十 GB；MPS 上会非常慢。
- GRPO、CISPO、PPO 和 Agent 默认还会加载 1.8B Reward Model。16GB 统一内存同时放 policy、reference、optimizer、生成激活和 Reward Model 风险很高。
- 因此本指导给 RL 使用一个**可逆的 rule-only 补丁**：传入 `--reward_model_path none` 时跳过 1.8B Reward Model，保留脚本内置的长度、格式、重复度以及 Agent 的工具/GT 奖励。
- 这能验证 RL 算法实现，但 GRPO/CISPO/PPO 的 rule-only 结果**不能当作完整 RLAIF 或回答质量提升的证据**。DPO 仍使用真实 chosen/rejected 偏好目标；Agent 仍有可验证的工具和 GT 奖励。

仓库还包含蒸馏训练，但蒸馏不是 RL，因此不列入“所有 RL”实验范围。

## 2. 当前项目在 Mac 上的几个重要事实

先记住以下约束，后面的命令已经全部按此设置：

- 必须显式传 `--device mps`。当前脚本只会自动选择 CUDA 或 CPU，不会自动选择 MPS。
- 只用单进程 `python`，不要用 `torchrun`。仓库 DDP 初始化固定为 NCCL 和 CUDA。
- 固定 `--num_workers 0`，减少 16GB 机器上的额外进程与内存抖动。
- 固定 `--use_compile 0`，先保证兼容性。
- RL 固定 `--rollout_engine torch`。SGLang/Triton 路线面向 CUDA，不适合本机。
- 当前各训练脚本把非 CUDA 设备映射成 CPU autocast 分支。因此在 MPS 上 `--dtype bfloat16` **不会启用 BF16**，训练实际为 FP32；这里传 `bfloat16` 是为了让 CUDA GradScaler 保持关闭。
- 梯度累积只改变有效 batch 和更新频率，**不会降低单个 micro-batch 的峰值内存**。OOM 时先降物理 batch、序列长度、生成长度和候选数。
- DataLoader 固定使用了 `pin_memory=True`。MPS 上相关警告通常可以忽略。

Apple 当前的 MPS 安装页要求 Apple Silicon、macOS 14+、Python 3.10+，并给出稳定版安装命令 `pip3 install torch torchvision torchaudio`：[Apple：Accelerated PyTorch training on Mac](https://developer.apple.com/metal/pytorch/)。PyTorch 的 MPS 使用说明见：[PyTorch MPS backend](https://docs.pytorch.org/docs/stable/notes/mps.html)。

## 3. 运行前准备

建议：

- 接通电源，关闭大型 IDE 索引、浏览器大量标签和本地大模型服务。
- 至少留出 10GB 可用磁盘；如果继续做 `512 × 8` 学习实验，建议留 15–20GB。
- 在“活动监视器 → 内存”观察内存压力和 Swap。
- 所有命令均从仓库自己的 `.venv` 执行，不使用系统 Python。

本机当前审计时 `/usr/bin/python3` 为 3.9.6，且没有安装 PyTorch；它不满足当前稳定版 PyTorch 的推荐条件，所以不要直接使用。

## 4. 建立本地 venv

### 4.1 安装 Python 3.11

先确认 Xcode Command Line Tools：

```bash
xcode-select -p
```

若提示未安装，再执行：

```bash
xcode-select --install
```

使用 Homebrew 安装 Python 3.11：

```bash
brew install python@3.11
python3.11 --version
```

预期看到 `Python 3.11.x`。如果 `python3.11` 没进入 PATH，可使用 Homebrew 输出的完整安装路径创建环境。

### 4.2 创建并激活环境

```bash
cd /Users/hydo/projects/minimind
python3.11 -m venv .venv
source .venv/bin/activate
python --version
python -m pip install --upgrade pip setuptools wheel
```

以后每次新开终端都先执行：

```bash
cd /Users/hydo/projects/minimind
source .venv/bin/activate
```

退出环境使用：

```bash
deactivate
```

### 4.3 安装 PyTorch 与项目依赖

```bash
python -m pip install torch torchvision torchaudio
python -m pip install -r requirements.txt
python -m pip install requests
```

训练本身不需要 FastAPI/Uvicorn；以后要运行 API 服务时再安装：

```bash
python -m pip install fastapi uvicorn
```

记录实际环境，方便复现实验：

```bash
python -m pip freeze > local_experiments/mps_venv_freeze.txt
```

`mps_venv_freeze.txt` 是本机环境快照，不需要提交到上游仓库。

## 5. 环境门禁测试

### 5.1 检查 MPS 与 Tokenizer

在仓库根目录执行：

```bash
python - <<'PY'
import platform
import torch
from transformers import AutoTokenizer

print("macOS:", platform.mac_ver()[0])
print("PyTorch:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

tokenizer = AutoTokenizer.from_pretrained("model")
print("Tokenizer size:", len(tokenizer))

x = torch.ones(4, device="mps")
print("MPS tensor:", x)
PY
```

门禁条件：

- `MPS built: True`
- `MPS available: True`
- `Tokenizer size: 6400`
- tensor 显示在 `mps:0`

如果 MPS 不可用，不要继续训练；先核对 macOS、Python 架构和 PyTorch 安装。

### 5.2 最小前后向

```bash
python - <<'PY'
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

device = "mps"
config = MiniMindConfig(hidden_size=128, num_hidden_layers=2, use_moe=False)
model = MiniMindForCausalLM(config).to(device)
x = torch.randint(0, config.vocab_size, (1, 32), device=device)
result = model(x, labels=x)
result.loss.backward()
torch.mps.synchronize()
print("loss:", float(result.loss.detach().cpu()))
print("finite:", bool(torch.isfinite(result.loss).item()))
PY
```

只要能输出有限 loss，即可进入数据和训练阶段。

## 6. 生成本地 tiny 数据

仓库原始 checkout 不包含训练 JSONL。项目已新增一个只使用 Python 标准库的生成器：

```text
scripts/create_mps_tiny_datasets.py
```

生成 smoke 数据：

```bash
cd /Users/hydo/projects/minimind
source .venv/bin/activate
python scripts/create_mps_tiny_datasets.py --profile smoke
```

它会创建：

```text
dataset/mps_tiny/
├── manifest.json
├── pretrain.jsonl             # 96 条
├── sft.jsonl                  # 64 条，含普通问答和 Tool Call
├── lora_identity.jsonl        # 32 条
├── dpo.jsonl                  # 32 个偏好对
├── rlaif.jsonl                # 8 个 prompt
└── agent_rl_math.jsonl        # 4 个带工具与 gt 的 prompt
```

生成器默认拒绝覆盖已有文件。确实要重建时使用：

```bash
python scripts/create_mps_tiny_datasets.py --profile smoke --overwrite
```

这些数据是有意重复的小样本，只能用于检查流程或做过拟合实验，不能用于评估泛化能力。

### 6.1 检查 JSONL 和 Dataset 输出

```bash
wc -l dataset/mps_tiny/*.jsonl
python - <<'PY'
from transformers import AutoTokenizer
from dataset.lm_dataset import PretrainDataset, SFTDataset, DPODataset, AgentRLDataset

tok = AutoTokenizer.from_pretrained("model")
pt = PretrainDataset("dataset/mps_tiny/pretrain.jsonl", tok, max_length=64)
sft = SFTDataset("dataset/mps_tiny/sft.jsonl", tok, max_length=256)
dpo = DPODataset("dataset/mps_tiny/dpo.jsonl", tok, max_length=128)
agent = AgentRLDataset("dataset/mps_tiny/agent_rl_math.jsonl", tok, max_length=256)

pt_x, pt_y = pt[0]
sft_x, sft_y = sft[0]
print("pretrain:", pt_x.shape, pt_y.shape)
print("sft:", sft_x.shape, "supervised tokens:", int((sft_y != -100).sum()))
print("dpo keys:", sorted(dpo[0]))
print("agent keys:", sorted(agent[0]), "gt:", agent[0]["gt"])

assert pt_x.shape == (64,)
assert sft_x.shape == (256,)
assert (sft_y != -100).any()
assert set(dpo[0]) == {"x_chosen", "y_chosen", "mask_chosen", "x_rejected", "y_rejected", "mask_rejected"}
assert agent[0]["tools"] and agent[0]["gt"]
print("dataset gate: PASS")
PY
```

## 7. 为本地 rule-only RL 应用可逆补丁

当前三个 RL 入口都会无条件实例化 1.8B Reward Model。仓库新增的补丁只做一件事：当路径是 `none`、`off` 或空字符串时，让 `LMForRewardModel.get_score()` 返回 `0.0`；默认路径和正式 Reward Model 行为不变。

先检查，再应用：

```bash
cd /Users/hydo/projects/minimind
git apply --check local_experiments/mps_rule_reward.patch
git apply local_experiments/mps_rule_reward.patch
git diff -- trainer/trainer_utils.py
```

预期 diff 只涉及 `LMForRewardModel`。后面的 GRPO、CISPO、PPO、Agent 命令必须同时传：

```text
--reward_model_path none
```

完成实验后可撤销：

```bash
git apply -R --check local_experiments/mps_rule_reward.patch
git apply -R local_experiments/mps_rule_reward.patch
```

如果 `git apply --check` 失败，说明 `trainer/trainer_utils.py` 与补丁基线不同或已有重叠修改。不要强制应用；先查看 `git diff -- trainer/trainer_utils.py` 并手工合并同等逻辑。

## 8. 输出目录与权重依赖

创建输出目录：

```bash
mkdir -p out checkpoints
```

本指导的权重依赖为：

```text
mps_dense_pretrain_128.pth
        │
        └──> mps_dense_sft_128.pth
                 ├──> mps_lora_identity_128.pth  （仅 LoRA adapter）
                 ├──> mps_dpo_128.pth
                 ├──> mps_grpo_128.pth
                 ├──> mps_cispo_128.pth
                 ├──> mps_ppo_actor_128.pth
                 └──> mps_agent_128.pth

mps_moe_pretrain_128_moe.pth
        │
        └──> mps_moe_sft_128_moe.pth
```

必须遵守：

- 训练命令从 `trainer/` 目录运行，因为代码使用 `../model`、`../out` 等相对路径。
- `--from_weight` 只填前缀，例如 `mps_dense_sft`；不要填路径或 `.pth`。
- 上下游的 `hidden_size`、`num_hidden_layers` 和 `use_moe` 必须一致。
- Dense 和 MoE 是两条独立权重链，不能互相加载。
- LoRA 文件只含 adapter，不能直接作为 GRPO/PPO 的基础权重。
- 每个 RL 算法都从同一个 Dense SFT 分叉，互不覆盖，也不需要串行加载前一个 RL 权重。

## 9. Smoke 实验：Dense Pretrain

```bash
cd /Users/hydo/projects/minimind/trainer
python train_pretrain.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 4 \
  --accumulation_steps 1 \
  --max_seq_len 64 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/pretrain.jsonl \
  --from_weight none \
  --save_weight mps_dense_pretrain \
  --log_interval 1 \
  --save_interval 12 \
  --use_compile 0
```

验收：

- 全程没有 OOM、unsupported op、NaN 或 Inf。
- 日志约有 24 个 loader step。
- 初始随机模型的交叉熵通常在 `ln(6400) ≈ 8.76` 附近；tiny 数据重复时应总体下降，但不要求每一步单调。
- 生成 `../out/mps_dense_pretrain_128.pth`。
- 生成 `../checkpoints/mps_dense_pretrain_128_resume.pth`。

## 10. Smoke 实验：Dense SFT

SFT 使用 `max_seq_len=256`，以尽量保留 tiny 数据中的 Tool Call 模板。

```bash
python train_full_sft.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 2 \
  --accumulation_steps 1 \
  --max_seq_len 256 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/sft.jsonl \
  --from_weight mps_dense_pretrain \
  --save_weight mps_dense_sft \
  --log_interval 1 \
  --save_interval 16 \
  --use_compile 0
```

验收：

- 日志约有 32 个 loader step，loss 有限。
- 数据门禁中 `supervised tokens` 大于 0，说明 assistant 段确实参与监督。
- 生成 `../out/mps_dense_sft_128.pth`。

## 11. Smoke 实验：LoRA

LoRA 从 Dense SFT 加载完整基础模型，只训练低秩 adapter：

```bash
python train_lora.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 2 \
  --batch_size 4 \
  --accumulation_steps 1 \
  --max_seq_len 128 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/lora_identity.jsonl \
  --from_weight mps_dense_sft \
  --lora_name mps_lora_identity \
  --log_interval 1 \
  --save_interval 8 \
  --use_compile 0
```

验收：

- 日志打印 LoRA 参数量和占比；可训练参数应只来自名称含 `lora` 的参数。
- 生成 `../out/mps_lora_identity_128.pth`。
- 这个文件只是 adapter，体积应明显小于完整 Dense 权重。

## 12. Smoke 实验：MoE Pretrain → SFT

MoE 必须从头建立自己的权重链。

### 12.1 MoE Pretrain

```bash
python train_pretrain.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 1 \
  --epochs 1 \
  --batch_size 2 \
  --accumulation_steps 1 \
  --max_seq_len 64 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/pretrain.jsonl \
  --from_weight none \
  --save_weight mps_moe_pretrain \
  --log_interval 1 \
  --save_interval 24 \
  --use_compile 0
```

验收：

- 日志中的模型参数量高于同尺寸 Dense，并显示 `aux_loss`。
- `loss`、`logits_loss` 和 `aux_loss` 均有限。
- 生成 `../out/mps_moe_pretrain_128_moe.pth`。

### 12.2 MoE SFT

```bash
python train_full_sft.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 1 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 1 \
  --max_seq_len 256 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/sft.jsonl \
  --from_weight mps_moe_pretrain \
  --save_weight mps_moe_sft \
  --log_interval 1 \
  --save_interval 32 \
  --use_compile 0
```

验收生成 `../out/mps_moe_sft_128_moe.pth`。不要把 `mps_dense_pretrain` 作为这里的 `from_weight`。

## 13. Smoke 实验：DPO

DPO 同时持有 policy 和冻结的 reference，峰值内存比普通 SFT 高，但此 `128 × 2` 配置很小。

```bash
python train_dpo.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 1 \
  --max_seq_len 128 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/dpo.jsonl \
  --from_weight mps_dense_sft \
  --save_weight mps_dpo \
  --log_interval 1 \
  --save_interval 16 \
  --use_compile 0
```

验收：

- 初始 DPO loss 常在 `ln(2) ≈ 0.693` 附近。
- loss 和 aux loss 有限。
- 生成 `../out/mps_dpo_128.pth`。

## 14. Smoke 实验：GRPO

先确认第 7 节补丁已经应用。`num_generations` 不能降为 1，否则组内相对优势失去意义。

```bash
python train_grpo.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 1 \
  --max_seq_len 64 \
  --max_gen_len 32 \
  --num_generations 2 \
  --thinking_ratio 0 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/rlaif.jsonl \
  --from_weight mps_dense_sft \
  --save_weight mps_grpo \
  --loss_type grpo \
  --reward_model_path none \
  --rollout_engine torch \
  --log_interval 1 \
  --save_interval 4 \
  --use_compile 0
```

验收：

- 日志包含有限的 `Reward`、`KL_ref`、`Adv Std`、`Actor Loss` 和响应长度。
- 生成 `../out/mps_grpo_128.pth`。
- rule-only 奖励可能让部分组的两个候选得到同分，导致 `Adv Std=0`。烟测允许偶发同分；若长期为 0，则只是没有有效学习信号，不能据此判断 GRPO 有效果。

## 15. Smoke 实验：CISPO

CISPO 与 GRPO 共用同一脚本，必须显式设置不同的 loss 和保存前缀：

```bash
python train_grpo.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 1 \
  --max_seq_len 64 \
  --max_gen_len 32 \
  --num_generations 2 \
  --thinking_ratio 0 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/rlaif.jsonl \
  --from_weight mps_dense_sft \
  --save_weight mps_cispo \
  --loss_type cispo \
  --reward_model_path none \
  --rollout_engine torch \
  --log_interval 1 \
  --save_interval 4 \
  --use_compile 0
```

验收生成 `../out/mps_cispo_128.pth`，且没有覆盖 GRPO 文件。

## 16. Smoke 实验：PPO

PPO 同时使用 actor、reference 和 critic，是本指导中内存与实现复杂度最高的 Dense RL 阶段之一。保持 batch 和 mini-batch 都为 1：

```bash
python train_ppo.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 1 \
  --mini_batch_size 1 \
  --ppo_update_iters 1 \
  --accumulation_steps 1 \
  --max_seq_len 64 \
  --max_gen_len 32 \
  --thinking_ratio 0 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/rlaif.jsonl \
  --from_weight mps_dense_sft \
  --save_weight mps_ppo_actor \
  --reward_model_path none \
  --rollout_engine torch \
  --log_interval 1 \
  --save_interval 4 \
  --use_compile 0
```

验收：

- `Reward`、`KL_ref`、`Approx KL`、`ClipFrac` 和 `Critic Loss` 均为有限值。
- 刚开始 `Approx KL` 应接近 0；`ClipFrac` 不应每一步都接近 1。
- 生成 `../out/mps_ppo_actor_128.pth`。

不要在 16GB Mac 上把 PPO smoke 随意改成 MoE；PPO 本身已有三份主要模型状态。

## 17. Smoke 实验：Agentic RL

Agent 使用数学工具、模拟执行结果和 `gt`。即使跳过 Reward Model，仍保留比普通 rule-only GRPO/PPO 更明确的可验证奖励。

工具 schema 会增加 prompt 长度，因此这里保留 `max_seq_len=256`：

```bash
python train_agent.py \
  --device mps \
  --dtype bfloat16 \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --epochs 1 \
  --batch_size 1 \
  --accumulation_steps 1 \
  --max_seq_len 256 \
  --max_gen_len 32 \
  --max_total_len 384 \
  --num_generations 2 \
  --thinking_ratio 0 \
  --num_workers 0 \
  --data_path ../dataset/mps_tiny/agent_rl_math.jsonl \
  --from_weight mps_dense_sft \
  --save_weight mps_agent \
  --loss_type cispo \
  --reward_model_path none \
  --rollout_engine torch \
  --log_interval 1 \
  --save_interval 2 \
  --debug_mode \
  --debug_interval 1 \
  --use_compile 0
```

验收：

- 日志包含有限的 `Reward`、`KL`、`GrpStd`、`AdvStd`、`Loss` 和 `AvgLen`。
- debug 输出能显示两条 generation 及各自奖励。
- 生成 `../out/mps_agent_128.pth`。

随机初始化后只做很少 SFT 的 `128 × 2` 模型很可能还不会稳定地产生合法 Tool Call。此时只说明 Agent 训练代码路径已跑通，不说明工具能力已学会。要观察工具奖励，应先增加 Tool Call SFT 数据/epoch，或升级到第 21 节的 `512 × 8` 配置。

训练结束后返回根目录：

```bash
cd /Users/hydo/projects/minimind
```

## 18. 检查全部产物

```bash
find out -maxdepth 1 -type f -name 'mps_*.pth' -print | sort
```

至少应看到：

```text
out/mps_agent_128.pth
out/mps_cispo_128.pth
out/mps_dense_pretrain_128.pth
out/mps_dense_sft_128.pth
out/mps_dpo_128.pth
out/mps_grpo_128.pth
out/mps_lora_identity_128.pth
out/mps_moe_pretrain_128_moe.pth
out/mps_moe_sft_128_moe.pth
out/mps_ppo_actor_128.pth
```

同时检查文件非空：

```bash
du -h out/mps_*.pth
```

## 19. 保存、加载与推理烟测

`eval_llm.py` 是交互式脚本。运行后输入 `0`，会执行内置问题。tiny 模型的输出可能是乱码或无意义文本；烟测验收是成功加载并生成，不是回答正确。

### 19.1 Dense SFT

```bash
python eval_llm.py \
  --load_from model \
  --save_dir out \
  --weight mps_dense_sft \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --device mps \
  --max_new_tokens 32 \
  --temperature 0.2
```

### 19.2 Dense SFT + LoRA

```bash
python eval_llm.py \
  --load_from model \
  --save_dir out \
  --weight mps_dense_sft \
  --lora_weight mps_lora_identity \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --device mps \
  --max_new_tokens 32 \
  --temperature 0.2
```

### 19.3 MoE SFT

```bash
python eval_llm.py \
  --load_from model \
  --save_dir out \
  --weight mps_moe_sft \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 1 \
  --device mps \
  --max_new_tokens 32 \
  --temperature 0.2
```

要检查任一 RL 权重，把 Dense SFT 命令中的 `--weight` 分别换成：

```text
mps_dpo
mps_grpo
mps_cispo
mps_ppo_actor
mps_agent
```

### 19.4 Agent Tool Call 入口

```bash
cd /Users/hydo/projects/minimind/scripts
python eval_toolcall.py \
  --backend local \
  --load_from ../model \
  --save_dir ../out \
  --weight mps_agent \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --use_moe 0 \
  --device mps \
  --max_new_tokens 64 \
  --temperature 0.2
cd ..
```

输入 `0` 执行内置案例。检查模型是否输出可解析的 `<tool_call>`、工具名/参数是否正确、工具返回后是否能终止并给出最终回答。tiny smoke 很可能不能通过能力测试，记录实际结果即可。

## 20. 断点续训实验

`--from_weight` 和 `--from_resume` 是两套机制：

- `--from_weight` 从 `out/*.pth` 只加载模型权重，开始一个新训练阶段。
- `--from_resume 1` 从 `checkpoints/*_resume.pth` 恢复模型、optimizer、epoch 和 step。

最真实的验证方式：选择 Dense Pretrain 或 SFT，把 `--save_interval` 设为 5；看到第 5 步 checkpoint 写完后按 `Ctrl+C`，再用**完全相同的命令**加：

```text
--from_resume 1
```

验收日志应提示跳过已经完成的 step，并从下一步继续。不要同时改 `hidden_size`、层数、MoE 开关或保存前缀。

如果训练已经完整跑完，再以相同 epoch 数 resume，可能只会跳过已经完成的数据；这不算失败，但也没有验证后续更新。应在中途 checkpoint 上测试。

## 21. 从 smoke 升级到可观察学习实验

smoke 全通过后，再生成到独立目录，避免覆盖：

```bash
python scripts/create_mps_tiny_datasets.py \
  --profile study \
  --output-dir dataset/mps_study
```

推荐统一使用 `hidden_size=512`、`num_hidden_layers=8`。该配置明显更慢；先只升级 Dense Pretrain → SFT → LoRA，再逐项增加 RL。所有阶段要使用新的 `study_*` 保存前缀，不能读取 128 模型。

| 阶段 | 序列/生成建议 | 物理 batch | accumulation | 备注 |
|---|---:|---:|---:|---|
| Dense Pretrain | seq 256 | 1 | 16 | 先跑 100 step 观察内存与速度 |
| Dense SFT | seq 256–384 | 1 | 8 | Tool Call 样本优先 384 |
| LoRA | seq 256–384 | 1 | 4 | 最适合做行为变化实验 |
| MoE Pretrain | seq 128 | 1 | 16 | 独立 `study_moe_*` 权重链 |
| MoE SFT | seq 128–256 | 1 | 8 | OOM 先降 seq，不靠 accumulation |
| DPO | seq 256 | 1 | 4 | 同时驻留 policy/ref |
| GRPO/CISPO | prompt 128，gen 64，G=2 | 1 | 2 | 先保持 rule-only |
| PPO | prompt 128，gen 64，mini=1 | 1 | 1 | 不建议改成 MoE |
| Agent | prompt 256，gen 64，total 512，G=2 | 1 | 2 | 先强化 Tool Call SFT |

操作方法是复制前面的命令，并同时修改：

```text
--hidden_size 512
--num_hidden_layers 8
--data_path ../dataset/mps_study/<对应文件>
--save_weight study_<阶段名>    # LoRA 使用 --lora_name
--from_weight study_<上游前缀>
```

建议分两级验收：

1. **100-step 稳定性**：没有 OOM/NaN，内存压力保持绿色，Swap 不持续增长，单步时间没有在预热后劣化两倍以上。
2. **行为验收**：留出未参与训练的固定提示；比较 SFT、LoRA、DPO/RL 前后输出，而不是只看训练 loss。

推荐观察：

- Pretrain：初始 CE 接近 8.76，重复数据上明显下降。
- SFT：assistant supervised tokens 非零，固定问答格式更稳定。
- LoRA：只有 LoRA 参数可训练；adapter 加载后身份回答改变，基础权重文件未改变。
- DPO：chosen 相对 rejected 的 log-prob margin 上升；初始 loss 约 0.693。
- GRPO/CISPO：至少部分 group 的奖励标准差非零，Adv/KL 有限，生成不总是打满长度。
- PPO：critic loss 有限，初期 approximate KL 接近 0，clip fraction 不长期极高。
- Agent：合法 Tool Call、正确参数、工具执行、最终 GT 命中率逐步提高。

即使是 `512 × 8`，这些合成小数据也只适合局部过拟合和算法观察，不是正式能力训练。

## 22. 内存监控与停止条件

训练期间打开“活动监视器 → 内存”。出现以下任一情况就停止当前进程并缩小配置：

- 内存压力持续黄色或进入红色。
- Swap 连续增长，且训练步耗时越来越长。
- Python 进程内存接近约 12GB 并仍持续增长。
- 预热后单步速度持续下降到原来的二分之一以下。
- loss、KL、reward、critic loss 出现 NaN/Inf。
- 重复出现 MPS OOM、command buffer 或 unsupported operator 错误。

降配顺序：

1. `batch_size` 降到 1；
2. RL 的 `max_gen_len` 减半；
3. `max_seq_len` 减半；
4. GRPO/CISPO/Agent 的 `num_generations` 降到 2，但不要降到 1；
5. 保持物理 batch 小，再用 accumulation 恢复有效 batch；
6. 仍失败则在 CPU 上做该阶段的代码烟测，或把正式训练迁移到 NVIDIA/云端。

不要设置 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0` 来绕过内存保护；PyTorch 文档明确说明这可能导致系统级 OOM：[MPS environment variables](https://docs.pytorch.org/docs/stable/mps_environment_variables.html)。

## 23. 常见故障

### `python: command not found` 或导入了系统 Python

```bash
cd /Users/hydo/projects/minimind
source .venv/bin/activate
which python
python --version
```

`which python` 应指向项目 `.venv/bin/python`。

### `MPS backend out of memory`

先降物理 batch、生成长度和序列长度。提高 accumulation 不会降低当前 micro-batch 峰值。关闭其他占内存进程后重试。

### 某个算子不支持 MPS

可仅为定位问题临时启动 CPU fallback：

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python <原命令>
```

如果能运行但极慢，说明有算子回落 CPU；记录报错和 PyTorch 版本。不要把 fallback 当作默认性能方案。

### `FileNotFoundError: ../model` 或找不到数据

训练脚本必须从 `trainer/` 运行；推理脚本按本指导指定目录运行。先用 `pwd` 确认当前位置。

### `size mismatch` 或载入错误权重

检查 `hidden_size`、`num_hidden_layers`、`use_moe` 和 `from_weight`。文件名不包含层数，因此相同 hidden、不同层数也可能误选同名文件。

### GRPO/Agent 的 `Adv Std` 或 `GrpStd` 长期为 0

两个候选拿到了相同规则奖励。先打开 debug 比较生成；增加可区分奖励、候选数或使用真实 Reward Model。烟测能继续，但没有有效相对策略梯度。

### Agent 不调用工具

先提高 SFT 中完整 Tool Call 样本比例和 epoch，确认模板没有被截断，再做 Agent RL。RL 很难从一个完全不会输出合法工具格式的随机策略开始学习。

### FP16/BF16 参数似乎没生效

这是当前代码行为：MPS 被分到 `nullcontext()`，训练实际 FP32。要真正启用 MPS autocast，需要另行修改每个 trainer 的 autocast 和 scaler 逻辑，并逐算法验证数值稳定性；不属于本次最稳妥烟测范围。

## 24. 最终验收清单

- [ ] `.venv` 使用 Python 3.11，PyTorch 能看到 MPS。
- [ ] Tokenizer 词表为 6400，最小前后向 loss 有限。
- [ ] 六类 tiny JSONL 均生成且 Dataset 门禁通过。
- [ ] Dense Pretrain、Dense SFT 权重生成并能重新加载。
- [ ] LoRA adapter 生成，参数量显著小于基础模型。
- [ ] MoE Pretrain、MoE SFT 独立链路通过，aux loss 有限。
- [ ] DPO loss 有限并输出权重。
- [ ] GRPO 使用 `loss_type=grpo` 跑通。
- [ ] CISPO 使用独立前缀跑通，没有覆盖 GRPO。
- [ ] PPO 的 actor/critic 指标有限并输出 actor 权重。
- [ ] Agent 的两候选 rollout、工具/GT reward 路径和保存加载通过。
- [ ] 全程无 NaN/Inf，内存压力和 Swap 可控。
- [ ] 实验记录包含环境、配置、耗时、峰值内存、起止 loss/reward 和输出文件。

完成这些项目后，可以准确地说：**本机已经跑通 MiniMind 的 Dense、LoRA、MoE、DPO、GRPO、CISPO、PPO 与 Agentic RL 缩小版全链路**；但不能把 rule-only RL smoke 的结果表述为完成了带 1.8B Reward Model 的正式 RLAIF 复现。
