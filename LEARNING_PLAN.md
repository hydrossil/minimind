# MiniMind 项目学习计划

> 适用版本：当前仓库的 MiniMind-3 主线（以 `README.md` 中 2026-04-01 版本说明为准）  
> 建议周期：8 周，每周 8～10 小时；已有 Transformer 与 PyTorch 基础时可压缩到 4～5 周  
> 核心目标：走通并解释 `文本 → Token → Dataset → 模型前向 → Loss → 反向传播 → 权重 → 生成 → 服务` 的完整链路

## 1. 学习完成后的能力目标

完成核心路线后，应能够：

1. 独立运行 MiniMind 的 Transformers 权重和原生 PyTorch 权重，并解释两种加载路径的区别。
2. 说清 MiniMind-3 的 Decoder-Only、RMSNorm、RoPE、GQA、SwiGLU、KV Cache、Dense/MoE 等核心设计。
3. 看懂 Pretrain、SFT 数据如何被编码，尤其是 SFT 中只对 `assistant` 输出计算损失的标签掩码。
4. 用小数据完成一次从零预训练、SFT、推理的闭环，并能根据资源切换到完整 mini 数据复现。
5. 至少完成 LoRA、DPO、蒸馏、GRPO/CISPO、Agentic RL 中的一条选修路线。
6. 建立固定评测集，对训练前后的质量、速度、显存和工具调用格式进行对比。
7. 能修改一个模块、提出假设、设计对照实验，并写出可复现的实验报告。

## 2. 总体学习流程

```text
环境与基线推理
      ↓
Tokenizer 与 Chat Template
      ↓
Dataset、Label 与 Loss Mask
      ↓
模型结构与单次 Forward
      ↓
Pretrain：从零学会续写
      ↓
SFT：学会对话、指令与 Tool Call
      ↓
基础评测与服务化
      ↓
LoRA / DPO / 蒸馏 / RLAIF / Agentic RL（按目标选修）
      ↓
独立改造与结业项目
```

其中，Pretrain 和 SFT 是项目的必学主线；MoE、蒸馏和强化学习应在主线完全跑通后学习。

## 3. 开始前的准备

### 3.1 必要基础

开始前至少应熟悉：

- Python：类、迭代器、上下文管理器和命令行参数。
- PyTorch：`nn.Module`、张量形状、自动求导、AdamW、DataLoader。
- 深度学习：交叉熵、反向传播、学习率、梯度累积和梯度裁剪。
- Transformer：Embedding、自注意力、前馈网络、残差连接和自回归生成。

若这些概念较陌生，可先用 3～5 天实现一个只有单头注意力的小型字符语言模型，再进入本项目。

### 3.2 环境与资源分级

项目参考环境是 Python 3.10、CUDA 12.2 和 RTX 3090 24GB。先安装与本机加速后端匹配的 PyTorch，再安装 [requirements.txt](./requirements.txt)。

当前 `requirements.txt` 中的 `torch/torchvision` 是注释项，不会随其他依赖自动安装；当前仓库也尚未包含发布权重、训练 JSONL、`out/` 或 `checkpoints/`，第一次实践前需要按 README 只下载所在阶段必需的文件。

本计划编写时，本机只有 `/usr/bin/python3` 3.9.6，未配置 `python` 命令，也未安装 PyTorch。所以下文命令默认你已经创建并激活 Python 3.10+ 的独立环境，使 `python` 指向该环境，并完成下面的环境门禁：

```text
python --version                  → 3.10+
import torch                     → 成功
import transformers, datasets    → 成功
加载 model/ tokenizer            → vocab size = 6400
确认实际 device                  → cuda / mps / cpu
```

`requirements.txt` 也不是所有选修入口的完整依赖清单：API 服务使用 FastAPI/Uvicorn，rollout 使用 Requests，lm-eval、SGLang 和 vLLM 等需到对应阶段再单独安装。不要为了第一周推理一次性安装所有高级组件。

| 资源 | 推荐学习方式 | 暂缓内容 |
|---|---|---|
| 仅 CPU / MPS | 下载权重做推理；使用 `hidden_size=128, layers=2` 和数百条数据做流程烟雾测试 | 完整数据训练、PPO、GRPO、Agentic RL |
| 单卡普通 GPU | 先做小配置；通过减小 `batch_size/max_seq_len`、增加梯度累积逐步放大 | 不要一开始训练 MoE 或在线 RL |
| 单卡 3090 24GB | 可复现 Dense mini 主线；README 估算 Pretrain + SFT 各 1 epoch 共约 2.31 小时 | RL 仍需额外奖励模型和 rollout 成本 |
| 多卡 GPU | 主线完成后再学习 DDP、SGLang rollout 和 Agentic RL | 不要用多卡复杂度替代对单卡流程的理解 |

脚本默认只会在 CUDA 可用时自动选择 GPU，否则落到 CPU；Apple Silicon 用户需要显式传入 `--device mps`，并把兼容性问题与模型代码问题分开排查。DDP 的 NCCL 路线面向 NVIDIA GPU。

数据无需全部下载。核心主线只需要：

- `pretrain_t2t_mini.jsonl`：约 1.2GB。
- `sft_t2t_mini.jsonl`：约 1.6GB。
- `dpo.jsonl`：学习 DPO 时再下载。
- `rlaif.jsonl`：学习 PPO/GRPO/CISPO 时再下载。
- `agent_rl.jsonl` 或 `agent_rl_math.jsonl`：学习 Agentic RL 时再下载。

mini 主线的原始 JSONL 共约 2.8GB；考虑 Hugging Face Arrow 缓存、权重与恢复点，建议预留 8～12GB。完整主线 Pretrain + SFT 数据约 24GB，建议预留至少 50GB。

README 的成本表按 **1 epoch** 估算，而当前 Pretrain/SFT 脚本默认均为 **2 epochs**。另外，README 对 `pretrain_t2t_mini` 给出的经验长度约为 768 tokens，当前 `train_pretrain.py` 默认值则是 340；这两者面向的实验设定不同。实际运行前应先查看脚本 `--help`，显式记录自己使用的 epoch、序列长度和 batch 配置。

### 3.3 建立学习记录

建议每次实验固定记录：

- 日期、Git 提交版本、硬件和 Python/PyTorch 版本。
- 数据文件、样本数、模型配置、随机种子和完整命令。
- 初始/最终 loss、训练时间、峰值显存、生成速度。
- 固定提示词的原始输出，而不只记录主观结论。
- 本次实验只改变了哪个变量，以及是否支持原假设。

## 4. 八周学习安排

### 第 1 周：建立全局认识并跑通推理

#### 学习目标

- 理解 MiniMind 是一个包含完整 LLM 生命周期的教学项目，而不只是一个聊天模型。
- 分清原生 `.pth` 权重、Transformers 模型目录、Pretrain 权重与 SFT 权重。
- 跑通一次推理，得到后续训练的基线输出。

#### 阅读顺序

1. [README.md](./README.md) 的“项目介绍”“快速开始”“模型”“主要训练”部分。
2. [eval_llm.py](./eval_llm.py)：重点看 `init_model`、Chat Template 和 `generate` 调用。
3. [model/model_minimind.py](./model/model_minimind.py) 中 `MiniMindForCausalLM.generate`，本周只看生成循环，不深挖网络结构。

#### 动手任务

在仓库根目录执行以下二选一的推理路径：

```bash
# 已下载 Transformers 格式模型
python eval_llm.py --load_from ./minimind-3 --max_new_tokens 256

# 已将原生 full_sft 权重放入 out/
python eval_llm.py --load_from ./model --weight full_sft --max_new_tokens 256
```

建立 8～12 条固定提示词，至少覆盖：事实问答、解释、代码、中文、英文、多轮对话、简单数学和格式遵循。分别改变：

- `temperature`：观察随机性。
- `top_p`：观察候选分布截断。
- `historys`：观察多轮上下文。
- `open_thinking`：观察模板层的自适应思考开关。

#### 本周验收

- 能画出“提示词 → Chat Template → Tokenizer → Generate → Decode”的流程。
- 能解释为什么 Pretrain 权重直接拼接文本，而 SFT 权重需要对话模板。
- 保存一份基线输出和 tokens/s，后面每个阶段都用相同提示词比较。

### 第 2 周：Tokenizer、Chat Template 与数据集

#### 学习目标

- 理解 6400 词表对小模型参数量的影响。
- 理解 BOS/EOS/PAD、`<think>`、`<tool_call>`、`<tool_response>` 等特殊标记。
- 看懂 Pretrain、SFT、DPO、RLAIF、Agent RL 五类数据进入模型前的差异。

#### 阅读顺序

1. [model/tokenizer_config.json](./model/tokenizer_config.json) 与 [model/tokenizer.json](./model/tokenizer.json)。
2. [trainer/train_tokenizer.py](./trainer/train_tokenizer.py)：只理解训练过程，不要覆盖主线 tokenizer。
3. [dataset/lm_dataset.py](./dataset/lm_dataset.py)：依次阅读：
   - `PretrainDataset`
   - `SFTDataset.create_chat_prompt`
   - `SFTDataset.generate_labels`
   - `DPODataset`
   - `RLAIFDataset`
   - `AgentRLDataset`

#### 动手任务

1. 随机查看 5 条 Pretrain 和 5 条 SFT 样本。
2. 对同一段中英文文本执行 encode/decode，记录 token 数和字符/token 比。
3. 打印一条 SFT 样本应用 Chat Template 后的完整文本。
4. 将 `input_ids` 与 `labels` 逐 token 对齐打印，确认：
   - 用户、系统和 padding 位置为 `-100`。
   - 主要只在 assistant 回复位置计算交叉熵。
5. 查看一条 Tool Call 样本如何从 OpenAI 风格消息展开成特殊标记。

Tokenizer 重训只作为隔离实验，输出到新的临时目录；不要替换 `model/` 下的主线 tokenizer，否则现有权重和模板会失去兼容性。

#### 本周验收

- 能解释 `max_seq_len` 表示 token 数而不是字符数。
- 能说明 Pretrain 与 SFT 虽然都使用 next-token loss，但监督位置为什么不同。
- 能手工指出一条对话中哪些 token 参与 loss。

### 第 3 周：吃透 MiniMind-3 模型结构

#### 学习目标

- 从张量形状角度走通一次完整前向传播。
- 理解 Dense 与 MoE 的公共部分和分叉点。
- 理解训练 forward 与带 KV Cache 的逐 token 生成的差异。

#### 代码阅读顺序

按以下顺序阅读 [model/model_minimind.py](./model/model_minimind.py)：

1. `MiniMindConfig`
2. `RMSNorm`
3. `precompute_freqs_cis` 与 `apply_rotary_pos_emb`
4. `repeat_kv` 与 `Attention`
5. `FeedForward`
6. `MOEFeedForward`
7. `MiniMindBlock`
8. `MiniMindModel`
9. `MiniMindForCausalLM.forward`
10. `MiniMindForCausalLM.generate`

默认 Dense 配置的关键形状如下：

| 节点 | 形状/配置 |
|---|---|
| 输入 | `[batch, seq]` |
| Embedding | `[batch, seq, 768]` |
| Query | 8 heads，每头 96 维 |
| Key/Value | 4 heads，每头 96 维；通过 `repeat_kv` 对齐 Query heads |
| Block | 8 层 Pre-Norm Transformer Decoder |
| Logits | `[batch, seq, 6400]` |
| MoE | 4 experts，top-1 routing，并加入 router auxiliary loss |

#### 动手任务

1. 实例化 `hidden_size=128, num_hidden_layers=2` 的模型，输入随机 token，打印每个关键节点的 shape。
2. 分别实例化 Dense 和 MoE，比较总参数量、激活参数量和单次 forward 时间。
3. 关闭 Flash Attention，确认普通 causal mask 分支的输出形状一致。
4. 用相同提示词对比启用/关闭 KV Cache 的结果和生成速度。
5. 手工推导 `labels[..., 1:]` 为什么对应 next-token prediction。

#### 本周验收

- 不看代码也能画出一个 MiniMindBlock。
- 能解释 GQA 中 8 个 Q heads 与 4 个 KV heads 如何配合。
- 能解释 RoPE、causal mask、KV Cache、权重绑定和 MoE auxiliary loss 各自解决什么问题。

### 第 4 周：从零预训练

#### 学习目标

- 看懂完整训练循环和工程设施。
- 理解学习率、混合精度、梯度累积、裁剪、DDP、保存与断点续训。
- 完成至少一次能保存权重的 Pretrain 烟雾实验。

#### 阅读顺序

1. [trainer/trainer_utils.py](./trainer/trainer_utils.py)：`get_lr`、`init_model`、`lm_checkpoint`、`init_distributed_mode`。
2. [trainer/train_pretrain.py](./trainer/train_pretrain.py)：沿“参数 → 模型/数据 → forward → backward → optimizer → checkpoint”跟读。

#### 路径 A：低资源烟雾实验

先从 `pretrain_t2t_mini.jsonl` 抽取约 256～1000 条数据到一个新的学习用 JSONL 文件。以下命令需在 `trainer/` 目录执行；CPU 示例仅用于验证流程，不期待得到可用模型：

```bash
python train_pretrain.py \
  --data_path ../dataset/study/pretrain_1k.jsonl \
  --save_weight pretrain_study \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --max_seq_len 128 \
  --batch_size 4 \
  --accumulation_steps 1 \
  --epochs 1 \
  --num_workers 0 \
  --log_interval 10 \
  --device cpu \
  --dtype bfloat16
```

#### 路径 B：3090 完整 mini 复现

先保留默认 Dense 配置，使用完整 `pretrain_t2t_mini.jsonl` 跑 1 epoch；第一轮不要同时修改模型结构、数据和优化器参数。

```bash
cd trainer
python train_pretrain.py --epochs 1
cd ..
```

若已配置 SwanLab，再按需增加 `--use_wandb` 记录曲线。

若训练中断，使用 `--from_resume 1` 恢复。训练脚本默认把推理权重写入 `out/`，把含优化器等状态的恢复点写入 `checkpoints/`。

#### 本周验收

- `out/` 中出现与模型配置匹配的 Pretrain 权重。
- 能解释 `loss = res.loss + res.aux_loss`，并说明 Dense 模型的 auxiliary loss 情况。
- 至少画出一条 loss 曲线，并检查它是否总体下降。
- 使用根目录的 `eval_llm.py --weight pretrain...` 做续写测试，记录“只会续写、还不会稳定对话”的表现。

### 第 5 周：SFT、Tool Calling 与自适应思考

#### 学习目标

- 理解 SFT 如何从 Pretrain 权重继续训练。
- 理解 Chat Template、assistant-only labels 和能力行为之间的关系。
- 跑通对话、Tool Call 和 `open_thinking` 推理路径。

#### 阅读顺序

1. [trainer/train_full_sft.py](./trainer/train_full_sft.py)。
2. 回看 [dataset/lm_dataset.py](./dataset/lm_dataset.py) 的 `SFTDataset`。
3. [scripts/eval_toolcall.py](./scripts/eval_toolcall.py)。
4. [scripts/serve_openai_api.py](./scripts/serve_openai_api.py) 中消息解析与流式生成部分。

#### 路径 A：延续低资源烟雾实验

从 SFT mini 数据抽取学习子集，并确保模型配置与第 4 周的权重完全一致：

以下训练命令仍需在 `trainer/` 目录执行。

```bash
python train_full_sft.py \
  --data_path ../dataset/study/sft_1k.jsonl \
  --from_weight pretrain_study \
  --save_weight full_sft_study \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --max_seq_len 128 \
  --batch_size 4 \
  --accumulation_steps 1 \
  --epochs 1 \
  --num_workers 0 \
  --log_interval 10 \
  --device cpu \
  --dtype bfloat16
```

回到仓库根目录检查端到端推理：

```bash
python eval_llm.py \
  --load_from ./model \
  --weight full_sft_study \
  --hidden_size 128 \
  --num_hidden_layers 2 \
  --max_new_tokens 128 \
  --device cpu
```

该实验只验收数据、权重和推理链路；数百条数据训练的小模型输出无意义也属正常。

#### 路径 B：完整 mini 复现

使用第 4 周的默认 `pretrain_768.pth` 和完整 `sft_t2t_mini.jsonl` 跑 1 epoch：

```bash
cd trainer
python train_full_sft.py --epochs 1
cd ..
```

若已配置 SwanLab，再按需增加 `--use_wandb`。

随后对比 Pretrain 与 SFT 在固定提示词上的输出。再测试：

```bash
python eval_llm.py --weight full_sft --open_thinking 0
python eval_llm.py --weight full_sft --open_thinking 1

cd scripts
python eval_toolcall.py --weight full_sft
cd ..
```

当前主线已把 Tool Call 样本混入 `sft_t2t(_mini)`，不需要寻找旧版独立 Tool Call 训练步骤；独立 `train_reason.py` 也已移除，显式思考由模板、数据混合和推理开关共同控制。

#### 本周验收

- 能解释 `from_weight=pretrain` 的作用和配置不匹配时的后果。
- 固定提示词上，SFT 输出比 Pretrain 更符合助手对话格式。
- 能展示一次完整的 `assistant tool_call → tool result → assistant final answer` 流程。
- 能解释为什么同时开启 Tool Call 与显式思考目前可能不稳定。

### 第 6 周：LoRA 与 DPO——先学成本较低的后训练

#### 必修：LoRA

阅读顺序：

1. [model/model_lora.py](./model/model_lora.py)：低秩分支如何注入线性层、保存和合并。
2. [trainer/train_lora.py](./trainer/train_lora.py)：哪些参数被冻结、哪些参数参与优化。
3. [scripts/convert_model.py](./scripts/convert_model.py)：基础权重与 LoRA 权重合并。

实践建议：准备 50～500 条“自我认知”或一个窄领域的多轮数据，做一轮 LoRA；用通用提示词与领域提示词同时评测，避免只看目标样本上的记忆效果。

验收标准：

- 能计算 LoRA 可训练参数占比。
- 能分别加载“基模”和“基模 + LoRA”并进行 A/B 测试。
- 能说明 rank 太小、太大以及数据过窄的风险。

#### 进阶：DPO

阅读 [trainer/train_dpo.py](./trainer/train_dpo.py) 与 `DPODataset`，重点跟踪：

```text
chosen/rejected
  → assistant loss mask
  → policy/reference log-prob
  → preference margin
  → DPO loss
```

先用几十到几百对偏好数据做烟雾实验，再考虑完整数据。验收时不要只看 loss，应检查 chosen 与 rejected 的概率差是否朝预期方向变化。

### 第 7 周：评测、转换、API 与可选高级路线

#### 基础评测与部署

阅读：

- [scripts/serve_openai_api.py](./scripts/serve_openai_api.py)
- [scripts/chat_api.py](./scripts/chat_api.py)
- [scripts/web_demo.py](./scripts/web_demo.py)
- [scripts/convert_model.py](./scripts/convert_model.py)

完成以下任务：

1. 用 `eval_llm.py` 记录质量和 tokens/s。
2. 启动 OpenAI 兼容服务，用 `chat_api.py` 发起一次流式请求。
3. 验证 `reasoning_content`、`tool_calls` 和 `open_thinking` 至少一项。
4. 将原生权重转换成 Transformers 格式，并用相同提示词检查输出。
5. 有需要时再尝试 WebUI、vLLM、llama.cpp 或 Ollama。

`scripts/convert_model.py` 的主入口当前硬编码了 768 hidden、8 layers、Dense 配置和默认路径；运行前必须先核对并修改为自己的权重配置。API 服务还需在独立终端保持运行，再用 `chat_api.py` 发请求。

评测至少包含：

| 维度 | 建议指标 |
|---|---|
| 训练 | loss、学习率、训练时间、峰值显存 |
| 生成 | tokens/s、首 token 延迟、输出长度 |
| 质量 | 固定提示词人工评分、事实/格式正确率 |
| Tool Call | JSON 可解析率、工具名/参数正确率、最终答案正确率 |
| 对比 | Pretrain、SFT、LoRA/DPO 前后使用同一模型配置与提示词 |

同一 tokenizer 下可比较 PPL；跨 tokenizer 时应谨慎，优先考虑 BPB 或其他与切词粒度更弱相关的指标。

#### 高级路线：按兴趣选择一条

不要并行学习全部高级脚本，建议顺序如下：

| 难度 | 路线 | 重点代码 | 前置条件 |
|---|---|---|---|
| 中 | 白盒蒸馏 | `train_distillation.py` | 已理解 CE、KL、温度缩放和双模型显存成本 |
| 中 | MoE | `MOEFeedForward`、Pretrain/SFT 的 `use_moe` | 已吃透 Dense；能解释路由和负载均衡 |
| 中高 | GRPO/CISPO | `rollout_engine.py`、`train_grpo.py` | 已理解 DPO、KL、log-prob 和 on-policy rollout |
| 高 | PPO | `train_ppo.py` | 已理解 Actor/Critic、GAE、clip 与 value loss |
| 高 | Agentic RL | `train_agent.py` | 已跑通 Tool Call 与 GRPO/CISPO；理解多轮轨迹和延迟奖励 |

推荐代码阅读顺序：

1. [trainer/rollout_engine.py](./trainer/rollout_engine.py)
2. [trainer/train_grpo.py](./trainer/train_grpo.py)
3. [trainer/train_ppo.py](./trainer/train_ppo.py)
4. [trainer/train_agent.py](./trainer/train_agent.py)

GRPO/CISPO/PPO 默认还需要额外 Reward Model；Agentic RL 还涉及工具执行、ground truth、格式奖励与多轮环境反馈。没有合适 GPU 时只做代码跟踪、手算一个 batch 的 loss 和 mock rollout，不强求完整训练。

注意：脚本名虽然是 `train_grpo.py`，当前默认 `--loss_type` 是 `cispo`；做算法对比时必须显式设置并在实验记录中写明。初学 rollout 时先用本地 `torch` 后端，确认逻辑后再引入 SGLang 的服务与权重同步复杂度。

#### 本周验收

- 能从客户端请求追踪到模板、生成、流式响应和结构化返回。
- 有一张统一结果表，对比至少两个阶段的权重。
- 对所选高级路线，能画出“数据 → rollout/采样 → reward → advantage → policy update”的流程。

### 第 8 周：独立改造与结业项目

从以下方向中选择一个，不要只重复 README 命令：

#### 方向 A：领域 LoRA（推荐）

- 自建一个小而干净的领域数据集。
- 设计训练集与测试集，避免同题泄漏。
- 比较基模、LoRA、合并后模型。
- 分析领域能力提升与通用能力遗忘。

#### 方向 B：结构消融

- 选择 Dense/MoE、KV heads、层数/宽度、RoPE scaling 或 Flash Attention 中一个变量。
- 保持数据、训练 token 数和评测集一致。
- 比较参数量、速度、显存、loss 和输出质量。

#### 方向 C：Tool-Use 小 Agent

- 增加一个安全的本地工具。
- 准备 SFT/评测样本。
- 统计工具名、参数、执行和最终答案四级成功率。
- 资源允许时再尝试 Agentic RL。

#### 方向 D：DPO 与 GRPO/CISPO 对比

- 在同一基础 SFT 权重上分别训练。
- 说明 off-policy 静态偏好与 on-policy 探索的差异。
- 比较奖励、KL、稳定性与实际输出，警惕 reward hacking。

#### 结业验收物

最终应提交一份短报告，至少包含：

1. 问题定义与假设。
2. 数据来源、格式和切分方式。
3. 模型与训练配置。
4. 一条可复现的完整命令链。
5. loss/速度/显存等定量结果。
6. 固定提示词的训练前后原始输出。
7. 失败案例、局限和下一步改进。

## 5. 推荐的完整代码阅读顺序

如果希望按一条线从入口读到底，使用以下顺序：

1. [README.md](./README.md)：建立全局地图。
2. [eval_llm.py](./eval_llm.py)：先理解一个模型如何被使用。
3. [model/tokenizer_config.json](./model/tokenizer_config.json)：理解消息如何变成模型输入。
4. [dataset/lm_dataset.py](./dataset/lm_dataset.py)：理解每种训练到底喂了什么。
5. [model/model_minimind.py](./model/model_minimind.py)：理解 forward、loss 和 generate。
6. [trainer/trainer_utils.py](./trainer/trainer_utils.py)：理解训练的公共设施。
7. [trainer/train_pretrain.py](./trainer/train_pretrain.py)：从零训练主线。
8. [trainer/train_full_sft.py](./trainer/train_full_sft.py)：对话训练主线。
9. [model/model_lora.py](./model/model_lora.py) 与 [trainer/train_lora.py](./trainer/train_lora.py)：参数高效微调。
10. [trainer/train_dpo.py](./trainer/train_dpo.py)：离线偏好优化。
11. [trainer/train_distillation.py](./trainer/train_distillation.py)：教师/学生分布学习。
12. [trainer/rollout_engine.py](./trainer/rollout_engine.py)：在线采样抽象。
13. [trainer/train_grpo.py](./trainer/train_grpo.py)、[trainer/train_ppo.py](./trainer/train_ppo.py)、[trainer/train_agent.py](./trainer/train_agent.py)：高级强化学习。
14. `scripts/`：转换、API、WebUI 和工具调用。

## 6. 每次读代码的固定方法

对每个脚本都回答以下七个问题：

1. 输入文件是什么，样本格式是什么？
2. 张量的 shape 和 dtype 如何变化？
3. 哪些 token 参与 loss？
4. 哪些参数需要梯度？
5. loss 由哪些项组成？
6. 权重和恢复点保存在哪里？
7. 这个阶段如何推理和评测？

推荐采用“一读、二画、三跑、四改”的节奏：

1. 读入口与一条主调用链，不追所有细枝末节。
2. 画数据流和关键 shape。
3. 用极小配置跑通一个 batch 或一个短 epoch。
4. 每次只改一个变量，并用固定评测集验证影响。

## 7. 常见误区与检查清单

- 当前主线是 MiniMind-3；不要照搬旧教程中的 `sft_512`、独立 `train_reason.py` 或旧权重命名。
- `trainer/` 脚本大量使用相对路径，训练通常在 `trainer/` 内执行；`eval_llm.py` 通常在仓库根目录执行。
- 加载 `.pth` 时，`hidden_size`、`num_hidden_layers`、`use_moe` 必须与训练时一致。
- 不要用几百条烟雾数据的输出质量判断项目效果；它只验证代码链路。
- 不要跳过 Pretrain 直接把“从零随机模型做 SFT”当作标准主线，除非这正是对照实验。
- 不要看到训练 loss 下降就认定能力提升；始终检查固定测试集和原始生成结果。
- SFT 数据已经包含 Tool Call；思考能力由模板和混合数据控制，不再对应独立的 reason 权重。
- MoE 总参数更多但每 token 只激活部分专家；原生实现仍有路由与 kernel 调度开销。
- `max_new_tokens` 不是模型真实长上下文能力；RoPE 外推也不能自动补齐长文本训练不足。
- 使用 `--from_resume 1` 前先确认恢复点对应同一实验，避免把旧优化器状态混入新配置。
- 小模型的主要价值是理解和复现实验链路，不应按生产级大模型的事实能力评价它。
- 当前仓库没有常规自动化测试目录；应自行建立 tiny forward/backward、label mask、权重保存/恢复、固定提示词与 Tool Call 用例作为回归检查。
- `eval_llm.py` 默认随机采样且会改变 seed，不能直接充当严格回归测试；正式对比时应固定采样设置、测试集和评分规则。
- 示例 Tool Call 的数学工具使用了 Python `eval`；它只适合受控本地学习，不能原样暴露给不可信输入或生产环境。

## 8. 最小毕业标准

如果时间有限，至少完成下面六项：

- [ ] 跑通发布权重推理并保存基线输出。
- [ ] 打印一条 SFT 样本的 Chat Template、input ids 和 assistant-only labels。
- [ ] 手绘 MiniMindBlock，并标注默认 Q/KV heads 与张量形状。
- [ ] 用小配置完成 Pretrain → SFT → Eval 闭环。
- [ ] 完成一次 LoRA 或 DPO 实验。
- [ ] 用同一提示词集提交训练前后对比和失败分析。

达到这六项后，再进入 PPO、GRPO/CISPO 和 Agentic RL，学习效率会高得多。
