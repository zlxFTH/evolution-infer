# r_locator 架构设计方案

## 任务

主模型现在要推理第 $t$ 个 token，已有历史 $0\sim t - 1$ 且 $t$ 通过采样参数确定。

目前已通过 l_locator 确定当前要进行 copy 且确定了 copy 起点 $l$。

r_locator 的任务是预测 copy 右边界 $r$（左闭右开 $[l, r)$）。

## 后端接口

后端需满足统一接口（位于 `evo_infer/copy_locator/r_locator/`）：

- `use_query_encoder`：`True` / `False`
- `encode_step(hidden, seg_ids) -> x`
- `encode_query(hidden, seg_ids) -> q | None`
- `prepare_eval(x) -> cache`
- `loss(x, anchors, *, q=None) -> dict[str, Tensor]`
- `predict_end(x, visible, left, *, cache=None, q=None) -> Tensor`
- `locate(x, left, *, cache=None, q=None) -> int`
- `new_session(prompt_ids, max_new_tokens, *, cot_end_ids=()) -> RSession`

## 序列构造（从 `l` 开始单向扫描，含第一个截断位置）

核心思路：把终点预测建模为**从 `l` 向右逐 token 阅读的停时（Stopping-Time）问题**。

### 2.1 输入序列
对于候选起点 `l` 与扫描长度 `M`：
- 位置 `0`：当前解码意图 `Q`（由独立 `query_encoder` 对 `t - 1` 编码，或直接取 `x[t - 1]`）
- 位置 `1 .. M`：`X_l, X_{l+1}, ..., X_{l+M-1}`
  - 当扫描触达可见末尾 `t` 时，在 `t` 处补可学习向量 `x_eos`（表示历史已尽，必须截断）。

### 2.2 为什么包含第一个截断位置 `X_r`
对真实拷贝区间 `[l, r)`（长度 `m = r - l`）：
- `X_l .. X_{r-1}` 是属于拷贝的内容；
- **`X_r` 是第一个不该抄的 token（截断边界）**。

在扫描到第 `k` 个源 token `X_{l+k}`（`k >= min_copy`）时，模型直接回答：
> “`X_{l+k}` 还是不是该抄的内容？要不要在它之前截断（即 `r = l + k`）？”

相比只扫到 `X_{r-1}` 再在 MLP 里拼接 `X_r`：
1. `X_r` 本身进入主干层，可以直接与 `Q` 及已抄前缀 `X_l .. X_{r-1}` 做完整交互（Attention / GDN 状态更新）；
2. `StopHead` 无需额外拼接右邻特征；
3. **训练长度依然只需 `m + 1 = r - l + 1`**（从 `X_l` 到 `X_r`），因为因果扫描下 `r` 之后的位置不产生梯度，与全扫到 `t` 数学完全等价。

---

## 方案 1: full-attn

不带因果掩码的 Attention 架构。

主模型的 hidden_state 都是带因果的，缺少右侧语义。

对于 copy，右侧 token 已知是什么是一个优势。

full attention 可以作为上下文表达能力上界的参考。

### attn 窗口
设固定窗口上限 $W$（如 `512`），窗口内可抄的最大长度为 `M = min(t - l, W)`，对应输入序列 `[Q, X_l, X_{l+1}, ..., X_{l+M}]`（当 `l + M == t` 触达可见末尾时，`X_t` 取可学习向量 `x_eos`；Batch 内短于最大长度的部分仅加 padding mask）。这样每个合法候选右边界 `r = l + k`（`k = min_copy .. M`）都严格对应序列中的边界位置 `X_{l+k}`。

由于双向可见，**训练不能只截断到 $X_r$**（否则模型直接选择序列末尾位置作弊），训练与推理必须严格按同一规则喂入完整窗口 `[Q, X_l, ..., X_{l+M}]`。

### 1 层主干
- 位置编码：相对位置 `0, 1, ..., M + 1` 的 RoPE。
- 结构：`RMSNorm -> QKV + RoPE -> bidirectional SDPA (is_causal=False, 仅遮 padding) -> o_proj + residual -> GatedMLP + residual`。
- 复杂度：$O(M^2)$（`M <= 512` 时单次 FlashAttention 仅数十微秒）。

### Stop Head 与 Loss（全局 Softmax + CrossEntropy）
- **打分**：对窗口内所有合法候选位置 `k = min_copy .. M`，直接由该位置主干输出计算标量分数（无效位置填 $-\infty$）：
  $$z_k = \text{StopHead}(s_k), \qquad P(k) = \text{softmax}(z)_k$$
- **标签与 Loss**：令目标位置 $k^* = \min(r - l,\; M)$（若真实拷贝超出窗口 $r - l > W$，则以窗口末位 $W$ 为正类，表示本轮整窗全抄送主模型验证，下一轮接力）：
  $$\mathcal{L} = \text{CrossEntropy}(z,\; k^*) = -\log P(k^*)$$
  直接推动概率分布在真实右边界 `r` 处趋近于 `1`，其余 `< r` 与 `> r` 的所有位置同时趋近于 `0`。

### 推理与决策
- 一次性前向算完整个窗口（无需渐进早停；若命中窗口末位 `W`，直接将这 `W` 个 token 送主模型验证，下一轮由主模型更新真实 `Q` 自然接力）。
- **选点策略**：
  - **直接取最大概率位置**：$r = l + \arg\max_{k \in [\text{min\_copy}, M]} z_k$；
  - **可选期望吞吐折中**（启用 `end_cost_ratio` $c > 0$ 时）：由 $P(k)$ 的尾和得到长度超过 $j$ 的概率 $S_j = \sum_{k > j} P(k)$（$j < \text{min\_copy}$ 时 $S_j = 1$），取 $r = l + \arg\max_m \frac{1 + \sum_{j=0}^{m-1} S_j}{1 + c \cdot m}$。

---

## 方案 2: causal-attn

带因果掩码（后端名：`causal_attn`）。保留无损全量 KV，作为 **1 层单向流式扫描的精度上界**，并与 `gdn` 严格控制变量对齐。

### 输入窗口
- **训练**：严格因果下 `r` 之后的位置不影响前序表征且不产生梯度，**每个样本只需喂到 `X_r`**，即 `[Q, X_l, ..., X_r]`（长度 `m + 1 = r - l + 1`；`r == t` 时末尾补 `x_eos`；仅对极端长拷贝设 `max_train_len = 2048` 保护）。与全扫到 `t` 数学逐比特等价，显存与耗时只随真实拷贝长度增长。
- **推理**：上限 `M = min(t - l, max_scan)`（如 `max_scan = 512` 或按 `budget` 传入），支持**分块渐进扫描**（如先扫前 `64` 个 token，未停再复用这 1 层 KV cache 扩到 `256 / 512`）。

### 1 层主干
- 位置编码：相对位置 `0, 1, ..., M` 的 RoPE。
- 结构：`RMSNorm -> QKV + RoPE -> causal SDPA (is_causal=True) -> o_proj + residual -> GatedMLP + residual`。
- 可选局部右视增强：若担心 `X_r` 为空格/换行等弱语义前缀，可在进因果层前加窄右向卷积（如多看右侧 2~3 个 token，训练相应多喂 2~3 步）。

### Stop Head 与 Loss
- **Stop Head**：对 `k = min_copy .. M`，
  $$z_k = \text{StopHead}\big([s_k,\; Q]\big), \qquad h_k = \sigma(z_k)$$
- **精确 Stopping-Time Hazard NLL**：
  - `k = min_copy .. m - 1`（`X_{l+min_copy} .. X_{r-1}`）标 `0`（继续）；
  - `r < t` 时 `k = m`（`X_r`）标 `1`（截断）；`r == t` 时末尾强制必停，不计 `x_eos` 的正类 loss（或可选标 `1`）：
  $$\mathcal{L} = -\sum_{k=\text{min\_copy}}^{m-1} \log(1 - h_k) \;-\; \mathbf{1}[r < t]\,\log h_m$$
  每个 anchor 求和后按 batch 内有效正样本数 `n_pos` 归一化。

### 推理与渐进早停
- 同样采用期望吞吐效用 $U(m) = \frac{1 + \sum_{k=0}^{m-1} S_k}{1 + c \cdot m}$ 选最优 $r$。
- 分块扫描时，若当前块末尾累积生存概率 $S_k < \epsilon$（如 `1e-3`），后续位置贡献可忽略，直接终止扩展并返回当前最优 $r$。

---

## 方案 3: gdn

1 层因果线性矩阵状态扫描（后端名：`gdn`）。将单向历史压缩进固定大小矩阵状态，实现**严格 $O(M)$ 复杂度 + 流式递归早停**，并支持后续直接挂载自研 `my_gdn` 算子做算子级与端到端双层 benchmark。

### 输入窗口
- **训练**：与 `causal-attn` 完全一致，仅喂 `[Q, X_l, ..., X_r]`（长度 `m + 1`，`Q` 在第 `0` 步写入初始矩阵状态 $S_0$），调用 `chunk_gated_delta` 做 chunk 并行训练。
- **推理**：先用 `Q` 初始化状态 $S_0$，再从 `X_l` 起调用 `gated_delta_recur`（或小块 chunk）向右流式推进，无固定窗口束缚（仅受 `budget` / `max_scan` 封顶）。

### 1 层主干
- 结构：`RMSNorm -> Causal Conv1d (k=4, silu) -> Q/K/V + gate(g)/beta 投影 -> Multi-Head Gated DeltaNet (8 heads × 64×64) -> RMSNormGated + o_proj + residual -> GatedMLP + residual`。
- 算子后端：直接走 `evo_infer/ops/gdn/`，默认 `pytorch`，后续无缝切换 `my_gdn`。

### Stop Head 与 Loss
- 与 `causal-attn` **完全一致**（`StopHead([s_k, Q])` + Stopping-Time Hazard NLL），保证 `causal_attn` 与 `gdn` 对比时唯一变量为**“无损全量 KV vs 固定矩阵状态”**。

### 推理与流式早停
- 共享期望吞吐效用 $U(m)$ 决策；
- 在流式推进过程中实时更新 $S_k$ 与当前最优效用，一旦满足 $S_k < \epsilon$（如 `1e-3`）或到达 `budget` 上限立即 **Early-Exit**，开销严格正比于实际拷贝长度。

---

## 公共超参与对照矩阵

- 编码器：`d = 512`，`n_heads = 8`（`head_dim = 64`），默认启用独立 `query_encoder`（`use_query_encoder = True`）。
- 决策超参：`end_cost_ratio = 0.0023`，`max_scan = 512`，早停阈值 $\epsilon = 10^{-3}$。
- 四后端横向对比（`R_BACKENDS`）：
  1. `two_stage`：现有分块池化 + 两级 MLP baseline
  2. `full_attn`：1 层双向 Attention（无掩码，固定窗口 `W = 512`）
  3. `causal_attn`：1 层因果 Attention（有掩码，短序列训练 + 渐进扫描）
  4. `gdn`：1 层因果 Conv1d + Gated DeltaNet（线性状态 + 流式早停）
