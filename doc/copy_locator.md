## Copy Locator

### V0. 最初构想

先找 $l$，再找 $r$，避免直接枚举 $O(T^2)$ 个 $[l, r)$ 区间，写成条件概率的形式是
$$
P(l, r \mid x_{\le t}) = P(l \mid x_{\le t}) \cdot P(r \mid l, x_{\le t}) \nonumber
$$
Step 1. 

从权重固定的主模型取第 3 / 19 / 47 / 63 层 hidden_state 在位置 $i$ 的向量 $h_i^{(k)}$，每层先做 RMSNorm，再用不带 bias 的矩阵 $W_k$ 压到 $d = 512$ 维后相加，再加上代表该 token 所属段 $a_i$（prompt / cot / output）的向量，然后做一次 RMSNorm 得到 $X_i$，推理时只用计算并缓存新位置。

$$
X_i = \mathrm{RMSNorm}_{\text{out}}\!\left(\sum_{k\in\{3,19,47,63\}} W_k\,\mathrm{RMSNorm}_k(h_i^{(k)}) + \mathrm{seg\_emb}(a_i)\right) \nonumber
$$

通用打分模块 GatedMLP：输入 $v$ 先做一次 RMSNorm，结果分别乘两个矩阵，一路再过 SiLU，另一路直接用，两路结果逐项相乘，最后再乘一个矩阵降到所需维数，三次矩阵乘法都不加 bias，$\odot$ 表示逐项相乘。

$$
\mathrm{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}} \nonumber
$$

$$
\mathrm{GatedMLP}(v) = W_{\text{down}}\Big(\mathrm{SiLU}(W_{\text{gate}}\,\mathrm{RMSNorm}(v)) \odot (W_{\text{up}}\,\mathrm{RMSNorm}(v))\Big) \nonumber
$$

Step 2. 

给起点打分 Start Head：把最新一步的向量 $q = X_{t-1}$、候选起点的向量 $X_l$ 和 $\ln(1 + \text{overlap}_l)$ 拼起来打分，其中 $\text{overlap}_l$ 是从当前位置和候选起点各往左数时连续相同的 token 数，再用 $q$、候选分数的最大值和平均值给不复制选项 NO_COPY 打分， `;` 表示拼接
$$
s_l = \mathrm{GatedMLP}_{\text{start}}\big([q;\ X_l;\ \ln(1 + \text{overlap}_l)]\big) \nonumber
$$

$$
s_{\text{no\_copy}} = \mathrm{GatedMLP}_{\text{no\_copy}}\Big([q;\ \max_l s_l;\ \operatorname*{mean}_l s_l]\Big) \nonumber
$$

把 $M$ 个候选起点和 NO_COPY 的分数一起过 softmax，如果没有候选、最高概率对应 NO_COPY，或最高概率低于触发阈值，就只生成一个 token，否则选概率最高的起点

$$
P = \mathrm{softmax}\big([s_{\text{no\_copy}},\ s_{l_1},\ s_{l_2},\ \dots,\ s_{l_M}]\big) \nonumber
$$
Step 3.

给终点打分 End Head：选出起点 $l$ 后，先把 $q$ 和 $X_l$ 拼起来算出向量 $u$，再对每个长度至少为 min_copy 的可见区间 $[l, r)$，把 $u$、区间内向量的均值和逐维取最大值、区间首尾两个 token 的向量拼起来打分，取分数最高的终点 $r^*$，把 $[l, r^*)$ 里的 token 当作草稿交给主模型并行验证
$$
u = \mathrm{GatedMLP}_u([q;\ X_l]), \qquad \mu_{l,r} = \frac{1}{r-l}\sum_{i=l}^{r-1} X_i, \qquad m_{l,r} = \max_{l\le i<r} X_i \nonumber
$$

$$
e_{l,r} = \mathrm{GatedMLP}_{\text{end}}([u;\ \mu_{l,r};\ m_{l,r};\ X_l;\ X_{r-1}]), \qquad r^* = \underset{l+\text{min\_copy}\le r\le t}{\arg\max}\ e_{l,r} \nonumber
$$

Step 4.

样本抽样：将每个极长复制区间末尾的 4 个位置（剩余长度 $< 5$）ban 掉，既不当正样本也不当负样本，从剩余生成位置中抽取

- 正样本（45% = 35% + 10%）：把每个极长复制区间里剩余复制长度 $\ge 5$ 的位置都列为候选，总样本 35% 从极长复制区间开头前 5 个位置中抽取，10% 从剩余候选抽取，让模型学会在开头及时开始复制，也能在中断后接着复制
- 极难负样本（35%）：只从每个极长复制区间复制结束后的第 1 个位置抽样，这些位置的左侧刚连续匹配了一长段，模型容易多抄，提高这类样本的比例，让模型学会在复制边界及时停下
- 普通负样本（20%）：除去上述所有讨论过的位置，从剩余候选中抽样，让模型识别平时不该复制的语境

Training Loss 设计

**联合损失**

- 起点头和终点头都用 Cross Entropy，所有抽样位置都计算起点损失 $\mathcal{L}_{\text{start}}$，正例的目标是对应的真实起点 $l^*$，负例的目标是 NO_COPY
- 只在正例位置额外计算终点损失 $\mathcal{L}_{\text{end}}(r \mid l^*)$，训练时直接把真实起点 $l^*$ 输入终点头，避免起点预测错误干扰终点学习，负例不计算终点损失
$$
\mathcal{L} = \mathcal{L}_{\text{start}}(\text{NO\_COPY} \cup \{l\}) + \mathbb{I}[\text{copy}] \cdot \mathcal{L}_{\text{end}}(r \mid l^*) \nonumber
$$

### V1：起终点全做两级块定位（32-token 块 → 块内位置）

- **设计思路**：为避免 $O(T)$ 逐位打分，起点 $l$ 和终点 $r$ 都采用「先选 32-token 块、再选块内位置」的两级定位，终点引入区间均值、逐通道最大值与边界特征来感知起点到终点之间的内容
- **实测瓶颈**：无损性成立（code 8/8 EM），但草稿接受率仅 2.9%、纯解码 10.4 tok/s（慢于 AR 的 19.6 tok/s），复盘发现起点块命中率仅 1.5%（7/466），32-token 块均值抹平了首词与局部顺序

### V2：同首词 Top-32 候选 + 两级终点（本地 `main` 主线版本）

- **设计思路**：
  - 起点不再按块选，先由主模型确定 `next_id`，对可见上文中**同首词**的位置建倒排，按「左重合长度 → 较近位置」取 Top-32 候选
  - 融合冻结主模型第 3 / 19 / 47 / 63 层 hidden states 与 `prompt / cot / output` 段嵌入，用 $[q;\ X_l;\ \ln(1 + \text{overlap})]$ 经 SwiGLU 给候选和 `NO_COPY` 打分（概率 $< 0.6$ 不复制）
  - 终点保留 32-token 块 + 块内末词两级定位，按锚点截断尾块防未来信息泄漏，配合分块 GDN 与四域 + CoT 混合续训
- **实测效果与瓶颈**：四域关 CoT 32 题总接受率跃升至 91.4%、总耗时 159.1s（快于同条件 CopyGen 的 229.6s），但段首无左重合时 Top-32 偏向最近位置容易漏掉真源，且单点 $X_l$ 无法区分「开头相同、后文分叉」的候选

### V3：全候选 + 右看 256-token 消歧 + 预投影（`v3_preproj`，四域专项最优）

- **设计思路**：
  - **全量候选召回**：去掉 Top-32 截断，对全部同首词合法位置打分（验证集候选召回 1,784/1,784）
  - **右看消歧**：加入向右看 256 token 的 RoPE 前缀和特征，区分开头相似但后文分叉的来源
  - **预投影缓存（PreProj）**：右窗满 256 token 后提前算好候选侧 SwiGLU 投影并缓存，查询时仅实时补算尾部未满窗候选（16,384 候选纯打分从 1,112.2 μs 降至 67.8 μs）
  - **训练改进**：采用匹配长度加权软标签，并惩罚终点越界
- **实测效果与瓶颈**：四域关 CoT 32 题纯解码 168.5 tok/s、总耗时 128.8s、接受率 88.9%（同训练集 CopyGen 为 124.9 tok/s / 167.2s），但迁移到真实多轮开发任务（SWE-chat）时，单正例训练、单阈值触发和单终点块贪心选择导致误提议偏多

### V4：多正例边缘似然 + 双尺度右窗 + 联合终点（`M4_1MLP_Rich_ObjMAP`，真实开发任务最强）

- **设计思路**：
  - **训练与触发**：起点由单正例 Cross Entropy 改为多正例边缘似然，推理以总复制概率 $1 - P(\text{NO\_COPY})$ 配合冷/热双阈值触发
  - **富特征增强**：补齐起点前驱、8 / 256 双尺度右窗、候选间竞争统计以及更丰富的终点边界特征（消融表明单层富特征 MLP 优于盲目加深的 M5/M6）
  - **联合终点决策**：在 Top-4 终点块上联合比较「块概率 × 块内概率」，避免单块贪心选错
- **实测效果**：留出集起终点联合命中从 66.6% 提升至 85.4%（极长起点 94.0%、真起点终点 91.1%），SWE-chat 关 CoT 30 题达 317.0s / 32.6 tok/s，全面领先 AR（441.7s / 19.8 tok/s）、CopyGen（345.5s / 28.0 tok/s）与 V3（394.2s / 23.5 tok/s）
