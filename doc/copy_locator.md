## Copy Locator

### V0. 原始构想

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

给起点打分 Start Head：把最新一步的向量 $q = X_{t-1}$、候选起点的向量 $X_l$ 和 $\ln(1 + \text{overlap}_l)$ 拼起来打分，其中 $\text{overlap}_l$ 是从当前位置和候选起点各往左数时连续相同的 token 数，再用 $q$、候选分数的最大值和平均值给不复制选项 NO_COPY 打分， `;` 表示拼接。
$$
s_l = \mathrm{GatedMLP}_{\text{start}}\big([q;\ X_l;\ \ln(1 + \text{overlap}_l)]\big) \nonumber
$$

$$
s_{\text{no\_copy}} = \mathrm{GatedMLP}_{\text{no\_copy}}\Big([q;\ \max_l s_l;\ \operatorname*{mean}_l s_l]\Big) \nonumber
$$

把 $M$ 个候选起点和 NO_COPY 的分数一起过 softmax，如果没有候选、最高概率对应 NO_COPY，或最高概率低于触发阈值，就只生成一个 token，否则选概率最高的起点。

$$
P = \mathrm{softmax}\big([s_{\text{no\_copy}},\ s_{l_1},\ s_{l_2},\ \dots,\ s_{l_M}]\big) \nonumber
$$
Step 3.

给终点打分 End Head：选出起点 $l$ 后，先把 $q$ 和 $X_l$ 拼起来算出 $d$ 维向量 $u$（默认 $d = 512$），再对每个长度至少为 min_copy 的可见区间 $[l, r)$，把 $u$、区间内向量的均值和逐维取最大值、区间首尾两个 token 的向量拼起来打分，取分数最高的终点 $r^*$，把 $[l, r^*)$ 里的 token 当作草稿交给主模型并行验证。
$$
u = \mathrm{GatedMLP}_u([q;\ X_l]), \qquad \mu_{l,r} = \frac{1}{r-l}\sum_{i=l}^{r-1} X_i, \qquad m_{l,r} = \max_{l\le i<r} X_i \nonumber
$$

$$
e_{l,r} = \mathrm{GatedMLP}_{\text{end}}([u;\ \mu_{l,r};\ m_{l,r};\ X_l;\ X_{r-1}]), \qquad r^* = \underset{l+\text{min\_copy}\le r\le t}{\arg\max}\ e_{l,r} \nonumber
$$

Step 4.

样本抽样：将每个极长复制区间末尾的 4 个位置（剩余长度 $< 5$）ban 掉，既不当正样本也不当负样本，从剩余生成位置中抽取。

- 正样本（45% = 35% + 10%）：把每个极长复制区间里剩余复制长度 $\ge 5$ 的位置都列为候选，总样本 35% 从极长复制区间开头前 5 个位置中抽取，10% 从剩余候选抽取，让模型学会在开头及时开始复制，也能在中断后接着复制。
- 极难负样本（35%）：只从每个极长复制区间复制结束后的第 1 个位置抽样，这些位置的左侧刚连续匹配了一长段，模型容易多抄，提高这类样本的比例，让模型学会在复制边界及时停下。
- 普通负样本（20%）：除去上述所有讨论过的位置，从剩余候选中抽样，让模型识别平时不该复制的语境。

Training Loss 设计

> Cross Entropy 用来衡量真实分布 $Q$ 与模型预测分布 $P$ 的差异，单选任务下真实分布 $Q$ 只在标准答案 $y^*$ 处取 1、其余选项均为 0，因此式子直接化简为 $-\ln P(y^*)$。
> $$
> H(Q, P) = -\sum_{c} Q(c) \ln P(c) \nonumber
> $$


- 起点头和终点头都用 Cross Entropy，所有抽样位置都计算起点损失 $\mathcal{L}_{\text{start}}$，正样本的目标 $y^*$ 是对应的真实起点 $l^*$，负样本的目标 $y^*$ 是 NO_COPY。

$$
\mathcal{L}_{\text{start}} = -\ln P(y^*) = -\ln \frac{\exp(s_{y^*})}{\exp(s_{\text{no\_copy}}) + \sum_{l} \exp(s_l)} \nonumber
$$

- 只在正样本位置额外计算终点损失 $\mathcal{L}_{\text{end}}(r \mid l^*)$，训练时直接把真实起点 $l^*$ 输入终点头，避免起点预测错误干扰终点学习，负样本不计算终点损失。

$$
\mathcal{L}_{\text{end}}(r \mid l^*) = -\ln P(r^* \mid l^*) = -\ln \frac{\exp(e_{l^*, r^*})}{\sum_{r} \exp(e_{l^*, r})} \nonumber
$$

$$
\mathcal{L} = \mathcal{L}_{\text{start}}(\text{NO\_COPY} \cup \{l\}) + \mathbb{I}[\text{copy}] \cdot \mathcal{L}_{\text{end}}(r \mid l^*) \nonumber
$$

### V1：l, r 分块定位

V0 对于起终点的计算压到了两次 $O(T)$ 扫描，避开了 $O(T^2)$，但在长上下文下每步仍要对全部历史位置跑两遍 GatedMLP，推理开销过大。

思考一下人类在编写 word 文档时是怎么复制的：先找到大致页码大致段落再找精确位置。

于是我希望仿照这个思路在 V1 设计一种分块定位 $l, r$ 的方法：每 $32$ 个 token 分成一个块，先定位到 $l$ 所在块，再在这 $32$ 个 token 里面，选出 $l$。定位 $r$ 同理。

下面只写与 V0 不同的改动。

Step 1. Start Head

将可见前缀 $[0, t)$ 按 32 个 token 切块，第 $b$ 块覆盖 $I_b = [32b,\ \min(32(b+1), t))$。推理时增量缓存每块中 $X_i$ 的和与逐维最大值，尾块在 $t$ 处截断以防未来信息泄漏。用块和除以可见 token 数得到均值 $\bar{X}_b$，逐维最大值记为 $M_b$。

$$
\bar{X}_b = \frac{1}{|I_b|}\sum_{i \in I_b} X_i, \qquad M_b = \max_{i \in I_b} X_i \nonumber
$$

第一级：记满足 $32b \le t - \text{min\_copy}$ 的可见块集合为 $\mathcal{B}_l$。若无合法块，则 NO_COPY 是唯一选项，概率为 1，此时只生成 1 个 token。否则令 $q = X_{t-1}$，给合法块打分，将非法块分数置为 $-\infty$，再仅用合法块分数的最大值和均值给 NO_COPY 打分。
$$
\begin{aligned}
s^{\text{blk}}_b &= \mathrm{GatedMLP}_{\text{start\_blk}}\big([q;\ \bar{X}_b;\ M_b]\big), \qquad b \in \mathcal{B}_l, \\
s_{\text{no\_copy}} &= \mathrm{GatedMLP}_{\text{no\_copy}}\Big([q;\ \max_{b \in \mathcal{B}_l} s^{\text{blk}}_b;\ \operatorname*{mean}_{b \in \mathcal{B}_l} s^{\text{blk}}_b]\Big).
\end{aligned} \nonumber
$$

对 NO_COPY 和各块的分数一起做 softmax，记 $P^{\text{blk}}_b$ 为块 $b$ 对应的概率。若最高概率对应 NO_COPY，或最高概率低于触发阈值，就只生成 1 个 token，否则选出起点块 $b_l^*$。

$$
P^{\text{blk}} = \mathrm{softmax}\big([s_{\text{no\_copy}},\ s^{\text{blk}}_0,\ s^{\text{blk}}_1,\ \dots]\big), \qquad b_l^* = \underset{b \in \mathcal{B}_l}{\arg\max}\ P^{\text{blk}}_b \nonumber
$$

第二级：在选中的块 $b_l^*$ 内，逐个给满足 $32b_l^* + o \in I_{b_l^*}$ 且 $32b_l^* + o \le t - \text{min\_copy}$ 的偏移 $o \in \{0, \dots, 31\}$ 打分，取分数最高的位置为精确起点 $l^*$。
$$
\begin{aligned}
s^{\text{tok}}_{b_l^*, o} &= \mathrm{GatedMLP}_{\text{start\_tok}}\big([q;\ X_{32b_l^* + o}]\big), \\
o_l^* &= \underset{32b_l^* + o \in I_{b_l^*},\ 32b_l^* + o \le t - \text{min\_copy}}{\arg\max}\ s^{\text{tok}}_{b_l^*, o}, \qquad l^* = 32b_l^* + o_l^*.
\end{aligned} \nonumber
$$

Step 2. End Head

推理时取 $l = l^*$。起点所在块从 $l$ 开始，尾块在 $t$ 处截断，这两个块按截断后的区间重新统计，中间完整块直接读取缓存。右边界 $t$ 处约定 $X_t = x_{\text{eos}}$，其中 $x_{\text{eos}}$ 是可学习的 $d$ 维向量，不读取位置 $t$ 的 token。

$$
\begin{aligned}
u &= \mathrm{GatedMLP}_u([q;\ X_l]) \in \mathbb{R}^{512}, \\
[lo_b, hi_b) &= [\max(l, 32b),\ \min(t, 32(b+1))).
\end{aligned} \nonumber
$$

第一级：记满足 $lo_b < hi_b$ 且 $hi_b \ge l + \text{min\_copy}$ 的合法块集合为 $\mathcal{B}_r$。对非空区间 $[a,c)$，记 $S_{a,c}$ 和 $M_{a,c}$ 为 $X_i$ 的区间和与逐维最大值，空区间的和为零、逐维最大值为 $-\infty$。对每个合法块，分别拼接块前区间 $[l, lo_b)$ 和块内区间 $[lo_b, hi_b)$ 的均值与逐维最大值，得到 $\text{before}_b$ 和 $\text{block}_b$，若 $lo_b = l$ 则用可学习向量 $\phi_{\text{same}}$ 代替 $\text{before}_b$。

$$
\begin{aligned}
S_{a,c} &= \sum_{i=a}^{c-1} X_i, \qquad M_{a,c} = \max_{a \le i < c} X_i, \\
\text{before}_b &=
\begin{cases}
\phi_{\text{same}}, & lo_b = l, \\
[\tfrac{S_{l,lo_b}}{lo_b-l};\ M_{l,lo_b}], & lo_b > l,
\end{cases} \\
\text{block}_b &= [\tfrac{S_{lo_b,hi_b}}{hi_b-lo_b};\ M_{lo_b,hi_b}].
\end{aligned} \nonumber
$$

将 $u$、这两组统计量和块的左右边界向量拼接打分，取分数最高的终点块 $b_r^*$。

$$
e^{\text{blk}}_b = \mathrm{GatedMLP}_{\text{r\_chunk}}\big([u;\ \text{before}_b;\ \text{block}_b;\ X_{lo_b};\ X_{hi_b}]\big), \qquad b_r^* = \underset{b \in \mathcal{B}_r}{\arg\max}\ e^{\text{blk}}_b \nonumber
$$

第二级：对选中块 $b = b_r^*$ 内的候选末词 $p = 32b + o$，将块前的前缀和、前缀最大值与块内累积到 $p$ 的和、逐维最大值合并，得到精确区间 $[l, p]$ 的均值与逐维最大值。

$$
\text{span}_{l,p} = \left[\frac{S_{l,lo_b} + S_{lo_b,p+1}}{p-l+1};\ \max\big(M_{l,lo_b},\ M_{lo_b,p+1}\big)\right] \nonumber
$$

将 $u$、$\text{span}_{l,p}$、$X_p$ 和 $X_{p+1}$ 拼接逐位打分，只比较满足 $lo_b \le p < hi_b$ 且 $l + \text{min\_copy} - 1 \le p < t$ 的候选。取分数最高的末词后一位作为右端点 $r^*$，将 $[l^*, r^*)$ 交给主模型并行验证。

$$
\begin{aligned}
e^{\text{tok}}_{b_r^*, o} &= \mathrm{GatedMLP}_{\text{r\_tok}}\big([u;\ \text{span}_{l,p};\ X_p;\ X_{p+1}]\big), \\
o_r^* &= \underset{lo_b \le p < hi_b,\ l + \text{min\_copy} - 1 \le p < t}{\arg\max}\ e^{\text{tok}}_{b_r^*, o}, \qquad r^* = 32b_r^* + o_r^* + 1.
\end{aligned} \nonumber
$$

Training Loss 设计

联合训练 4 项 Cross Entropy。所有抽样位置都计算起点块损失 $\mathcal{L}_{\text{start\_blk}}$，正样本目标为真实起点块 $b_l^*$，负样本目标为 NO_COPY。训练时 $l^*, r^*$ 表示真实边界，真实块和块内目标由以下公式得到。

$$
\begin{aligned}
b_l^* &= \lfloor l^*/32 \rfloor, \qquad o_l^* = l^* \bmod 32, \\
b_r^* &= \lfloor (r^*-1)/32 \rfloor, \qquad o_r^* = (r^*-1) \bmod 32.
\end{aligned} \nonumber
$$

只在正样本位置额外计算块内起点、终点块和块内终点损失。训练时终点头输入真实起点 $l^*$，块内定位分别使用真实块 $b_l^*$ 和 $b_r^*$（teacher forcing），不依赖前一级的预测。记 $P^{\text{start\_tok}}$、$P^{\text{end\_blk}}$ 和 $P^{\text{end\_tok}}$ 分别为对应分数在各自合法候选上做 softmax 后得到的分布，$y_l^*$ 为起点块分类目标。

$$
\begin{aligned}
\mathcal{L}_{\text{start\_blk}} &= -\ln P^{\text{blk}}(y_l^*), \\
\mathcal{L}_{\text{start\_tok}} &= -\ln P^{\text{start\_tok}}(o_l^* \mid b_l^*), \\
\mathcal{L}_{\text{end\_blk}} &= -\ln P^{\text{end\_blk}}(b_r^* \mid l^*), \\
\mathcal{L}_{\text{end\_tok}} &= -\ln P^{\text{end\_tok}}(o_r^* \mid l^*, b_r^*).
\end{aligned} \nonumber
$$

总损失只在正样本上计入后三项。

$$
\mathcal{L} = \mathcal{L}_{\text{start\_blk}} + \mathbb{I}[\text{copy}] \cdot \big(\mathcal{L}_{\text{start\_tok}} + \mathcal{L}_{\text{end\_blk}} + \mathcal{L}_{\text{end\_tok}}\big) \nonumber
$$

旧版 V1 实测瓶颈：无损性成立（code 8/8 EM），但草稿接受率仅 2.9%，纯解码速度为 10.4 tok/s，慢于 AR 的 19.6 tok/s。复盘发现起点块命中率仅 1.5%（7/466），32-token 块均值抹平了首词与局部顺序。

### V2：单 r 分块

V2 的特征压缩 $X_i$、GatedMLP、45 : 35 : 20 样本抽样，以及 $d = 512$ 的两级终点头和两项终点损失均与 V1 完全相同。

起点头直接沿用 V0 的单级打分网络、公式和 Cross Entropy 目标，正样本目标为真实起点 $l^*$，负样本目标为 NO_COPY。唯一区别是候选集合：以主模型给出的首词 $x_t$（next_id）为键，从可见前缀 $[0, t)$ 中倒排召回所有满足 $x_l = x_t$ 且 $l \le t - \text{min\_copy}$ 的位置，组成 $\mathcal{C}_t$，不做 Top-32 截断。

总损失由 3 项 Cross Entropy 组成。

$$
\mathcal{L} = \mathcal{L}_{\text{start}} + \mathbb{I}[\text{copy}] \cdot (\mathcal{L}_{\text{end\_blk}} + \mathcal{L}_{\text{end\_tok}}) \nonumber
$$

旧版 V2 实测效果：采用 Top-32 截断和 256 维终点头的旧版，在四域关 CoT 的 32 题上总接受率为 91.4%、总耗时为 159.1s，快于同条件 CopyGen 的 229.6s。这些数据不代表重构后的 V2。

当前瓶颈：首词频率高时，全量同首词召回会产生大量候选，逐个打分的成本随候选数增长。起点头又缺少右看特征，难以区分「开头相同、后文分叉」的候选。V3 为此引入右窗特征和预投影缓存。

### V3：右看窗口消歧与预投影缓存（V3_128 / V3_256）

V3 拆分为 V3_128（$W = 128$）与 V3_256（$W = 256$），两个版本仅右看窗口长度不同。V3 沿用 V2 的特征压缩 $X_i$、GatedMLP、45 : 35 : 20 样本抽样、全量同首词倒排召回 $\mathcal{C}_t$ 和 $d = 512$ 的两级终点头。起点加入右看窗口、PreProj 预投影缓存和匹配长度加权软标签。终点训练仅最小化负对数似然（NLL），推理按期望吞吐选择终点。

Step 1. Start Head（右看窗口消歧与 PreProj 预投影缓存）。

增量维护 $X_i$ 的前缀和 $P_i = \sum_{j=0}^{i-1} X_j$，其中 $P_0 = 0$。候选 $l$ 的右看窗口最多覆盖 $W$ 个 token，其中 $W \in \{128, 256\}$ 由版本决定。若窗口超出可见前缀，则在其末端 $t$ 截断。用前缀和相减再除以窗口长度即可得到均值 $Y_l$，计算量不随窗口长度增长。将 $Y_l$ 与 $X_l$ 拼成候选特征 $c_l$，用来区分开头相同但后文分叉的来源。

$$
e_l = \min(l + W,\ t), \qquad Y_l = \frac{P_{e_l} - P_l}{e_l - l}, \qquad c_l = [X_l;\ Y_l] \nonumber
$$

起点头把当前步的查询 $q = X_{t-1}$ 和左侧重合特征 $\text{ov}_l = \ln(1 + \text{overlap}_l)$ 放在前面，把可预投影缓存的 $c_l$ 放在后面。NO_COPY 打分和 softmax 与 V2 相同。

$$
v_l = [q;\ \text{ov}_l;\ c_l], \qquad s_l = \mathrm{GatedMLP}_{\text{start}}(v_l) \nonumber
$$

为什么要缓存：全量同首词召回遇到高频词时，一步可能有上千个候选。逐个把 1537 维的 $v_l$ 送入 $\mathrm{GatedMLP}_{\text{start}}$ 代价很大，其中 1024 维的 $c_l$ 投影最重。PreProj 的目标是让右窗已满的候选只做一次这部分投影。

怎么拆分：$\mathrm{GatedMLP}_{\text{start}}$ 先做 RMSNorm，再乘纵向拼接的 gate 和 up 权重。RMSNorm 只做两件事：对 $v_l$ 的所有通道乘同一个标量 $\alpha_l$，再逐通道乘训练得到且在推理时固定的增益 $(1 + \gamma)$。把 $\alpha_l$ 移到矩阵乘法之后，把增益预先乘进权重的各列，再按 $[q;\ \text{ov}_l;\ c_l]$ 的列顺序切分，第一层投影就变成三项相加。

$$
\begin{aligned}
[W_q\ \ W_{\text{ov}}\ \ W_c] &= \begin{bmatrix} W_{\text{gate}} \\ W_{\text{up}} \end{bmatrix}\operatorname{diag}(1 + \gamma), \\
[g_l;\ u_l] &= \alpha_l\big(q W_q^\top + \text{ov}_l W_{\text{ov}}^\top + c_l W_c^\top\big).
\end{aligned} \nonumber
$$

怎么缓存：一旦 $l \le t - W$，右窗已满，$c_l$ 在后续解码步中不再变化。此时预先算好并缓存候选投影 $z_l = c_l W_c^\top$，以及还原 $\alpha_l$ 所需的平方和 $n_l = \lVert c_l\rVert_2^2$。

怎么查询：已缓存的位置直接查表，只实时补算尾部 $l > t - W$ 的候选。每步只投影一次 $q$，再为每个候选加上一维重合特征的投影和候选投影 $z_l$。用三部分的平方和还原完整的 RMS 缩放因子 $\alpha_l$，乘回后再过 SiLU 门控和 $W_{\text{down}}$。这里 $D = 3d + 1$ 是输入维数，$\varepsilon$ 沿用 RMSNorm 的设置。训练仍走完整的 $\mathrm{GatedMLP}_{\text{start}}$，预投影在数学上与它完全等价，但浮点舍入可能不同。

$$
\begin{aligned}
\alpha_l &= \left(\frac{\lVert q\rVert_2^2 + \text{ov}_l^2 + n_l}{D} + \varepsilon\right)^{-1/2}, \\
[g_l;\ u_l] &= \alpha_l\big(q W_q^\top + \text{ov}_l W_{\text{ov}}^\top + z_l\big), \\
s_l &= \big(\mathrm{SiLU}(g_l) \odot u_l\big) W_{\text{down}}^\top.
\end{aligned} \nonumber
$$

Step 2. End Head（期望吞吐最大化决策）。

给定起点 $l$ 和可见前缀长度 $t$，块级 softmax 在所有合法块上归一化，得到块概率 $B_b$。从右向左累加并排除当前块，得到严格在块 $b$ 之后的概率 $A_b$。块内有效 token 数 $c_b$ 按 $[l,t)$ 截断。计算某个候选块之前的期望接受数时，假设较早块的终点在该块的有效位置上均匀分布：若真实终点在后面的块，则接受这一块的全部 $c_b$ 个 token，若在本块，则平均接受 $(c_b+1)/2$ 个。对块贡献 $\Delta_b$ 做前缀和，得到当前块之前的期望接受数 $E_{<b}$。

$$
\begin{aligned}
B_b &= P^{\text{end\_blk}}(b \mid l), & A_b &= \sum_{j>b} B_j, \\
lo_b &= \max(l,32b), & hi_b &= \min(t,32(b+1)), \\
c_b &= \max(0,hi_b-lo_b), & \Delta_b &= c_b A_b + \frac{c_b+1}{2} B_b, \\
E_{<b} &= \sum_{j<b} \Delta_j.
\end{aligned} \nonumber
$$

V3 只对块概率最高的块做块内 softmax。记 $T_{b,o} = P^{\text{end\_tok}}(o \mid l,b)$，其中不满足最短复制长度或超出可见前缀的终点概率为零。对 $T_{b,o}$ 做块内后缀和，再合并后续块的概率，得到位置 $p_{b,o}=32b+o$ 能被接受的概率 $S(b,o)$。对块内有效位置的生存概率累加，加上前面各块的近似贡献与验证轮额外推进的 1 个 token，得到期望推进量 $E(b,o)$。

$$
\begin{aligned}
\mathcal{I}_b &= \{o \in \{0,\ldots,31\} : lo_b \le p_{b,o} < hi_b\}, \\
S(b,o) &= \mathbb{I}[o\in\mathcal{I}_b]\left(A_b + B_b \sum_{o'\ge o} T_{b,o'}\right), \\
E(b,o) &= 1 + E_{<b} + \sum_{o'\in\mathcal{I}_b,\ o'\le o} S(b,o').
\end{aligned} \nonumber
$$

设每轮固定开销为 $t_0$，每个草稿 token 的边际成本为 $c$，默认成本比 $\lambda = c/t_0 = 0.0023$。在候选块内只比较满足 $p_{b,o}\ge l+\text{min\_copy}-1$ 的有效位置，选择期望推进量与归一化成本之比最大的末词，并返回右开终点 $r$。这个贝叶斯决策最大化候选范围内的估计吞吐，而非选择概率最大的终点。

$$
U(b,o) = \frac{E(b,o)}{1+\lambda(p_{b,o}-l+1)}, \qquad
\hat{o} = \underset{o\in\mathcal{I}_b,\ p_{b,o}\ge l+\text{min\_copy}-1}{\arg\max}\ U(b,o), \qquad
r = 32b+\hat{o}+1 \nonumber
$$

Training Loss 设计。

起点改用匹配长度加权软标签 Cross Entropy。对正样本，记 $m_t(l)$ 为候选从 $l$ 与目标从 $t$ 向右连续匹配的 token 数，比较长度不超过可见源长度 $t-l$ 和真实复制长度 $r^*-l^*$。在 $\mathcal{A}_t = \{l \in \mathcal{C}_t : m_t(l) \ge \text{min\_copy}\}$ 内按匹配长度归一化得到 $w_l$，同时监督所有等价或长匹配源，其余候选权重为零。负样本仍只监督 NO_COPY。记 $P^{\text{start}}$ 为起点 softmax 分布。

$$
w_l = \frac{m_t(l)}{\sum_{j \in \mathcal{A}_t} m_t(j)}, \qquad l \in \mathcal{A}_t \nonumber
$$

终点沿用 V1/V2 的块级和块内 Cross Entropy，在正样本上使用真实起点 $l^*$ 和真实终点块 $b_r^* = \lfloor(r^*-1)/32\rfloor$，真实块内偏移为 $o_r^* = (r^*-1) \bmod 32$。记 $P^{\text{end\_blk}}$ 和 $P^{\text{end\_tok}}$ 为各自在合法候选上做 softmax 后的分布。两项损失之和是终点的联合 NLL，不加额外惩罚，成本比只用于推理决策。

$$
\begin{aligned}
\mathcal{L}_{\text{start}} &=
\begin{cases}
-\displaystyle\sum_{l \in \mathcal{A}_t} w_l \ln P^{\text{start}}(l), & \text{copy}, \\
-\ln P^{\text{start}}(\text{NO\_COPY}), & \text{非 copy},
\end{cases} \\
\mathcal{L}_{\text{end\_blk}} &= -\ln P^{\text{end\_blk}}(b_r^* \mid l^*), \\
\mathcal{L}_{\text{end\_tok}} &= -\ln P^{\text{end\_tok}}(o_r^* \mid l^*, b_r^*).
\end{aligned} \nonumber
$$

所有抽样位置都计算起点损失，两项终点损失仅在正样本上计入总损失。

$$
\mathcal{L} = \mathcal{L}_{\text{start}} + \mathbb{I}[\text{copy}] \cdot (\mathcal{L}_{\text{end\_blk}} + \mathcal{L}_{\text{end\_tok}}) \nonumber
$$

旧版 V3 实测效果与瓶颈：当时测试的是 $W = 256$ 的版本。16,384 候选纯打分从 1,112.2 μs 降至 67.8 μs，验证集候选召回为 1,784/1,784。四域关 CoT 的 32 题上，纯解码为 168.5 tok/s、总耗时为 128.8s、接受率为 88.9%，同训练集 CopyGen 为 124.9 tok/s / 167.2s。迁移到真实多轮开发任务 SWE-chat 时，旧版记录指出，单正例监督（不同于当前 V3 的软标签）、缺少短窗、单阈值触发和单终点块贪心选择使误提议偏多，由此引出 V4。

### V4：多正例边缘似然

V4 完全沿用 V3（$W = 256$）的网络结构、PreProj 预投影缓存和 $d = 512$ 的两级终点头。不加入前驱特征 $X_{l-1}$ 或 8-token 短右窗，NO_COPY 头仍只使用查询、合法候选的最高分和平均分。终点推理仍只在最高分的合法块（Top-1）内最大化期望吞吐，成本比为 $\lambda = 0.0023$。

相对 V3，V4 唯一的改动是把起点训练的匹配长度加权软标签 Cross Entropy 换成多正例边缘似然，并相应调整复制触发规则。对正样本，沿用 V3 中受可见源长度和真实复制长度限制的向右匹配长度 $m_t(l)$，把所有完整匹配真实片段的候选 $\mathcal{M}_t = \{l \in \mathcal{C}_t : m_t(l) = r^* - l^*\}$ 视为等价正例，最大化它们的起点概率之和。若正例集合为空，则跳过该行起点损失，仍保留终点监督。负样本仍只监督 NO_COPY。

终点损失保持不变，仅对正样本计算块级和块内 Cross Entropy，两项之和是终点的联合 NLL。

$$
\begin{aligned}
\mathcal{L}_{\text{start}} &=
\begin{cases}
-\ln \displaystyle\sum_{l \in \mathcal{M}_t} P^{\text{start}}(l), & \text{copy},\ \mathcal{M}_t \ne \varnothing, \\
0, & \text{copy},\ \mathcal{M}_t = \varnothing, \\
-\ln P^{\text{start}}(\text{NO\_COPY}), & \text{非 copy},
\end{cases} \\
\mathcal{L} &= \mathcal{L}_{\text{start}} + \mathbb{I}[\text{copy}] \cdot (\mathcal{L}_{\text{end\_blk}} + \mathcal{L}_{\text{end\_tok}})
\end{aligned} \nonumber
$$

推理时将起点 softmax 中所有候选的概率相加，得到总复制概率 $P_{\text{copy}} = 1 - P(\text{NO\_COPY})$。有合法候选且 $P_{\text{copy}} \ge 0.5$ 时，从得分最高的候选起点复制，否则不提议复制。

$$
P_{\text{copy}} = \sum_{l \in \mathcal{C}_t} P(l) = 1 - P(\text{NO\_COPY}) = \sigma\big(\operatorname{logsumexp}_{l \in \mathcal{C}_t} s_l - s_{\text{NO\_COPY}}\big) \nonumber
$$

旧版 V4 实测效果：留出集起终点联合命中从 66.6% 提升至 85.4%，极长起点 94.0%，真起点终点 91.1%。SWE-chat 关 CoT 30 题达 317.0s / 32.6 tok/s，快于 AR 的 441.7s / 19.8 tok/s、CopyGen 的 345.5s / 28.0 tok/s 与 V3 的 394.2s / 23.5 tok/s。旧版包含富特征和 Top-4 终点块搜索，这些数据不代表精简后的 V4。

### V5：独立 Query 投影

V5 相对 V4 的唯一改动是为 Query 增加一个独立的 FeatureEncoder。它使用与原编码器相同的结构、隐藏层输入和段标记，但不共享参数。位置 $t$ 的查询 $q$ 由位置 $t-1$ 的隐藏状态编码，不再直接使用 $X_{t-1}$，并用于起点打分、NO_COPY 和终点头。训练只编码抽样位置的查询，推理每次提交只编码最后一个 token 的查询。候选特征 $X_i$、右窗、PreProj 缓存、损失和推理决策均沿用 V4。

### V6

V6 沿用 V5 的特征压缩 $X_i \in \mathbb{R}^{512}$、独立 Query 编码器 $q$ 与全量同首词倒排召回 $\mathcal{C}_t$，统一取消 `NO_COPY` 虚拟类与 `PreProj` 缓存，将起点打分重构为与主模型同维（$d = 512$、$H = 8$ 头、每头 $64$ 维、`RMSNorm` + `SwiGLU`）的 **QKV 缓存双向窗口 Transformer**：所有候选先用小窗 $[l, l+5)$ 粗排至多 $M = 16$ 个候选，再用大窗 $[l, l+512)$ 精排，最后由左侧虚拟节点独立输出二分类概率 $p_l = \sigma(s_l) \in (0, 1)$。终点仍沿用 V3 的 $d = 512$ 两级终点头，成本比为 $\lambda = 0.0023$。

Step 1. 全局 $O(1)$ 增量 QKV 缓存与虚拟起点节点。

对每个可见位置 $i$，将 $512$ 维 $X_i$ 先做 `RMSNorm`，再线性投影成三组 $512$ 维向量（$H = 8$ 头，每头 $64$ 维）：$Q_i, K_i, V_i$，其中 $Q_i, K_i$ 按绝对位置 $i$ 做 RoPE（基数 $1000$），$V_i$ 不旋转，与 $X_i$ 一起缓存在会话中（单步提交增量复杂度为 $O(1)$）。注意窗口内的 $Q_i$ 描述“位置 $i$ 如何查询窗口内信息”，与外层位置 $t$ 的解码查询头 $q$ 区分。对每个合法候选 $l \in \mathcal{C}_t$，由 $q$ 与左侧重合特征 $\text{ov}_l = \ln(1 + \text{overlap}_l)$ 映射得到窗口左侧下标 `0` 的 $512$ 维虚拟节点状态 $v_l^{(0)}$：

$$
Q_i = W_Q\,\mathrm{RMSNorm}(X_i),\quad
K_i = W_K\,\mathrm{RMSNorm}(X_i),\quad
V_i = W_V\,\mathrm{RMSNorm}(X_i),
$$

$$
v_l^{(0)} = W_{\text{init}}\,\mathrm{RMSNorm}([q;\ \text{ov}_l]),\qquad
(R_{l-1} Q_{v})^\top (R_i K_i) = Q_v^\top R_{i-(l-1)} K_i. \nonumber
$$

Step 2. Start Head Stage 1（$[l, l+5)$ 小窗 2 层双向 Transformer 粗排）。

由于最小复制长度为 $5$，粗排让全部 $K = |\mathcal{C}_t|$ 个候选分别把虚拟节点 $v_l^{(0)}$ 插在窗口 $[l, \min(l + 5, t))$ 左侧组成长度 $W + 1$ 的序列（下标 `0` 与窗口内两两可见，无因果掩码），同样经过 2 层双向 Transformer：
- 第 1 层（`CachedAttnBlock`）：虚拟节点现算一组按 $R_{l-1}$ 旋转的 QKV，窗口位置 $i \in [l, l+5)$ 直接复用缓存好的 $(R_i Q_i, R_i K_i, V_i)$，做双向 Attention + 残差 + `SwiGLU` MLP（中间维数 $2d = 1024$）；
- 第 2 层（`SelfAttnBlock`）：对第 1 层更新后的 $W + 1$ 个 $512$ 维状态做 `RMSNorm` 并重新投影 QKV（按窗口内相对位置 `0..W` 做 RoPE），再做 1 层双向 Attention + 残差 + `SwiGLU` MLP；
- 筛选与早停：取第 2 层虚拟节点输出经 $\mathrm{GatedMLP}_{\text{coarse}}$ 得到粗排标量 $s_l^{\text{coarse}}$。推理时若 $\max_{l \in \mathcal{C}_t} \sigma(s_l^{\text{coarse}}) < \text{lim}$，则直接早退判为 `NO_COPY` 跳过精排；否则滤出得分最高的至多 $M = 16$ 个候选组成 $\mathcal{T}_t$ 送入精排。

Step 3. Start Head Stage 2（$[l, l+512)$ 大窗 2 层双向 Transformer 精排与独立阈值触发）。

精排对 $\mathcal{T}_t$ 中的至多 $M = 16$ 个候选在右窗 $[l, \min(l + 512, t))$ 上执行 2 层双向 Transformer：
- 第 1 层（`CachedAttnBlock`）：同样将 $v_l^{(0)}$ 插在窗口左侧，窗口内直接复用缓存的 $(R_i Q_i, R_i K_i, V_i)$ 做双向 Attention + 残差 + `SwiGLU` MLP；
- 第 2 层（`SelfAttnBlock`）：对第 1 层更新后的 $W + 1$ 个 $512$ 维状态做 `RMSNorm` 并重新投影 QKV（按窗口内相对位置 `0..W` 做 RoPE），再做 1 层双向 Attention + 残差 + `SwiGLU` MLP；
- 输出打分：取第 2 层虚拟节点状态经 $\mathrm{GatedMLP}_{\text{fine}}$ 输出精排标量 logit $s_l$（未入选候选记为 $-\infty$）。

推理不再构造 `NO_COPY` 头也不做类间 softmax 竞争：每个候选独立通过 $p_l^{\text{coarse}} = \sigma(s_l^{\text{coarse}})$ 表示“在此复制 vs 跳过”的概率，彻底消除多等价源分票问题。设可在独立 `valid` 集上标定的阈值为 $\text{lim}$（默认 `start_threshold = 0.5`）：仅在粗排后检查 $\max_{l \in \mathcal{C}_t} \sigma(s_l^{\text{coarse}}) \ge \text{lim}$——未过 $\text{lim}$ 直接早退不进精排；一旦过粗排门控，精排不再判 `NO_COPY`，直接从 $\arg\max_{l \in \mathcal{T}_t} s_l$ 发起复制。

$$
p_l^{\text{coarse}} = \sigma(s_l^{\text{coarse}}), \qquad
\text{copy} \iff \max_{l \in \mathcal{C}_t} p_l^{\text{coarse}} \ge \text{lim}, \qquad
l_{\text{pick}} = \underset{l \in \mathcal{T}_t}{\arg\max}\ s_l \nonumber
$$

Training Loss 设计。

粗排（全量合法候选）与精排（Top-$M$ 候选，正样本由 `force_include` 保证至少包含 $1$ 个完整匹配 $\mathcal{M}_t$）均采用正负均衡的二元交叉熵（BCE）：对有完整匹配的正样本锚点，分别对正候选集合 $\mathcal{M}_t$ 与至多 $16$ 个最高分负候选求平均 BCE 再相加，使不同 $K$ 下正负梯度保持 $1:1$ 平衡；对负样本锚点，对最高分的至多 $16$ 个合法候选求平均 BCE 压向 $0$。两项与终点联合损失共同反传：

$$
\begin{aligned}
\mathcal{L}_j &=
\begin{cases}
\overline{\mathrm{BCE}}\big(\{s_l^j\}_{l \in \mathcal{M}_t},\, 1\big)
+ \overline{\mathrm{BCE}}\big(\mathrm{Top}_{16}(\{s_l^j\}_{l \notin \mathcal{M}_t}),\, 0\big), & \text{copy},\ \mathcal{M}_t \ne \varnothing, \\
0, & \text{copy},\ \mathcal{M}_t = \varnothing, \\
\overline{\mathrm{BCE}}\big(\mathrm{Top}_{16}(\{s_l^j\}_{l \in \mathcal{C}_t}),\, 0\big), & \text{非 copy},
\end{cases} \quad j \in \{\text{coarse},\text{start}\}, \\
\mathcal{L} &= \mathcal{L}_{\text{coarse}} + \mathcal{L}_{\text{start}} + \mathbb{I}[\text{copy}] \cdot (\mathcal{L}_{\text{end\_block}} + \mathcal{L}_{\text{end\_tok}}).
\end{aligned} \nonumber
$$
