Dataset

CopyGen

Copy Locator（左/右定位器）

DSpark

N-Gram

Mix（DSpark + CopyLocator 混合架构）

### 模块结构

```text
evo_infer/
  common/            共享底层组件（FeatureEncoder、StartIndex、GDNBlock、hazard 等）
  l_locator/         左 locator（起点定位，独立于 r_locator / mix）
  r_locator/         右 locator（终点定位：two_stage / full_attn / causal_attn / gdn）
  ngram/             后缀 n-gram 查找（Prompt Lookup Decoding）
  copygen/           CopyGen 触发头与长度头
  dspark/            DSpark 草稿模型与置信度调度
  mix/               Mix 混合投机架构（独立于 l_locator / r_locator）
  engine/            调度、KV cache、drafter、解码循环
  model/             Qwen 主干模型与 MLP / RMSNorm
  ops/               attention / GDN / RoPE 等算子
train/
  locator_common.py  特征缓存、anchor 采样与训练公共流程
  l_locator/train.py 左 locator 训练入口
  r_locator/train.py 右 locator 训练入口
  copygen.py         CopyGen 训练入口
  dspark.py          DSpark 训练入口
```

### 推理

`Params.spec.mode` 统一指定投机模式，仅支持 8 种合法值：
`"none"` / `"dspark"` / `"ngram"` / `"copygen"` / `"copy_locator"` /
`"copygen+dspark"` / `"copy_locator+dspark"` / `"mix"`。

```python
from evo_infer import LLM, Params

params = Params()
params.spec.mode = "copy_locator+dspark"
params.spec.l_backend = "attn"
params.spec.r_backend = "gdn"
params.spec.l_ckpt = "checkpoints/l_locator.pt"
params.spec.r_ckpt = "checkpoints/r_locator.pt"
params.spec.dspark_ckpt = "checkpoints/dspark.pt"

llm = LLM("model/qwen", params)
print(llm.generate(["请复制下面这段代码：..."]))
```

使用混合架构 `mix`：

```python
params = Params()
params.spec.mode = "mix"
params.spec.mix_ckpt = "checkpoints/mix.pt"

llm = LLM("model/qwen", params)
```

### 训练入口

在仓库根目录运行，使用 `--help` 查看参数：

```sh
PYTHONPATH=. .venv/bin/python -m train.copygen --help
PYTHONPATH=. .venv/bin/python -m train.dspark --help
PYTHONPATH=. .venv/bin/python -m train.locator_common --help
PYTHONPATH=. .venv/bin/python -m train.l_locator.train --help
PYTHONPATH=. .venv/bin/python -m train.r_locator.train --help
```

### Locator 后端

左/右 locator 均为可插拔后端，默认分别为 `attn` 和 `two_stage`。
训练入口用 `--backend` 选择：

```sh
PYTHONPATH=. .venv/bin/python -m train.l_locator.train --backend attn
PYTHONPATH=. .venv/bin/python -m train.r_locator.train --backend two_stage
```

右侧后端支持 `two_stage` / `full_attn` / `causal_attn` / `gdn`。
