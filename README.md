Dataset

CopyGen

Copy Locator（左/右定位器）

DSpark

N-Gram

### 模块结构

```text
evo_infer/
  l_locator/        左 locator（起点定位，零依赖 r_locator）
    encoder.py      FeatureEncoder / HIDDEN_LAYERS / MIN_COPY
    index.py        StartIndex
    training.py     Anchors / candidate_batch
    attn.py         AttnLLocator / LSession
  r_locator/        右 locator（终点定位，零依赖 l_locator）
    encoder.py      FeatureEncoder / Anchors / HIDDEN_LAYERS / MIN_COPY
    two_stage.py    TwoStageRLocator（默认）
    full_attn.py    FullAttnRLocator
    causal_attn.py  CausalAttnRLocator
    gdn.py          GDNRLocator
    hazard.py       Hazard 流式扫描公共件
  ngram/             后缀 n-gram 查找（Prompt Lookup Decoding）
  copygen/           CopyGen 触发头与长度头
  dspark/            DSpark 草稿模型
  engine/            调度、KV cache、drafter、解码循环
  model/             主干模型与 MLP / RMSNorm
  ops/               attention / GDN / RoPE 等算子
train/
  locator_common.py  特征缓存、anchor 采样与训练公共流程
  l_locator/train.py 左 locator 训练入口
  r_locator/train.py 右 locator 训练入口
```

### 推理

`Params.spec` 统一描述草稿配置，`copy` 只接受
`None` / `"copygen"` / `"copy_locator"` / `"ngram"`：

```python
from evo_infer import LLM, Params

params = Params()
params.spec.copy = "copy_locator"
params.spec.l_backend = "attn"
params.spec.r_backend = "two_stage"
params.spec.l_ckpt = "checkpoints/l_locator.pt"
params.spec.r_ckpt = "checkpoints/r_locator.pt"
params.spec.dspark = True
params.spec.dspark_ckpt = "checkpoints/dspark.pt"

llm = LLM("model/qwen", params)
print(llm.generate(["请复制下面这段代码：..."]))
```

也可以直接传参覆盖 spec：

```python
llm = LLM("model/qwen", params, copy="ngram", dspark=False)
params.spec.ngram_size = 4
params.spec.ngram_draft = 16
```

`copy` 与 `dspark` 可以串行组合：先由 copy drafter 提案，
剩余序列再交给 DSpark，验证失败时统一回滚 GDN 状态。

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
新增后端时，实现 `predict_end` / `prepare_eval` / `loss`
（左后端还需 `use_query_encoder` 与 `encode_query`），
注册到 `L_BACKENDS` / `R_BACKENDS` 即可，训练与推理代码无需改动。
