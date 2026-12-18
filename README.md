<p align="center">
  <img src="assets/logo.png" alt="Evolution-Infer" width="360">
</p>

### Benchmark

<p align="center">
  <img src="results/baseline_all.png" alt="Benchmark" width="100%">
</p>

### 模块结构

```text
evo_infer/
  utils/             共享底层组件（FeatureEncoder、GDN、MLP、RMSNorm、RoPE）
  l_locator/         左 locator（1-Query GQA Cross-Attention 起点定位）
  r_locator/         右 locator（GDN 终点定位）
  copygen/           CopyGen 触发头与长度头
  dspark/            DSpark 草稿模型、CUDA Graph 与置信度调度
  mix/               Mix 混合投机架构（Trie 校验 + DSpark 兜底）
  engine/            调度、KV cache、drafter、解码循环
  model/             Qwen 主干模型
  ops/               attention / GDN / RoPE 等算子
train/
  utils/
    data.py          多轮对话、助手回复区间、DP 复制标注与定位器采样
    features.py      特征提取、读取与预取
    locator.py       定位器数据集、编码与分块反传
    common.py        公共配置、主模型加载与训练结果保存
  l_locator/         左定位器采样、损失反传与阈值评估
  r_locator/         右定位器采样、损失反传与阈值评估
  copygen/           CopyGen 标签、损失与评估
  dspark/
    data.py          锚点、分歧前缀与分块
    forward.py       冻结层加载与两种模式的前向
    loss.py          蒸馏、验证头损失与温度标定
    train.py         整批按 token 加权、分块反传
scripts/             构建缓存、训练、微调与评估的命令行入口
```

### 推理

`Params.spec.mode` 统一指定投机模式，支持 6 种合法值：
`"none"` / `"dspark"` / `"copygen"` / `"copy_locator"` /
`"copy_locator+dspark"` / `"mix"`。

```python
from evo_infer.engine.llm import LLM
from evo_infer.model.qwen import load_qwen
from evo_infer.params import Params

params = Params()
params.spec.mode = "copy_locator+dspark"
params.spec.l_ckpt = "checkpoints/l_locator_rl.pt"
params.spec.r_ckpt = "checkpoints/r_locator_ft_v2.pt"
params.spec.dspark_ckpt = "checkpoints/dspark_chat_ft.pt"

model = load_qwen("model/qwen", params)
llm = LLM(model, params)
print(llm.generate([[...]], [1024]))
```

使用混合架构 `mix`：

```python
params = Params()
params.spec.mode = "mix"
params.spec.l_ckpt = "checkpoints/l_locator_rl.pt"
params.spec.r_ckpt = "checkpoints/r_locator_ft_v2.pt"
params.spec.dspark_ckpt = "checkpoints/dspark_chat_ft.pt"

model = load_qwen("model/qwen", params)
llm = LLM(model, params)
```

### 训练与评估入口

激活虚拟环境后，在仓库根目录用 `--help` 查看参数。
左定位器的评估随训练执行，右定位器也支持单独评估。

```sh
python -m scripts.build_cache --help
python -m scripts.train_copygen --help
python -m scripts.train_l_locator --help
python -m scripts.train_r_locator --help
python -m scripts.finetune_r_locator_v1 --help
python -m scripts.finetune_r_locator_v2 --help
python -m scripts.eval_r_locator --help
python -m scripts.train_dspark --help
```
