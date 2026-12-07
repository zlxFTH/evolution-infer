Dataset

Copy Locator v0-v5

Copygen

DSpark

### 训练入口

在仓库根目录运行，使用 `--help` 查看参数：

```sh
PYTHONPATH=. .venv/bin/python -m train.copygen --help
PYTHONPATH=. .venv/bin/python -m train.dspark --help
PYTHONPATH=. .venv/bin/python -m train.copy_locator.cache --help
PYTHONPATH=. .venv/bin/python -m train.copy_locator.train_l --help
PYTHONPATH=. .venv/bin/python -m train.copy_locator.train_r --help
```

### Locator 后端

左/右 locator 均为可插拔后端，默认分别为 `attn` 和 `two_stage`。
训练入口用 `--backend` 选择，评测和基准脚本用 `--l-backend` /
`--r-backend` 选择：

```sh
PYTHONPATH=. .venv/bin/python -m train.copy_locator.train_l --backend attn
PYTHONPATH=. .venv/bin/python -m train.copy_locator.train_r --backend two_stage
PYTHONPATH=. .venv/bin/python -m scripts.eval_locator \
  --l-backend attn --r-backend two_stage --out metrics.json
PYTHONPATH=. .venv/bin/python -m scripts.bench_copy \
  --l-backend attn --r-backend two_stage --out bench.jsonl
```

新增后端时，实现 `predict_end` / `prepare_eval` / `loss`
（左后端还需 `use_query_encoder` 与 `encode_query`），
注册到 `L_BACKENDS` / `R_BACKENDS` 即可，训练与评测代码无需改动。

