import torch

def build_tree_mask(
  tree_parents: list[int], prefix_len: int, device,
) -> torch.Tensor:
  seq_len = len(tree_parents)
  mask = torch.ones(
    (seq_len, prefix_len + seq_len), dtype=torch.bool, device=device,
  )
  mask[:, prefix_len:] = False
  rows, cols = [], []
  for i in range(seq_len):
    cur = i
    while cur != -1:
      rows.append(i)
      cols.append(prefix_len + cur)
      cur = tree_parents[cur]
  row, col = torch.tensor([rows, cols], dtype=torch.long, device=device)
  mask[row, col] = True
  return mask

def build_tree_conv_idx(
  tree_parents: list[int], k_len: int, device,
) -> torch.Tensor:
  windows = []
  for i in range(len(tree_parents)):
    nodes = []
    cur = i
    while cur != -1 and len(nodes) < k_len + 1:
      nodes.append(k_len + cur)
      cur = tree_parents[cur]
    missing = k_len + 1 - len(nodes)
    windows.append([*range(k_len - missing, k_len), *reversed(nodes)])
  return torch.tensor(windows, dtype=torch.long, device=device).reshape(
    -1, k_len + 1,
  )
