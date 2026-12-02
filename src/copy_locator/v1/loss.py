from ..common import BLOCK_SIZE
from ..training import Anchors, ce, two_stage_end_losses

def loss(locator, x, tokens, prompt_len, anchors, *, candidates=None):
  batch = Anchors(x, anchors)
  targets = (batch.left // BLOCK_SIZE + 1).masked_fill(~batch.positive, 0)
  block_loss = ce(locator.start_blocks(x, batch.visible), targets)
  visible, left, _ = batch.ends()
  token_loss = x.new_zeros(())
  if len(left):
    logits = locator.start_tokens(x, visible, left // BLOCK_SIZE)
    token_loss = ce(logits, left % BLOCK_SIZE)
  return {
    "start_block": block_loss, "start_tok": token_loss,
    **two_stage_end_losses(locator, x, batch),
  }
