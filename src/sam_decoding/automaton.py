from dataclasses import dataclass, field

@dataclass(slots=True)
class _State:
  length: int
  endpos: int
  link: int = -1
  edges: dict[int, int] = field(default_factory=dict)

class SuffixAutomaton:
  """Index tokens online, keeping the earliest exclusive end per state."""

  def __init__(self):
    self._states = [_State(0, 0)]
    self._last = self._match = 0
    self.match_len = self.endpos = 0

  def extend(self, tok: int):
    states = self._states
    parent = self._last
    size = states[parent].length + 1
    cur = self._last = len(states)
    states.append(_State(size, size, 0))
    while parent >= 0 and tok not in states[parent].edges:
      states[parent].edges[tok] = cur
      parent = states[parent].link
    if parent < 0:
      return

    target = states[parent].edges[tok]
    length = states[parent].length + 1
    state = states[target]
    if length == state.length:
      states[cur].link = target
      return

    clone = len(states)
    states.append(_State(length, state.endpos, state.link, state.edges.copy()))
    while parent >= 0 and states[parent].edges.get(tok) == target:
      states[parent].edges[tok] = clone
      parent = states[parent].link
    state.link = states[cur].link = clone
    # The shorter matches now belong to the clone, not the original state.
    if self._match == target and self.match_len <= length:
      self._match = clone

  def step_and_extend(self, tok: int):
    """Match the streamed suffix before indexing its newest token."""
    states = self._states
    match, length = self._match, self.match_len
    while match and tok not in states[match].edges:
      match = states[match].link
      length = states[match].length
    self._match = states[match].edges.get(tok, 0)
    self.match_len = length + 1 if self._match else 0
    self.endpos = states[self._match].endpos
    self.extend(tok)
