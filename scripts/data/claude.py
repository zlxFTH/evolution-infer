from swe import add_txt, asst, read_jsonl, run

def user_msgs(blocks):
  buf = []
  for b in blocks:
    k = b["type"]
    if k == "text" and b["text"].strip():
      buf.append(b["text"])
    elif k == "tool_result":
      if buf:
        yield {"role": "user", "content": "\n".join(buf)}
        buf.clear()
      s = b.get("content") or ""
      if isinstance(s, list):
        s = "\n".join(c["text"] for c in s if c["type"] == "text")
      yield {"role": "tool", "tool_call_id": b["tool_use_id"], "content": s}
  if buf:
    yield {"role": "user", "content": "\n".join(buf)}

def parse_claude(p):
  msgs, by_id, names = [], {}, {}
  for ev in read_jsonl(p):
    role = ev.get("type")
    if role not in ("user", "assistant"):
      continue
    msg = ev["message"]
    blocks = msg.get("content") or []
    if isinstance(blocks, str):
      blocks = [{"type": "text", "text": blocks}]
    if role == "user":
      msgs.extend(user_msgs(blocks))
      continue
    # 同一条助手消息可能分多次记录。
    mid = msg.get("id")
    m = by_id.get(mid)
    if m is None:
      m = asst(msgs)
      if mid:
        by_id[mid] = m
    for b in blocks:
      k = b["type"]
      if k in ("thinking", "text"):
        add_txt(m, "content" if k == "text" else k, b[k])
      elif k == "tool_use":
        cid, name = b.get("id", ""), b.get("name", "")
        if cid:
          names[cid] = name
        m["tool_calls"].append({
          "id": cid, "name": name, "arguments": b.get("input", {}),
        })
  for m in msgs:
    if m["role"] == "tool":
      m["name"] = names.get(m["tool_call_id"], "")
  return msgs

if __name__ == "__main__":
  run("Claude Code", parse_claude, "claude_code.jsonl")
