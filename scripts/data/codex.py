import json

from swe import add_txt, asst, read_jsonl, run

def msg_txt(blocks):
  types = "input_text", "output_text", "text"
  return "\n".join(b["text"] for b in blocks if b["type"] in types)

def parse_codex(p):
  msgs, names = [], {}
  for ev in read_jsonl(p):
    k = ev.get("type")
    if k == "session_meta" and not msgs:
      s = ev["payload"].get("base_instructions")
      if isinstance(s, dict):
        s = s.get("text")
      if s:
        msgs.append({"role": "system", "content": s})
    if k != "response_item":
      continue
    m = ev["payload"]
    k = m["type"]
    if k == "message":
      role, s = m["role"], msg_txt(m["content"])
      if not s.strip():
        continue
      if role == "developer" and msgs and msgs[-1]["role"] == "system":
        add_txt(msgs[0], "content", s)
      elif role == "assistant":
        add_txt(asst(msgs), "content", s)
      elif role in ("user", "developer"):
        role = "system" if role == "developer" and not msgs else "user"
        msgs.append({"role": role, "content": s})
    elif k == "reasoning":
      s = "\n".join(b["text"] for b in m.get("summary", []))
      add_txt(asst(msgs), "thinking", s)
    elif k in ("function_call", "custom_tool_call"):
      cid, name = m["call_id"], m["name"]
      names[cid] = name
      args = m["arguments"] if k == "function_call" else {"input": m["input"]}
      asst(msgs)["tool_calls"].append({
        "id": cid, "name": name, "arguments": args,
      })
    elif k in ("function_call_output", "custom_tool_call_output"):
      cid, s = m["call_id"], m["output"]
      if isinstance(s, list):
        s = msg_txt(s)
      elif not isinstance(s, str):
        s = json.dumps(s, ensure_ascii=False)
      msgs.append({
        "role": "tool", "tool_call_id": cid,
        "name": names.get(cid, ""), "content": s,
      })
  return msgs

if __name__ == "__main__":
  run("Codex", parse_codex, "codex.jsonl", "codex")
