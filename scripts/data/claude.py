from swe import append_text, assistant_message, read_jsonl, run_cli

def _user_messages(content):
  if isinstance(content, str):
    if content.strip():
      yield {"role": "user", "content": content}
    return
  text = []
  for block in content:
    if block["type"] == "text" and block["text"].strip():
      text.append(block["text"])
    elif block["type"] == "tool_result":
      if text:
        yield {"role": "user", "content": "\n".join(text)}
        text.clear()
      body = block.get("content") or ""
      if isinstance(body, list):
        body = "\n".join(p["text"] for p in body if p["type"] == "text")
      yield {
        "role": "tool", "tool_call_id": block["tool_use_id"], "content": body,
      }
  if text:
    yield {"role": "user", "content": "\n".join(text)}

def parse_claude(path):
  messages, by_id, names = [], {}, {}
  for event in read_jsonl(path):
    role = event.get("type")
    if role not in ("user", "assistant"):
      continue
    msg = event["message"]
    content = msg.get("content") or ""
    if role == "user":
      messages.extend(_user_messages(content))
      continue

    mid = msg.get("id")
    assistant = by_id.get(mid)
    if assistant is None:
      assistant = assistant_message(messages)
      if mid:
        by_id[mid] = assistant
    if isinstance(content, str):
      append_text(assistant, "content", content)
      continue
    for block in content:
      kind = block["type"]
      if kind == "thinking":
        append_text(assistant, "thinking", block["thinking"])
      elif kind == "text":
        append_text(assistant, "content", block["text"])
      elif kind == "tool_use":
        call_id, name = block["id"], block["name"]
        names[call_id] = name
        assistant["tool_calls"].append({
          "id": call_id, "name": name, "arguments": block["input"],
        })

  for msg in messages:
    if msg["role"] == "tool":
      msg["name"] = names.get(msg["tool_call_id"], "")
  return messages

if __name__ == "__main__":
  run_cli("Claude Code", parse_claude, "claude_code.jsonl")
