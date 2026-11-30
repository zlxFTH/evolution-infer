import json

from swe import append_text, assistant_message, read_jsonl, run_cli

def _message_text(content):
  return "\n".join(
    p["text"] for p in content
    if p["type"] in ("input_text", "output_text", "text")
  )

def parse_codex(path):
  messages, names = [], {}
  for event in read_jsonl(path):
    kind = event.get("type")
    if kind == "session_meta" and not messages:
      instructions = event["payload"].get("base_instructions")
      if isinstance(instructions, dict):
        instructions = instructions.get("text")
      if instructions:
        messages.append({"role": "system", "content": instructions})
    if kind != "response_item":
      continue
    item = event["payload"]
    kind = item["type"]
    if kind == "message":
      role = item["role"]
      text = _message_text(item["content"])
      if not text.strip():
        continue
      if role == "assistant":
        append_text(assistant_message(messages), "content", text)
      elif role == "developer" and (
        not messages or messages[-1]["role"] == "system"
      ):
        if messages:
          append_text(messages[0], "content", text)
        else:
          messages.append({"role": "system", "content": text})
      elif role in ("user", "developer"):
        messages.append({"role": "user", "content": text})
    elif kind == "reasoning":
      text = "\n".join(p["text"] for p in item.get("summary", []))
      append_text(assistant_message(messages), "thinking", text)
    elif kind in ("function_call", "custom_tool_call"):
      call_id, name = item["call_id"], item["name"]
      names[call_id] = name
      args = (
        item["arguments"] if kind == "function_call"
        else {"input": item["input"]}
      )
      assistant_message(messages)["tool_calls"].append({
        "id": call_id, "name": name, "arguments": args,
      })
    elif kind in ("function_call_output", "custom_tool_call_output"):
      call_id, output = item["call_id"], item["output"]
      if isinstance(output, list):
        output = _message_text(output)
      elif not isinstance(output, str):
        output = json.dumps(output, ensure_ascii=False)
      messages.append({
        "role": "tool", "tool_call_id": call_id,
        "name": names.get(call_id, ""), "content": output,
      })
  return messages

if __name__ == "__main__":
  run_cli("Codex", parse_codex, "codex.jsonl")
