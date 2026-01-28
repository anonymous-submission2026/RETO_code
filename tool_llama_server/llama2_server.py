# tool_llama_server/llama2_server.py

import argparse
from flask import Flask, request, jsonify

from inference.LLM.tool_llama2_model import ToolLLaMA
from common_utils import replace_llama_with_condense


import re
import json


ACTION_BLOCK_RE = re.compile(
    r"Action:\s*(?P<name>[^\n]+)\s*\nAction Input:\s*(?P<args>\{[\s\S]*?)(?:\nAction:|\Z)",
    re.MULTILINE
)



def _repair_json_trunc(s: str) -> str:
    if not s:
        return "{}"
    ob, cb = s.count("{"), s.count("}")
    if cb < ob:
        s = s + ("}" * (ob - cb))
    return s

def _extract_tool_calls(text: str):
    calls = []
    for m in ACTION_BLOCK_RE.finditer(text or ""):
        name = m.group("name").strip()
        args_raw = _repair_json_trunc(m.group("args").strip())
        try:
            args = json.loads(args_raw)
            if not isinstance(args, dict):
                args = {}
        except Exception:
            args = {}
        if "Finish" in name:
            name = "Finish"
        calls.append({"name": name, "arguments": args})
    return calls

def _is_polluted_call(call) -> bool:
    if not isinstance(call, dict):
        return True
    name = call.get("name", "")
    if not isinstance(name, str):
        return True
    if "\n" in name or len(name) > 80:
        return True
    low = name.lower()
    if ("action" in low) or ("request" in low) or ("user" in low):
        return True
    return False


def _allowed_toolnames(functions):
    allowed = set()
    for f in functions or []:
        if isinstance(f, dict) and "name" in f:
            allowed.add(f["name"])
    return allowed

def _sanitize_tool_calls(tool_calls, allowed=None):
    cleaned = []
    for c in tool_calls or []:
        if not isinstance(c, dict):
            continue
        name = c.get("name")
        args = c.get("arguments", {})
        if not isinstance(name, str):
            continue
        if "Finish" in name:
            name = "Finish"
        if isinstance(args, str):
            args = {}
        if not isinstance(args, dict):
            args = {}
        if allowed and (name not in allowed):
            continue
        cleaned.append({"name": name, "arguments": args})
    return cleaned



app = Flask(__name__)


@app.route("/llama_parse", methods=["POST"])
def llama_parse():
    data = request.get_json()

    llm.change_messages(data["messages"])
    output = llm.parse(functions=data["functions"], process_id=0)

    return jsonify(output)


@app.route("/llama_parse_parallel", methods=["POST"])
def llama_parse_parallel():
    data = request.get_json()

    llm.change_messages(data["messages"])
    output = llm.parse_parallel(functions=data["functions"], process_id=0)

    return jsonify(output)




@app.route("/llama_parse_parallel_robust", methods=["POST"])
def llama_parse_parallel_robust():
    data = request.get_json()
    llm.change_messages(data["messages"])

    ret = llm.parse_parallel(functions=data["functions"], process_id=0)
    if isinstance(ret, tuple) and len(ret) == 4:
        output, error_code, completion_tokens, prompt_tokens = ret
    else:
        output = ret
        error_code, completion_tokens, prompt_tokens = 0, 0, 0

    allowed = _allowed_toolnames(data.get("functions", []))
    raw_tool_calls = output.get("tool_calls") or []


    if raw_tool_calls is None:
        raw_tool_calls = []
    elif isinstance(raw_tool_calls, dict):
        raw_tool_calls = [{"name": "Finish", "arguments": raw_tool_calls}]
    elif isinstance(raw_tool_calls, str):
        raw_tool_calls = [{"name": "__polluted__", "arguments": raw_tool_calls}]
    elif isinstance(raw_tool_calls, list):
        pass
    else:
        raw_tool_calls = []

    if raw_tool_calls and not any(_is_polluted_call(c) for c in raw_tool_calls):
        cleaned = _sanitize_tool_calls(raw_tool_calls, allowed=allowed)
        if cleaned:
            output["tool_calls"] = cleaned
            output["_robust_mode"] = "pass_through_clean"
            return jsonify([output, error_code, completion_tokens, prompt_tokens])

    recovered = []
    for c in raw_tool_calls:
        if isinstance(c, dict) and isinstance(c.get("arguments"), str):
            recovered.extend(_extract_tool_calls(c["arguments"]))

    if not recovered and isinstance(output.get("content"), str):
        recovered = _extract_tool_calls(output["content"])

    if allowed:
        recovered = [c for c in recovered if c["name"] in allowed]

    if not recovered:
        cleaned = _sanitize_tool_calls(raw_tool_calls, allowed=allowed)
        output["tool_calls"] = cleaned
        output["_robust_mode"] = "failed_recover_fallback_sanitize"
        return jsonify([output, error_code, completion_tokens, prompt_tokens])

    output["tool_calls"] = recovered
    output["_robust_mode"] = "recovered_from_react_text"
    return jsonify([output, error_code, completion_tokens, prompt_tokens])





if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8555, help="Port number for the Flask server")
    parser.add_argument("--llama_model_path", type=str, required=True, help="Path to the tool-llama model file")
    parser.add_argument(
        "--llama_template",
        type=str,
        required=False,
        default="tool-llama-single-round",
        help="conversation template",
    )
    parser.add_argument(
        "--llama_device", type=str, required=False, default="cuda:0", help="Device to use for inference"
    )
    parser.add_argument(
        "--max_source_sequence_length",
        type=int,
        default=4096,
        required=False,
        help="original maximum model sequence length",
    )
    parser.add_argument(
        "--max_sequence_length", type=int, default=8192, required=False, help="maximum model sequence length"
    )
    parser.add_argument("--corpus_tsv_path", type=str, default="", help="默认不需要，只有在open-domain下才需要指定")

    args = parser.parse_args()
    ratio = int(args.max_sequence_length / args.max_source_sequence_length)
    replace_llama_with_condense(ratio=ratio)
    llm = ToolLLaMA(args.llama_model_path, args.llama_template, args.llama_device)

    print("Model loaded successfully")

    app.run(host="0.0.0.0", debug=False, use_reloader=False, port=args.port)
