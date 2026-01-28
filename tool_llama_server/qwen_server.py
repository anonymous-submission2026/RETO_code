#copy of llama3_server.py 

import argparse
from flask import Flask, request, jsonify

from inference.LLM.tool_llama3_model import ToolLLaMA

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

def _extract_tool_calls_history(text: str):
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



def _extract_tool_calls(text: str):
    calls = []
    for m in ACTION_BLOCK_RE.finditer(text or ""):
        name = m.group("name").strip()
        args_raw = _repair_json_trunc(m.group("args").strip())


        args = {}
        try:
            parsed = json.loads(args_raw)
            if isinstance(parsed, dict):
                args = parsed
        except Exception:
            if "Finish" in name:
                m_rt = re.search(r'"return_type"\s*:\s*"([^"]+)"', args_raw)
                m_fa = re.search(r'"final_answer"\s*:\s*(.+)$', args_raw, re.DOTALL)
                if m_rt and m_fa:
                    rt = m_rt.group(1)
                    fa = m_fa.group(1).strip()

                    fa = re.sub(r'\s*}\s*$', '', fa)
                    fa = re.sub(r'\s*,\s*$', '', fa)
                    if fa.startswith('"'):
                        fa = fa[1:]
                        if fa.endswith('"'):
                            fa = fa[:-1]

                    args = {"return_type": rt, "final_answer": fa}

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
    if name.strip() == "Finish":
        args = call.get("arguments", {})
        if not isinstance(args, dict):
            return True
        if ("return_type" not in args) or ("final_answer" not in args):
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

def _sanitize_tool_calls_old(tool_calls, allowed=None):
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
            args_str = args 
            try:
                args = json.loads(args)
                if not isinstance(args, dict):
                    args = {}
            except:
                args = {}
                rt_match = re.search(r'"return_type"\s*:\s*"([^"]+)"', args_str)
                if rt_match:
                    args["return_type"] = rt_match.group(1)
                fa_match = re.search(r'"final_answer"\s*:\s*"(.+)', args_str, re.DOTALL)
                if fa_match:
                    fa_val = fa_match.group(1)
                    if fa_val.endswith('"}'):
                        fa_val = fa_val[:-2]
                    elif fa_val.endswith('}'):
                        fa_val = fa_val[:-1]
                    args["final_answer"] = fa_val  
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

    if isinstance(ret, tuple):
        raw_output_content = ret[0].get("content", "")
    else:
        raw_output_content = ret.get("content", "")
    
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

    if not recovered and isinstance(output.get("_raw_predictions"), str):
        recovered = _extract_tool_calls(output["_raw_predictions"])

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
        "--llama_template", type=str, required=False, default="tool-llama-single-round", help="conversation template"
    )
    parser.add_argument(
        "--llama_device", type=str, required=False, default="cuda:0", help="Device to use for inference"
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.9, help="vLLM GPU memory utilization limit"
    )

    args = parser.parse_args()
    llm = ToolLLaMA(args.llama_model_path, args.llama_template, args.llama_device)

    print("Model loaded successfully")

    app.run(host="0.0.0.0", debug=False, use_reloader=False, port=args.port)
