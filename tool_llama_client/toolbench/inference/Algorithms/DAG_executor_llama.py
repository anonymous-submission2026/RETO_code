import json
import random
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Union, Optional, Tuple
from ..Tree.Tree import my_tree, tree_node
from .base_search import base_search_method
from typing import Any, Dict, List, Optional, Tuple
import re



FORMAT_INSTRUCTIONS_SYSTEM_FUNCTION = (
    "You are a tool caller.\n"
    "- Produce tool calls via the `tool_calls` field only.\n"
    "- Do NOT write explanations.\n"
    "- Follow the allowed tools for the current step strictly.\n"
)
FORMAT_INSTRUCTIONS_USER_FUNCTION = (
    "User query:\n{input_description}\n"
)




def call_single_api(io_state, action_name: str, action_input: Dict, index: int):

    if "Finish" in action_name:
        action_name = "Finish"
    obs = io_state.step(action_name=action_name, action_input=action_input) 
    return {index: (obs, action_name, action_input)}


def parallel_call_apis(io_state, tool_calls: List[Dict[str, Union[str, Dict]]]):

    if not tool_calls:
        return []

    with ThreadPoolExecutor(max_workers=len(tool_calls)) as executor:
        results = []
        futures = []
        for i, tool_call in enumerate(tool_calls):
            if "name" not in tool_call or "arguments" not in tool_call:
                continue
            futures.append(
                executor.submit(
                    call_single_api,
                    io_state,
                    tool_call["name"],
                    tool_call["arguments"],
                    i,
                )
            )

        for future in as_completed(futures):
            result = future.result()
            results.append(result)

    results = sorted(results, key=lambda x: list(x.keys())[0])
    results = [result[list(result.keys())[0]] for result in results]
    return results


class DAG_executor_llama(base_search_method):

    _global_stats = {
        "schema_gate_rejected": 0,
        "schema_repair_attempt": 0,
        "schema_repair_success": 0,
        "schema_repair_failed": 0,
        "tool_exec_error": 0,
        "deterministic_retry_attempt": 0,
        "deterministic_retry_success": 0,
        "llm_repair_on_error_attempt": 0,
        "llm_repair_on_error_success": 0,
        "finish_retry_attempt": 0,
        "finish_retry_success": 0,
        "llm_repair_calls_total": 0,
    }

    @classmethod
    def print_global_stats(cls):
        print("\n" + "=" * 50)
        print("[GLOBAL REPAIR STATS - ALL SAMPLES]")
        for k, v in cls._global_stats.items():
            print(f"  {k}: {v}")
        print("=" * 50 + "\n")

    def _bump(self, key: str, n: int = 1):
        if not hasattr(self, "repair_stats") or self.repair_stats is None:
            self.repair_stats = {}
        self.repair_stats[key] = int(self.repair_stats.get(key, 0)) + int(n)

        print(f"[DEBUG][pid={self.process_id}] _bump({key}, {n}) -> {self.repair_stats[key]}")

        DAG_executor_llama._global_stats[key] += int(n)

    def __init__(self, llm, io_func, process_id: int = 0, callbacks=None,
                 ablation_mode: str = "dag"):
        super(DAG_executor_llama, self).__init__(llm, io_func, process_id, callbacks)
        self.io_func = io_func
        self.llm = llm
        self.process_id = process_id
        self.callbacks = callbacks if callbacks is not None else []
        self.enable_repair_on_error = True   
        self.repair_budget = 5               
        

        print("===Check LLM wrapper===")
        print("LLM wrapper class:", type(self.llm), getattr(self.llm, "__class__", None))
        print("LLM wrapper module:", type(self.llm).__module__)
        print(f"Ablation mode: {self.ablation_mode}")  



        self.restart()



    def restart(self):
        self.status = 0                  
        self.terminal_node = []          
        self.give_up_node = []           
        self.now_expand_num = 0

        self.query_count = 0
        self.total_tokens = 0
        self.completion_tokens = 0
        self.prompt_tokens = 0
        self.cost_time = 0

        self.dag_layers: List[List[str]] = []
        

        self.trace: List[Dict] = []
        self.run_id = int(time.time() * 1000)
        self.step_idx = 0


        self.repair_budget = 5


        self.repair_stats = {
            "schema_gate_rejected": 0,
            "schema_repair_attempt": 0,
            "schema_repair_success": 0,
            "schema_repair_failed": 0,

            "tool_exec_error": 0,
            "deterministic_retry_attempt": 0,
            "deterministic_retry_success": 0,
            "llm_repair_on_error_attempt": 0,
            "llm_repair_on_error_success": 0,

            "finish_retry_attempt": 0,
            "finish_retry_success": 0,

            "llm_repair_calls_total": 0,
        }

    def _trace_event(self, event: str, **kwargs):
        rec = {
            "t_ms": int(time.time() * 1000),
            "run_id": getattr(self, "run_id", None),
            "process_id": self.process_id,
            "event": event,
            "step_idx": getattr(self, "step_idx", 0),
            "query_count": self.query_count,
            "kwargs": kwargs,
        }
        self.trace.append(rec)
        self.step_idx = rec["step_idx"] + 1


    def _repair_report_str(self) -> str:
        s = getattr(self, "repair_stats", {}) or {}
        lines = [
            "[REPAIR STATS]",
            f"- schema_gate_rejected: {s.get('schema_gate_rejected', 0)}",
            f"- schema_repair_attempt/success/failed: {s.get('schema_repair_attempt',0)}/{s.get('schema_repair_success',0)}/{s.get('schema_repair_failed',0)}",
            f"- tool_exec_error: {s.get('tool_exec_error', 0)}",
            f"- deterministic_retry_attempt/success: {s.get('deterministic_retry_attempt',0)}/{s.get('deterministic_retry_success',0)}",
            f"- llm_repair_on_error_attempt/success: {s.get('llm_repair_on_error_attempt',0)}/{s.get('llm_repair_on_error_success',0)}",
            f"- finish_retry_attempt/success: {s.get('finish_retry_attempt',0)}/{s.get('finish_retry_success',0)}",
            f"- llm_repair_calls_total: {s.get('llm_repair_calls_total', 0)}",
        ]
        return "\n".join(lines)


    def _build_tool_schema_index(self) -> Dict[str, Dict]:
        idx = {}
        funcs = getattr(self.io_func, "functions", None)
        if not funcs:
            funcs = getattr(self.io_func, "functions_schema", None)
        if not funcs:
            funcs = getattr(self.io_func, "function", None)

        funcs = getattr(self.io_func, "functions", funcs) or []
        for f in funcs:
            try:
                name = f.get("name")
                params = f.get("parameters") or {}
                if name:
                    idx[name] = params
            except Exception:
                continue
        return idx

    def _schema_allowed_keys(self, params_schema: Dict) -> List[str]:
        props = (params_schema or {}).get("properties")
        if isinstance(props, dict):
            return list(props.keys())
        return []

    def _schema_required_keys(self, params_schema: Dict) -> List[str]:
        req = (params_schema or {}).get("required", [])
        return req if isinstance(req, list) else []

    def _schema_props(self, params_schema: Dict) -> Dict[str, Dict]:
        props = (params_schema or {}).get("properties", {})
        return props if isinstance(props, dict) else {}

    def _check_primitive_type(self, value: Any, expected: str) -> bool:
        """
        Minimal type checker for common JSON schema primitive types.
        """
        if expected == "string":
            return isinstance(value, str)
        if expected == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected == "boolean":
            return isinstance(value, bool)
        if expected == "array":
            return isinstance(value, list)
        if expected == "object":
            return isinstance(value, dict)
        # Unknown type: don't fail hard
        return True

    def _validate_args_level1(
        self, params_schema: Dict, args: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        info: Dict[str, Any] = {
            "missing_required": [],
            "type_errors": [],     
            "enum_errors": [],     
        }
        required = self._schema_required_keys(params_schema)
        for k in required:
            if k not in args:
                info["missing_required"].append(k)

        props = self._schema_props(params_schema)

        for k, v in args.items():
            spec = props.get(k, {})
            if not isinstance(spec, dict):
                continue

            enum_vals = spec.get("enum")
            if isinstance(enum_vals, list) and len(enum_vals) > 0:
                if v not in enum_vals:
                    info["enum_errors"].append({"key": k, "allowed": enum_vals[:50], "got": v})

            expected_type = spec.get("type")
            if isinstance(expected_type, str):
                if not self._check_primitive_type(v, expected_type):
                    info["type_errors"].append(
                        {"key": k, "expected": expected_type, "got_type": type(v).__name__}
                    )
            elif isinstance(expected_type, list):
                ok_any = any(self._check_primitive_type(v, t) for t in expected_type if isinstance(t, str))
                if not ok_any and len(expected_type) > 0:
                    info["type_errors"].append(
                        {"key": k, "expected": expected_type, "got_type": type(v).__name__}
                    )

        ok = (
            len(info["missing_required"]) == 0
            and len(info["type_errors"]) == 0
            and len(info["enum_errors"]) == 0
        )
        return ok, info

    def schema_gate_tool_calls(
        self,
        tool_calls: List[Dict[str, Any]],
        schema_index: Optional[Dict[str, Dict]] = None,
        strict_missing_required: bool = True,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if schema_index is None:
            schema_index = getattr(self, "_tool_schema_index", None) or self._build_tool_schema_index()
            self._tool_schema_index = schema_index

        accepted = []
        rejected = []

        for tc in tool_calls:
            name = (tc.get("name") or "").strip()
            args = tc.get("arguments", {})

            if not name:
                tc2 = dict(tc)
                tc2["gate_error"] = {"reason": "missing_tool_name"}
                rejected.append(tc2)
                continue
            if not isinstance(args, dict):
                tc2 = dict(tc)
                tc2["gate_error"] = {"reason": "arguments_not_dict", "got_type": type(args).__name__}
                rejected.append(tc2)
                continue

            params_schema = schema_index.get(name)
            if not isinstance(params_schema, dict) or len(params_schema) == 0:
                accepted.append({"name": name, "arguments": args})
                continue

            allowed_keys = set(self._schema_allowed_keys(params_schema))
            if len(allowed_keys) > 0:
                sanitized = {k: v for k, v in args.items() if k in allowed_keys}
                dropped = [k for k in args.keys() if k not in allowed_keys]
            else:
                sanitized = args
                dropped = []

            ok, info = self._validate_args_level1(params_schema, sanitized)

            if ok:
                accepted.append({"name": name, "arguments": sanitized})
                if dropped and hasattr(self, "_trace_event"):
                    self._trace_event("schema_gate_drop_unknown_keys", tool_name=name, dropped_keys=dropped)
            else:
                tc2 = {"name": name, "arguments": sanitized}
                tc2["gate_error"] = info
                tc2["gate_error"]["dropped_unknown_keys"] = dropped
                if strict_missing_required:
                    rejected.append(tc2)
                else:
                    accepted.append(tc2)

        return accepted, rejected


    def _deduplicate_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        result = []
        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("arguments", {})
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if key not in seen:
                seen.add(key)
                result.append(tc)
            else:
                if hasattr(self, "_trace_event"):
                    self._trace_event("duplicate_tool_call_filtered", tool_name=name, arguments=args)
        return result

    def _get_tool_spec(self, tool_name: str) -> Optional[Dict[str, Any]]:
        funcs = getattr(self.io_func, "functions", []) or []
        for f in funcs:
            if f.get("name") == tool_name:
                return f
        return None

    def _get_finish_spec(self) -> Optional[Dict[str, Any]]:
        return self._get_tool_spec("Finish")

    def _summarize_schema(self, params_schema: Dict[str, Any], max_keys: int = 30) -> str:
        if not isinstance(params_schema, dict) or not params_schema:
            return "Schema: (not available)"

        props = params_schema.get("properties", {})
        req = params_schema.get("required", [])
        if not isinstance(props, dict):
            props = {}
        if not isinstance(req, list):
            req = []

        keys = list(props.keys())[:max_keys]
        parts = []
        parts.append(f"Required keys: {req}")
        parts.append("Key specs:")
        for k in keys:
            spec = props.get(k, {})
            if not isinstance(spec, dict):
                parts.append(f"- {k}: (unknown)")
                continue
            t = spec.get("type", None)
            enum = spec.get("enum", None)
            line = f"- {k}: type={t}"
            if isinstance(enum, list) and len(enum) > 0:
                line += f", enum={enum[:10]}"
            parts.append(line)
        if len(props) > max_keys:
            parts.append(f"... ({len(props) - max_keys} more keys truncated)")
        return "\n".join(parts)
    def _extract_error_text(self, observation: Any, status: int) -> str:
        if status == 0:
            return ""

        def _parse_nested_error(obj: dict) -> str:
            """提取嵌套的错误信息"""
            parts = []
            
            # 顶层 error
            top_err = obj.get("error") or obj.get("message") or ""
            if top_err:
                parts.append(str(top_err))
            
            # 检查 response 字段（可能是字符串形式的 dict）
            resp = obj.get("response", "")
            if isinstance(resp, str) and resp:
                # 尝试解析 response 里的嵌套错误
                try:
                    # ToolBench 有时返回 "{'error': '...'}" 这种 Python dict 字符串
                    import ast
                    nested = ast.literal_eval(resp)
                    if isinstance(nested, dict):
                        nested_err = nested.get("error") or nested.get("message") or ""
                        if nested_err:
                            parts.append(str(nested_err))
                except:
                    # 如果解析失败，直接把 response 加进来
                    parts.append(resp)
            elif isinstance(resp, dict):
                nested_err = resp.get("error") or resp.get("message") or ""
                if nested_err:
                    parts.append(str(nested_err))
            
            return " | ".join(parts)[:500] if parts else str(obj)[:500]

        # dict case
        if isinstance(observation, dict):
            return _parse_nested_error(observation)

        # string case: try parse json
        if isinstance(observation, str):
            try:
                obj = json.loads(observation)
                if isinstance(obj, dict):
                    return _parse_nested_error(obj)
            except:
                pass
            return observation[:500]

        return str(observation)[:500]

    def _should_attempt_repair(self, gate_error: Optional[Dict[str, Any]] = None,
                               observation: Any = None, status: int = 0) -> bool:

        if gate_error:
            if gate_error.get("missing_required") or gate_error.get("type_errors") or gate_error.get("enum_errors"):
                return True

        if status != 0:
            err = self._extract_error_text(observation, status).lower()
            patterns = [
                "unexpected keyword argument",
                "missing required",
                "required positional argument",
                "validation error",
                "invalid",
                "typeerror",
                "keyerror",
            ]
            return any(p in err for p in patterns)

        return False

    def repair_tool_call_once(
        self,
        now_node_messages: List[Dict[str, Any]],
        tool_name: str,
        prev_args: Dict[str, Any],
        params_schema: Dict[str, Any],
        gate_error: Optional[Dict[str, Any]] = None,
        tool_error_text: str = "",
        process_id: int = 0,
    ) -> Optional[Dict[str, Any]]:
        schema_summary = self._summarize_schema(params_schema)

        repair_prompt = (
            f"[REPAIR MODE]\n"
            f"You must fix the arguments for tool: {tool_name}\n"
            f"Rules:\n"
            f"- You MUST output exactly ONE tool call.\n"
            f"- The tool name MUST be exactly: {tool_name}\n"
            f"- The arguments MUST be a JSON object.\n"
            f"- Only use keys defined in the schema.\n"
            f"- Do NOT call Finish.\n"
            f"- Do NOT output any plain text.\n\n"
            f"{schema_summary}\n\n"
            f"Previous arguments:\n{json.dumps(prev_args, ensure_ascii=False)}\n\n"
        )

        if gate_error:
            repair_prompt += f"Schema gate errors:\n{json.dumps(gate_error, ensure_ascii=False)}\n\n"
        if tool_error_text:
            repair_prompt += f"Tool execution error:\n{tool_error_text}\n\n"

        repair_prompt += (
            "Now output ONLY in this JSON format:\n"
            '{"tool_calls":[{"name":"' + tool_name + '","arguments":{...}}]}\n'
        )

        temp_messages = deepcopy(now_node_messages)
        temp_messages.append({"role": "user", "content": repair_prompt})

        tool_spec = self._get_tool_spec(tool_name)
        if tool_spec is None:
            return None

        functions_for_repair = [tool_spec]

        self.llm.change_messages(temp_messages)
        new_message, error_code, completion_tokens, prompt_tokens = self.llm.parse_parallel(
            functions_for_repair,
            process_id=process_id,
        )

        self.query_count += 1
        self.completion_tokens += completion_tokens
        self.prompt_tokens += prompt_tokens
        tool_calls = new_message.get("tool_calls") or []
        if not tool_calls or not isinstance(tool_calls, list):
            return None

        tc = tool_calls[0] if len(tool_calls) > 0 else None
        if not isinstance(tc, dict):
            return None

        name = (tc.get("name") or "").strip()
        args = tc.get("arguments", {})
        if name != tool_name:
            return None
        if not isinstance(args, dict):
            return None

        return {"name": tool_name, "arguments": args}


    def _deterministic_fix_args_from_error(self, args: Dict[str, Any], err_text: str) -> Optional[Dict[str, Any]]:
        """
        If error contains: unexpected keyword argument 'xxx'
        => drop that key and retry once.
        """
        if not isinstance(args, dict) or not isinstance(err_text, str):
            return None

        m = re.search(r"unexpected keyword argument '([^']+)'", err_text)
        if not m:
            return None

        bad_key = m.group(1)
        if bad_key not in args:
            return None

        new_args = dict(args)
        new_args.pop(bad_key, None)
        return new_args


    def _build_execution_summary(self, messages: List[Dict]) -> str:
        lines = []
        tool_count = 0
        
        for msg in messages:
            if msg.get("role") == "function":
                content = msg.get("content", {})
                if isinstance(content, dict):
                    name = content.get("name", "unknown")
                    result = content.get("result", "")
                    
                    if isinstance(result, str) and len(result) > 500:
                        result = result[:500] + "..."
                    elif isinstance(result, dict):
                        result = json.dumps(result, ensure_ascii=False)[:500] + "..."
                    
                    tool_count += 1
                    lines.append(f"{tool_count}. Tool: {name}")
                    lines.append(f"   Result: {result}\n")
        
        if not lines:
            return "No tools were executed. You must acknowledge this limitation."
        return "\n".join(lines)
        
    def _detect_hallucination(self, final_answer: str, messages: List[Dict]) -> bool:
        executed_tools = set()
        for msg in messages:
            if msg.get("role") == "function":
                content = msg.get("content", {})
                if isinstance(content, dict):
                    executed_tools.add(content.get("name", "").lower())
        
        all_tools = {f.get("name", "").lower() for f in self.io_func.functions}
        
        answer_lower = final_answer.lower()
        for tool in all_tools - executed_tools - {"finish"}:
            tool_short = tool.split("_for_")[0]  
            if tool_short in answer_lower:
                return True  
        
        return False
    

    def _load_dag_layers(self) -> List[List[str]]:

        if hasattr(self.io_func, "dag_layers"):
            layers = getattr(self.io_func, "dag_layers")
            if not isinstance(layers, list):
                raise ValueError("io_func.dag_layers has to be List[List[str]] format")
            return layers
        elif hasattr(self.io_func, "dag_plan"):
            layers = getattr(self.io_func, "dag_plan")
            return layers
        else:
            raise ValueError(
                    "DAG_executor_qwen:  Didn't find io_func  dag_layers dag_plan.\n"
        )


    def send_agent_chain_end(self, depth, agent_block_ids, chain_block_ids):
        for i in range(len(self.callbacks)):
            callback = self.callbacks[i]
            callback.on_chain_end(depth=depth, block_id=chain_block_ids[i])
            if i < len(agent_block_ids):
                callback.on_agent_end(depth=depth, block_id=agent_block_ids[i])

    def to_json(self, answer: bool = False, process: bool = True):
        if process:
            json_obj = {
                "win": self.status == 1,
                "tree": self.tree.to_json_recursive(),
                "forward_args": self.forward_args,
                "compare_candidates": [],
            }
            for node in self.terminal_node:
                if node.pruned is False:
                    json_obj["compare_candidates"].append(
                        node.get_chain_result_from_this_node(use_messages=False)
                    )
        else:
            json_obj = {}

        if answer:
            json_obj["answer_generation"] = {
                "valid_data": False,
                "query_count": self.query_count,
                "completion_tokens": self.completion_tokens,
                "prompt_tokens": self.prompt_tokens,
                "cost_time": self.cost_time,
                "final_answer": "",
                "finish_type": "give_answer",
                "function": self.io_func.functions,
                "chain": [],
            }

            for node in self.terminal_node:
                if node.pruned is False:
                    json_obj["answer_generation"]["valid_data"] = True
                    json_obj["answer_generation"]["finish_type"] = "give_answer"
                    json_obj["answer_generation"]["final_answer"] = node.description
                    json_obj["answer_generation"]["train_messages"] = (
                        node.get_train_messages_from_this_node()
                    )
                    break

            if json_obj["answer_generation"]["valid_data"] is False:
                if len(self.give_up_node) > 0:
                    random_pos = random.randint(0, len(self.give_up_node) - 1)
                    choose_give_up_node = self.give_up_node[random_pos]
                    json_obj["answer_generation"]["valid_data"] = True
                    json_obj["answer_generation"]["finish_type"] = "give_up"
                    json_obj["answer_generation"]["final_answer"] = choose_give_up_node.description
                    json_obj["answer_generation"]["train_messages"] = (
                        choose_give_up_node.get_train_messages_from_this_node()
                    )
        return json_obj


    def start(
        self,
        single_chain_max_step: int,
        tree_beam_size: int,
        max_query_count: int,
        answer: int = 1,
        with_filter: bool = True,
        backbone_model: Optional[str] = None,
    ):
        self.forward_args = locals()
        if "self" in self.forward_args:
            self.forward_args.pop("self")

        self.tree = my_tree()
        self.tree.root.node_type = "Action Input"
        self.tree.root.io_state = deepcopy(self.io_func)

        system = FORMAT_INSTRUCTIONS_SYSTEM_FUNCTION.replace(
            "{task_description}", self.io_func.task_description
        )
        self.tree.root.messages.append({"role": "system", "content": system})

        user = FORMAT_INSTRUCTIONS_USER_FUNCTION.replace(
            "{input_description}", self.io_func.input_description
        )
        self.tree.root.messages.append({"role": "user", "content": user})   

        self.dag_layers = self._load_dag_layers()

        print("\n" + "=" * 50)
        print(f"[Task] Query: {self.io_func.input_description[:200]}...")  

        all_tools = [f.get("name") for f in self.io_func.functions if f.get("name")]
        print(f"[Available Tools] Total: {len(all_tools)}")
        for t in all_tools:
            print(f"  - {t}")

        print("\n" + "=" * 50)
        print(f"[DAG Plan] Total layers: {len(self.dag_layers)}")
        for i, layer_tools in enumerate(self.dag_layers):
            print(f"  Layer {i+1}: {layer_tools}")
        print("=" * 50 + "\n")

        start_time = time.time()
        self._run_dag(self.tree.root, max_query_count, single_chain_max_step)
        end_time = time.time()
        self.cost_time = end_time - start_time

        if self.process_id == 0:
            print(self._repair_report_str())


        return self.status

    def _build_layer_user_prompt(
        self,
        layer_index: int,
        total_layers: int,
        tool_names: List[str],
    ) -> str:

        step_id = layer_index + 1
        allowed_tools_str = ", ".join(tool_names)
        prompt = (
            f"[DAG Step {step_id}/{total_layers}]\n"
            f"Allowed tools this step: {allowed_tools_str}\n"
            f"Rules:\n"
            f"- If a tool requires an ID (e.g., title_id, peopleid), you MUST first call a search tool to find the correct ID.\n"
            f"- Do NOT hallucinate or make up IDs. Only use IDs returned from previous tool calls.\n"
            f"- If no search tool is available in this step and you don't have a valid ID, skip that tool.\n\n"
            f"You MUST respond in this exact format:\n"
            f"Action: <tool_name>\n"
            f"Action Input: <JSON arguments>\n\n"
            f"Example:\n"
            f"Action: search_tool\n"
            f'Action Input: {{"query": "example"}}\n'
        )

        return prompt


    def _extract_final_answer_from_finish(
        self,
        function_name: str,
        function_input: Dict,
        observation: Union[str, Dict, Tuple],
    ) -> str:
        if isinstance(observation, dict):
            if "final_answer" in observation:
                return str(observation["final_answer"])
            if "answer" in observation:
                return str(observation["answer"])
        if isinstance(function_input, dict):
            if "final_answer" in function_input:
                return str(function_input["final_answer"])
            if "answer" in function_input:
                return str(function_input["answer"])
        return str(observation)


    def _debug_dump_finish(self, tag: str, messages, new_message, finish_spec):
        if self.process_id != 0:
            return

        print("\n" + "="*90)
        print(f"[FINISH DEBUG] tag={tag}")
        print(f"[FINISH DEBUG] last_user_prompt_tail:\n{messages[-1]['content'][-600:]}")
        print(f"[FINISH DEBUG] finish_spec.name={finish_spec.get('name')}")
        print(f"[FINISH DEBUG] new_message.keys={list(new_message.keys())}")
        print(f"[FINISH DEBUG] new_message.role={new_message.get('role')}")
        print(f"[FINISH DEBUG] new_message._robust_mode={new_message.get('_robust_mode')}")
        c = new_message.get("content")
        print(f"[FINISH DEBUG] new_message.content_head={(c[:400] if isinstance(c,str) else str(c)[:400])}")
        print(f"[FINISH DEBUG] parsed tool_calls={new_message.get('tool_calls')}")
        print("="*90 + "\n")


    def _run_dag(
        self,
        root_node: "tree_node",
        max_query_count: int,
        single_chain_max_step: int,
    ):

        now_node = root_node

        available_tools = {f.get("name") for f in self.io_func.functions if f.get("name")}
        available_tools.discard("Finish")  
                
        cleaned_layers = []
        for layer_idx, tool_names in enumerate(self.dag_layers):
            valid_tools = [t for t in tool_names if t in available_tools]
            invalid_tools = [t for t in tool_names if t not in available_tools and t != "Finish"]
            
            if invalid_tools and self.process_id == 0:
                print(f"[WARNING] Layer {layer_idx+1}: dropping invalid tools: {invalid_tools}")
            
            if valid_tools:  
                cleaned_layers.append(valid_tools)
        if not cleaned_layers:
            print("[WARNING] DAG Plan has no valid tools, going directly to Finish")
            self._run_finish_step(now_node, max_query_count)
            return
        self.dag_layers = cleaned_layers
      
        non_empty_layers = [tools for tools in self.dag_layers if tools]
        if not non_empty_layers:
            self._run_finish_step(now_node, max_query_count)
            return
        
        self.dag_layers = non_empty_layers
        total_layers = len(self.dag_layers)   

        for layer_idx, tool_names in enumerate(non_empty_layers):
            if self.query_count >= max_query_count:
                print(f"[WARNING] query_count ({self.query_count}) >= max_query_count ({max_query_count}), breaking loop")
                break  
            if now_node.get_depth() >= single_chain_max_step:
                print(f"[WARNING] depth ({now_node.get_depth()}) >= single_chain_max_step ({single_chain_max_step}), breaking loop")
                break  

            step_user_message = self._build_layer_user_prompt(
                layer_index=layer_idx,
                total_layers=len(self.dag_layers),
                tool_names=tool_names,
            )
            now_node.messages.append({"role": "user", "content": step_user_message})



            now_depth = now_node.get_depth() // 3  
            chain_block_ids = [
                callback.on_chain_start(depth=now_depth, inputs=now_node.messages)
                for callback in self.callbacks
            ]
            agent_block_ids = []

            self.llm.change_messages(now_node.messages)
            [callback.on_llm_start(depth=now_depth, messages=now_node.messages)
             for callback in self.callbacks]

            if self.process_id == 0 and layer_idx == 0: 
                print("\n" + "=" * 60)
                print("[DEBUG] === Messages sent to LLM ===")
                for i, msg in enumerate(now_node.messages):
                    role = msg.get("role", "unknown")
                    content = msg.get("content", "")
                    if isinstance(content, dict):
                        content = json.dumps(content, ensure_ascii=False)
                    print(f"  [{i}] {role}: {content[:500]}...")
                
                print("\n[DEBUG] === Functions (tool schemas) sent to LLM ===")
                for f in self.io_func.functions:
                    print(f"  - {f.get('name')}")
                    print(f"    description: {f.get('description', 'N/A')[:200]}...")  
                    params = f.get('parameters', {})
                    props = params.get('properties', {})
                    required = params.get('required', [])
                    print(f"    required: {required}")
                    print(f"    properties: {list(props.keys())}")
                print("=" * 60 + "\n")


            layer_functions = [
                f for f in self.io_func.functions 
                if f.get("name") in tool_names
            ]
            new_message, error_code, completion_tokens, prompt_tokens = self.llm.parse_parallel(
                layer_functions,  
                process_id=self.process_id,
            )

            #print("DEBUG new_message keys:", new_message.keys())
            #print("DEBUG tool_calls:", new_message.get("tool_calls"))
            #print("DEBUG content head:", (new_message.get("content") or "")[:300])
            #print("=== DEBUG new_message ===")
            #print(json.dumps(new_message, indent=2, ensure_ascii=False))


            self._trace_event(
                "llm_response",
                layer_idx=layer_idx,
                allowed_tools=list(tool_names),
                error_code=error_code,
                completion_tokens=completion_tokens,
                prompt_tokens=prompt_tokens,
                llm_role=new_message.get("role"),
                llm_content_head=(new_message.get("content") or "")[:200],
                llm_tool_calls=new_message.get("tool_calls", []),
                robust_mode=new_message.get("_robust_mode", None),
            )

            [callback.on_llm_end(depth=now_depth, response=new_message)
             for callback in self.callbacks]

            self.query_count += 1
            self.completion_tokens += completion_tokens
            self.prompt_tokens += prompt_tokens

            if self.query_count >= max_query_count:
                print(f"[WARNING] query_count ({self.query_count}) >= max_query_count ({max_query_count}) after LLM call, breaking loop")
                break  
            
            assert new_message["role"] == "assistant"
            if "content" in new_message and new_message["content"] is not None:
                thought_node = tree_node()
                thought_node.node_type = "Thought"
                thought_node.description = new_message["content"]

                child_io_state = deepcopy(now_node.io_state)
                child_io_state.retriever = None

                thought_node.io_state = child_io_state
                thought_node.is_terminal = child_io_state.check_success() != 0
                thought_node.messages = deepcopy(now_node.messages)
                thought_node.father = now_node
                now_node.children.append(thought_node)
                thought_node.print(self.process_id)
                now_node = thought_node

                if error_code != 0:
                    now_node.observation_code = error_code
                    now_node.pruned = True

            new_message_copy = new_message.copy()
            filtered_tool_calls: List[Dict[str, Dict]] = []

            if "tool_calls" in new_message and new_message["tool_calls"]:
                tool_calls = new_message["tool_calls"]
                allowed_set = set(tool_names)

                new_tool_calls = []
                for tool_call in tool_calls:
                    name = tool_call.get("name")
                    if not name:
                        continue

                    if "Finish" in name:
                        continue
                                            
                    if name not in allowed_set:
                        continue


                    args = tool_call.get("arguments", {})
                    new_tool_calls.append({"name": name, "arguments": args})
                    filtered_tool_calls.append({"name": name, "arguments": args})

                new_message_copy["content"] = new_message_copy.get("content") or ""

            now_node.messages.append(new_message_copy)


            self._trace_event(
                "tool_calls_filtered",
                layer_idx=layer_idx,
                allowed_tools=list(tool_names),
                raw_tool_calls=new_message.get("tool_calls", []),
                filtered_tool_calls=filtered_tool_calls,
            )

        
            if filtered_tool_calls:
                filtered_tool_calls = self._deduplicate_tool_calls(filtered_tool_calls)
                accepted_calls, rejected_calls = self.schema_gate_tool_calls(filtered_tool_calls)

                self._bump("schema_gate_rejected", len(rejected_calls))

                if hasattr(self, "_trace_event"):
                    self._trace_event(
                        "schema_gate_result",
                        layer_idx=layer_idx,
                        accepted=accepted_calls,
                        rejected=rejected_calls,
                    )
                schema_index = getattr(self, "_tool_schema_index", None) or self._build_tool_schema_index()
                self._tool_schema_index = schema_index

                repaired_calls: List[Dict[str, Any]] = []
                for rc in rejected_calls:
                    tool_name = rc["name"]
                    prev_args = rc.get("arguments", {})
                    gate_error = rc.get("gate_error", {})

                    params_schema = schema_index.get(tool_name, {})
                    if not self._should_attempt_repair(gate_error=gate_error):
                        continue

                    self._bump("schema_repair_attempt", 1)
                    self._bump("llm_repair_calls_total", 1)

                    repaired = self.repair_tool_call_once(
                        now_node_messages=now_node.messages,
                        tool_name=tool_name,
                        prev_args=prev_args,
                        params_schema=params_schema,
                        gate_error=gate_error,
                        tool_error_text="",
                        process_id=self.process_id,
                    )
                    if hasattr(self, "_trace_event"):
                        self._trace_event(
                            "repair_attempt",
                            layer_idx=layer_idx,
                            tool_name=tool_name,
                            gate_error=gate_error,
                            prev_args=prev_args,
                            repaired=repaired,
                        )
                    if repaired is None:
                        self._bump("schema_repair_failed", 1)
                        continue
                    rep_ok, rep_rej = self.schema_gate_tool_calls([repaired])
                    if rep_ok:
                        repaired_calls.extend(rep_ok)
                        self._bump("schema_repair_success", 1)
                    else:
                        if hasattr(self, "_trace_event"):
                            self._bump("schema_repair_failed", 1)
                            self._trace_event("repair_rejected_by_gate", layer_idx=layer_idx, tool_name=tool_name, rejected=rep_rej)

                calls_to_execute = accepted_calls + repaired_calls
                parallel_results = parallel_call_apis(now_node.io_state, calls_to_execute)                
                for (obs_tuple, function_name, function_input) in parallel_results:
                    observation, status, _ = obs_tuple

                    if status not in (0, 3):
                        self._bump("tool_exec_error", 1)
                    obs_preview = observation
                    try:
                        obs_preview = json.dumps(observation, ensure_ascii=False) if isinstance(observation, (dict, list)) else str(observation)
                    except Exception:
                        obs_preview = str(observation)

                    self._trace_event(
                        "tool_executed",
                        layer_idx=layer_idx,
                        tool_name=function_name,
                        tool_input=function_input,
                        status=status,
                        observation_head=obs_preview[:500],
                    )
                    agent_block_ids = [
                        callback.on_agent_action(
                            depth=now_depth,
                            action=function_name,
                            action_input=function_input,
                        )
                        for callback in self.callbacks
                    ]

                    action_node = tree_node()
                    action_node.node_type = "Action"
                    action_node.description = function_name

                    child_io_state = deepcopy(now_node.io_state)
                    child_io_state.retriever = None

                    action_node.io_state = child_io_state
                    action_node.is_terminal = child_io_state.check_success() != 0
                    action_node.messages = deepcopy(now_node.messages)
                    action_node.father = now_node
                    now_node.children.append(action_node)
                    action_node.print(self.process_id)
                    now_node = action_node

                    action_input_node = tree_node()
                    action_input_node.node_type = "Action Input"
                    action_input_node.description = function_input

                    child_io_state = deepcopy(now_node.io_state)
                    child_io_state.retriever = None
                    [
                        callback.on_tool_start(
                            depth=now_depth,
                            tool_name=now_node.description,
                            tool_input=function_input,
                        )
                        for callback in self.callbacks
                    ]

                    action_input_node.observation = observation
                    action_input_node.observation_code = status

                    action_input_node.io_state = child_io_state
                    action_input_node.is_terminal = child_io_state.check_success() != 0
                    action_input_node.messages = deepcopy(now_node.messages)
                    action_input_node.father = now_node
                    now_node.children.append(action_input_node)
                    action_input_node.print(self.process_id)
                    now_node = action_input_node
                    [
                        callback.on_tool_end(
                            depth=now_depth, output=observation, status=status
                        )
                        for callback in self.callbacks
                    ]
                     
                    did_repair_retry = False
                    if self.enable_repair_on_error and status != 0 and getattr(self, "repair_budget", 0) > 0:
                        err_text = self._extract_error_text(observation, status)

                        det_args = self._deterministic_fix_args_from_error(function_input, err_text)
                        if det_args is not None and self.repair_budget > 0:
                            self._bump("deterministic_retry_attempt", 1)
                            self.repair_budget -= 1

                            retry_results = parallel_call_apis(
                                now_node.io_state,
                                [{"name": function_name, "arguments": det_args}]
                            )
                            (retry_obs_tuple, _, _) = retry_results[0]
                            retry_observation, retry_status, _ = retry_obs_tuple
                            if retry_status == 0:
                                self._bump("deterministic_retry_success", 1)
                            
                            if self.process_id == 0:
                                print(f"[DET_REPAIR] {function_name}")
                                print(f"  before: {function_input}")
                                print(f"  after:  {det_args}")
                                print(f"  status: {retry_status}")
                                print(f"  Observation: {retry_observation[:500] if len(retry_observation) > 500 else retry_observation}")
                            
                            if hasattr(self, "_trace_event"):
                                self._trace_event(
                                    "deterministic_repair_retry",
                                    layer_idx=layer_idx,
                                    tool_name=function_name,
                                    before=function_input,
                                    after=det_args,
                                    tool_error_text=err_text,
                                    retry_status=retry_status,
                                )
                            observation = retry_observation
                            status = retry_status
                            function_input = det_args
                            did_repair_retry = True
                            err_text = self._extract_error_text(observation, status)
                        if status != 0 and self.repair_budget > 0 and self._should_attempt_repair(observation=observation, status=status):
                            self.repair_budget -= 1

                            schema_index = getattr(self, "_tool_schema_index", None) or self._build_tool_schema_index()
                            self._tool_schema_index = schema_index
                            params_schema = schema_index.get(function_name, {})

                            self._bump("llm_repair_on_error_attempt", 1)
                            self._bump("llm_repair_calls_total", 1)

                            repaired = self.repair_tool_call_once(
                                now_node_messages=now_node.messages,
                                tool_name=function_name,
                                prev_args=function_input,
                                params_schema=params_schema,
                                gate_error=None,
                                tool_error_text=err_text,
                                process_id=self.process_id,
                            )


                            if hasattr(self, "_trace_event"):
                                self._trace_event(
                                    "repair_on_error_attempt",
                                    layer_idx=layer_idx,
                                    tool_name=function_name,
                                    prev_args=function_input,
                                    tool_error_text=err_text,
                                    repaired=repaired,
                                )

                            if repaired is not None:
                                ok_calls, rej_calls = self.schema_gate_tool_calls([repaired])
                                if ok_calls:
                                    retry_results = parallel_call_apis(now_node.io_state, ok_calls)
                                    (retry_obs_tuple, retry_name, retry_args) = retry_results[0]
                                    retry_observation, retry_status, _ = retry_obs_tuple
                                    
                                    if retry_status == 0:
                                        self._bump("llm_repair_on_error_success", 1)
                                    
                                    if self.process_id == 0:
                                        print(f"[LLM_REPAIR] {function_name}")
                                        print(f"  before: {function_input}")  
                                        print(f"  after:  {retry_args}")
                                        print(f"  status: {retry_status}")
                                        print(f"  Observation: {retry_observation[:500] if len(retry_observation) > 500 else retry_observation}")
                                    observation = retry_observation
                                    status = retry_status
                                    function_name = retry_name
                                    function_input = retry_args
                                    did_repair_retry = True
                                else:
                                    if hasattr(self, "_trace_event"):
                                        self._trace_event(
                                            "repair_on_error_rejected_by_gate",
                                            layer_idx=layer_idx,
                                            tool_name=function_name,
                                            rejected=rej_calls,
                                        )
                        
                    if did_repair_retry:
                        action_input_node.observation = observation
                        action_input_node.observation_code = status
                        action_input_node.description = function_input

                    if status != 0:
                        if status == 4:
                            now_node.pruned = True
                        elif status == 1:
                            function_name = "invalid_hallucination_function_name"
                        elif status == 3:
                            now_node.is_terminal = True
                            final_answer = self._extract_final_answer_from_finish(
                                function_name=function_name,
                                function_input=function_input,
                                observation=observation,
                            )
                            now_node.description = final_answer
                            
                            self._trace_event(
                                "finish_success",
                                layer_idx=layer_idx,
                                tool_name=function_name,
                                tool_input=function_input,
                                final_answer_head=str(final_answer)[:500],
                            )
                      
                            self.status = 1
                            self.terminal_node.append(now_node)
                            self.send_agent_chain_end(now_depth, agent_block_ids, chain_block_ids)
                            return
                    now_node.messages.append(
                        {
                            "role": "function",
                            "name": function_name,
                            "content": {
                                "name": function_name,
                                "arguments": function_input,
                                "result": observation,
                            },
                        }
                    )
            self.send_agent_chain_end(now_depth, agent_block_ids, chain_block_ids)

        if self.status != 1:
            print(f"[DAG_executor] run finish step (query_count={self.query_count}, max={max_query_count})")
            self._run_finish_step(now_node, max_query_count)

    def _run_finish_step(self, now_node: "tree_node", max_query_count: int):

        if self.query_count >= max_query_count:
            return

        finish_spec = self._get_finish_spec()
        if finish_spec is None:
            return

        executed_summary = self._build_execution_summary(now_node.messages)        
        finish_user_prompt = (
            "[FINAL STEP]\n"
            "All tool executions are complete.\n\n"
            "=== EXECUTION SUMMARY ===\n"
            f"{executed_summary}\n"
            "=========================\n\n"
            "You MUST call the tool 'Finish' exactly once.\n"
            "Rules:\n"
            "- Do NOT call any other tool.\n"
            "- Output exactly TWO lines in the following format.\n"
            "- Action must be exactly: Finish\n"
            "- Action Input must be a JSON object with keys: return_type, final_answer\n"
            "- final_answer MUST be grounded ONLY in EXECUTION SUMMARY; if missing, say the limitation.\n\n"
            "FORMAT (exactly two lines):\n"
            "Action: Finish\n"
            "Action Input: {\"return_type\":\"give_answer\",\"final_answer\":\"...\"}\n"
        )

        now_node.messages.append({"role": "user", "content": finish_user_prompt})
        now_depth = now_node.get_depth() // 3
        chain_block_ids = [
            callback.on_chain_start(depth=now_depth, inputs=now_node.messages)
            for callback in self.callbacks
        ]
        agent_block_ids = []

        self.llm.change_messages(now_node.messages)
        [callback.on_llm_start(depth=now_depth, messages=now_node.messages)
         for callback in self.callbacks]

        sent_messages = deepcopy(now_node.messages)   
        new_message, error_code, completion_tokens, prompt_tokens = self.llm.parse_parallel(
            [finish_spec],
            process_id=self.process_id,
        )

        [callback.on_llm_end(depth=now_depth, response=new_message)
         for callback in self.callbacks]

        self.query_count += 1
        self.completion_tokens += completion_tokens
        self.prompt_tokens += prompt_tokens
        if "content" in new_message and new_message["content"] is not None:
            thought_node = tree_node()
            thought_node.node_type = "Thought"
            thought_node.description = new_message["content"]
            child_io_state = deepcopy(now_node.io_state)
            child_io_state.retriever = None

            thought_node.io_state = child_io_state
            thought_node.is_terminal = child_io_state.check_success() != 0
            thought_node.messages = deepcopy(now_node.messages)
            thought_node.father = now_node
            now_node.children.append(thought_node)
            thought_node.print(self.process_id)
            now_node = thought_node

         
        self._debug_dump_finish("first_try", sent_messages, new_message, finish_spec)
        tool_calls = new_message.get("tool_calls") or []


        if not tool_calls:
            self._bump("finish_retry_attempt", 1)
            reminder = (
                "REMINDER:\n"
                "- Output ONLY one JSON object with key `tool_calls`.\n"
                "- tool_calls must contain exactly one item calling Finish.\n"
                "- No other text.\n"
                'Example: {"tool_calls":[{"name":"Finish","arguments":{"return_type":"give_answer","final_answer":"..."}}]}\n'
            )
            temp_messages = deepcopy(now_node.messages)
            temp_messages.append({"role": "user", "content": reminder})

            self.llm.change_messages(temp_messages)
            new_message2, ec2, ct2, pt2 = self.llm.parse_parallel(
                [finish_spec],  
                process_id=self.process_id,
            )
            self._debug_dump_finish("retry", temp_messages, new_message2, finish_spec)

            self.query_count += 1
            self.completion_tokens += ct2
            self.prompt_tokens += pt2
            if new_message2.get("tool_calls"):
                self._bump("finish_retry_success", 1)
                new_message = new_message2
                new_message_copy = new_message.copy()
            else:
                self.send_agent_chain_end(now_depth, agent_block_ids, chain_block_ids)
                return
                         
        new_message_copy = new_message.copy()
        filtered_tool_calls: List[Dict[str, Dict]] = []

        if "tool_calls" in new_message and new_message["tool_calls"]:
            for tool_call in new_message["tool_calls"]:
                name = tool_call.get("name", "")
                if "Finish" in name:
                    name = "Finish"
                else:
                    continue
                args = tool_call.get("arguments", {})
                filtered_tool_calls.append({"name": name, "arguments": args})
            
            new_message_copy["content"] = new_message_copy.get("content") or ""


        now_node.messages.append(new_message_copy)

        if filtered_tool_calls:
            parallel_results = parallel_call_apis(now_node.io_state, filtered_tool_calls)
            for (obs_tuple, function_name, function_input) in parallel_results:
                observation, status, _ = obs_tuple

                agent_block_ids = [
                    callback.on_agent_action(
                        depth=now_depth,
                        action=function_name,
                        action_input=function_input,
                    )
                    for callback in self.callbacks
                ]

                action_node = tree_node()
                action_node.node_type = "Action"
                action_node.description = function_name

                child_io_state = deepcopy(now_node.io_state)
                child_io_state.retriever = None

                action_node.io_state = child_io_state
                action_node.is_terminal = child_io_state.check_success() != 0
                action_node.messages = deepcopy(now_node.messages)
                action_node.father = now_node
                now_node.children.append(action_node)
                action_node.print(self.process_id)
                now_node = action_node

                action_input_node = tree_node()
                action_input_node.node_type = "Action Input"
                action_input_node.description = function_input

                child_io_state = deepcopy(now_node.io_state)
                child_io_state.retriever = None

                [
                    callback.on_tool_start(
                        depth=now_depth,
                        tool_name=now_node.description,
                        tool_input=function_input,
                    )
                    for callback in self.callbacks
                ]

                action_input_node.observation = observation
                action_input_node.observation_code = status

                action_input_node.io_state = child_io_state
                action_input_node.is_terminal = child_io_state.check_success() != 0
                action_input_node.messages = deepcopy(now_node.messages)
                action_input_node.father = now_node
                now_node.children.append(action_input_node)
                action_input_node.print(self.process_id)
                now_node = action_input_node

                [
                    callback.on_tool_end(
                        depth=now_depth,
                        output=observation,
                        status=status,
                    )
                    for callback in self.callbacks
                ]

                if status != 0:
                    if status == 3:
                        now_node.is_terminal = True
                        final_answer = self._extract_final_answer_from_finish(
                            function_name=function_name,
                            function_input=function_input,
                            observation=observation,
                        )
                        now_node.description = final_answer
                        
                        is_hallucination = self._detect_hallucination(final_answer, now_node.messages)
                        
                        self._trace_event(
                            "finish_success_final_step",
                            tool_name=function_name,
                            tool_input=function_input,
                            final_answer_head=str(final_answer)[:500],
                            hallucination_detected=is_hallucination,
                        )
                        
                        if is_hallucination and self.process_id == 0:
                            print(f"[WARNING] Possible hallucination detected in final answer")

                        self.status = 1
                        self.terminal_node.append(now_node)
                now_node.messages.append(
                    {
                        "role": "function",
                        "name": function_name,
                        "content": {
                            "name": function_name,
                            "arguments": function_input,
                            "result": observation,
                        },
                    }
                )
        self.send_agent_chain_end(now_depth, agent_block_ids, chain_block_ids)
