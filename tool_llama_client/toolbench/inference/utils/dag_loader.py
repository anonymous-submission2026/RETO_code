# toolbench/inference/utils/dag_loader.py
import os
import json
from typing import Dict, List



def _norm_text(s: str) -> str:
    if s is None:
        return ""
    return " ".join(str(s).lower().strip().split())  

def load_dag_layers_from_predict(predict_path: str) -> Dict[str, List[List[str]]]:
    task2layers: Dict[str, List[List[str]]] = {}

    with open(predict_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"[DAG Loader]  {idx} row JSON parse failed: {e}") from e

            raw_task = obj.get("task", None)
            if raw_task is None:
                raw_task = obj.get("query", None)
            if raw_task is None:
                raise KeyError(f"[DAG Loader]  {idx} row has no 'task' and 'query' ")

            norm_task = _norm_text(raw_task)
            if not norm_task:
                raise ValueError(f"[DAG Loader]  {idx} row task/query is blank: {raw_task!r}")

            if "predicted_layers" not in obj:
                raise KeyError(f"[DAG Loader] {idx} does not have 'predicted_layers' ")

            predicted_layers = obj["predicted_layers"]
            if not isinstance(predicted_layers, list):
                raise TypeError(
                    f"[DAG Loader]  {idx} row predicted_layers needs to be list, current type: {type(predicted_layers)}"
                )

            dag_layers: List[List[str]] = []
            for layer_idx, layer in enumerate(predicted_layers):
                if not isinstance(layer, list):
                    raise TypeError(
                        f"[DAG Loader] {idx} row,  {layer_idx} layer need to be list, current type : {type(layer)}"
                    )
                tools_in_layer: List[str] = []
                for call in layer:
                    if not isinstance(call, dict) or "tool" not in call:
                        raise ValueError(
                            f"[DAG Loader] row {idx} , layer_idx {layer_idx} has invalid call: {call}"
                        )
                    tools_in_layer.append(call["tool"])
                dag_layers.append(tools_in_layer)

            if norm_task in task2layers:
                print(f"[DAG Loader] Warning: repeat task/query: {raw_task[:80]!r}")
            task2layers[norm_task] = dag_layers

    return task2layers

def load_dag_map_for_split(split_name: str) -> Dict[str, List[List[str]]]:

    base_dir = os.path.expanduser("~/tool_invoke/predictions")
    #predict_path = os.path.join(base_dir, f"{split_name}_predictions.jsonl")
    predict_path = os.path.join(base_dir, f"{split_name}_predictions_available.jsonl")

    if not os.path.exists(predict_path):
        raise FileNotFoundError(f"[DAG Loader] can't find the layer file: {predict_path}")

    return load_dag_layers_from_predict(predict_path)


def load_dag_map_old(split_name: str) -> Dict[str, List[List[str]]]:
    return load_dag_map_for_split(split_name)



def build_dag_layers_from_sample(sample: dict) -> List[List[str]]:
    predicted_layers = sample["predicted_layers"]
    available = set(sample["available_tools"])

    dag_layers: List[List[str]] = []
    for layer in predicted_layers:
        # layer: [{"tool": "..."} , {"tool": "..."}]
        tools = [item["tool"] for item in layer if item.get("tool")]
        tools = [t for t in tools if t in available]
        if tools:          
            dag_layers.append(tools)
    return dag_layers


def load_dag_map(split_name: str, dag_file: str = None) -> Dict[int, List[List[str]]]:

    if dag_file:
        pred_path = os.path.expanduser(dag_file)
    elif split_name:
        base_dir = os.path.expanduser("~/tool_invoke/predictions")
        pred_path = os.path.join(base_dir, f"{split_name}_predictions_available.jsonl")
    else:
        raise ValueError("[DAG] 必须提供 split_name 或 dag_file")
    
    #base_dir = os.path.expanduser("~/tool_invoke/predictions")
    #pred_path = os.path.join(base_dir, f"{split_name}_predictions_available.jsonl")

    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"[DAG] 找不到预测文件: {pred_path}")

    dag_map: Dict[int, List[List[str]]] = {}

    with open(pred_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)

            # 用 query_id 作为 key
            query_id = sample.get("query_id")
            if query_id is None:
                print(f"[DAG] warning: 第 {idx} 行没有 'query_id' 字段，跳过")
                continue

            dag_layers = build_dag_layers_from_sample(sample)
            dag_map[query_id] = dag_layers

    print(f"[DAG] loaded {len(dag_map)} samples from {pred_path}")
    return dag_map
