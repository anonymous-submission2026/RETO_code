# utils/tools.py
import json
import argparse
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from collections import defaultdict
from text_encoder import Encoder
import os
import re

from dag_model import ToolPlanningModel
from pathlib import Path
import json
import ast
from pathlib import Path
from typing import Dict, Set, Tuple, List
from collections import defaultdict
from typing import List, Tuple, Set, Optional
from typing import Dict, List


def load_tool_docs_from_dta_json(
    json_path: Path,
) -> Tuple[Dict[str, str], Dict[str, Set[str]]]:
    tool_docs: Dict[str, str] = {}
    query_tools: Dict[str, Set[str]] = {}

    json_path = Path(json_path)
    text = json_path.read_text(encoding="utf-8").strip()

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = [data]
    except json.JSONDecodeError:
        data = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    MARKER = "Specifically, you have access to the following APIs:"

    for rec in data:
        qid = rec.get("id", "")
        conversations: List[dict] = rec.get("conversations", [])

        system_msg = ""
        for c in conversations:
            if c.get("from") == "system":
                system_msg = c.get("value") or ""
                break
        if not system_msg:
            continue

        if MARKER not in system_msg:
            continue

        apis_str = system_msg.split(MARKER, 1)[1].strip()

        try:
            apis = ast.literal_eval(apis_str)
        except Exception:
            last_bracket = apis_str.rfind("]")
            if last_bracket == -1:
                continue
            try:
                apis = ast.literal_eval(apis_str[: last_bracket + 1])
            except Exception:
                continue

        allowed: Set[str] = set()

        for api in apis:
            name = api.get("name")
            if not name or name == "Finish":
                continue

            desc = api.get("description", "")
            params = api.get("parameters", {})

            doc_str = (
                f"{name}\n"
                f"Description: {desc}\n"
                f"Parameters: {json.dumps(params, ensure_ascii=False)}"
            )

            if name in tool_docs:
                if doc_str not in tool_docs[name]:
                    tool_docs[name] += "\n\n---\n" + doc_str
            else:
                tool_docs[name] = doc_str

            allowed.add(name)

        if allowed:
            query_tools[qid] = allowed

    return tool_docs, query_tools

def parse_jsonl_dataset(jsonl_path: Path):
    samples_info = []
    tools_set = set()

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            query_text = (
                rec.get("task")
                or rec.get("instruction")
                or rec.get("query")
                or rec.get("id")
                or ""
            )
            layers = rec.get("layers", [])
            tool_names = []
            labels = []

            for li, layer in enumerate(layers):
                for call in layer:
                    tool_name = call.get("tool", "")
                    if not tool_name or tool_name == "Finish":
                        continue
                    args_content = call.get("args", {})
                    if args_content:
                        full_tool_str = json.dumps(
                            {"tool": tool_name, "args": args_content},
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    else:
                        full_tool_str = tool_name

                    tool_names.append(full_tool_str)
                    labels.append(li)
                    tools_set.add(full_tool_str)

            if tool_names:
                samples_info.append((query_text, tool_names, labels))

    return samples_info, tools_set

def build_samples_from_layers_jsonl(layers_path, tool_docs,query_tools_map=None, drop_finish=True):
    samples_info = []
    tools_set = set()

    with open(layers_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            query_text = (
                rec.get("task")
                or rec.get("instruction")
                or rec.get("query")
                or rec.get("id")
                or ""
            )

            layers = rec.get("layers", [])
            tool_names = []
            labels = []

            first_layer_for_tool = {}

            for li, layer in enumerate(layers):
                for call in layer:
                    tool_name = call.get("tool", "")
                    if not tool_name:
                        continue
                    if drop_finish and tool_name == "Finish":
                        continue

                    if tool_name not in tool_docs:
                        continue

                    if tool_name in first_layer_for_tool:
                        continue
                    first_layer_for_tool[tool_name] = li

            if not first_layer_for_tool:
                continue

            for tool_name in sorted(first_layer_for_tool.keys()):
                tool_names.append(tool_name)
                labels.append(first_layer_for_tool[tool_name])
                tools_set.add(tool_name)

            samples_info.append((query_text, tool_names, labels))

    return samples_info, tools_set


def build_layers_id_map_history(layers_path: Path, tool_docs: Dict, drop_finish: bool = True) -> Dict[int, Tuple[str, List[str], List[int]]]:
    result: Dict[int, Tuple[str, List[str], List[int]]] = {}

    with open(layers_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            
            query_id = rec.get("id")
            if query_id is None:
                continue
            
            raw_query = rec.get("task", "")
            layers_data = rec.get("layers", [])

            tool_names = []
            layer_indices = []

            for layer_idx, layer in enumerate(layers_data):
                for tool_name in layer:
                    if drop_finish and tool_name.lower() == "finish":
                        continue
                    norm_name = change_name(standardize(tool_name))
                    if norm_name not in tool_docs:
                        continue
                    tool_names.append(norm_name)
                    layer_indices.append(layer_idx)

            if tool_names:
                result[query_id] = (raw_query, tool_names, layer_indices)

    print(f"[build_layers_id_map] {layers_path.name}: {len(result)} samples with ground truth")
    return result


def build_dataset(samples_info, query_embs_tensor, tool_to_emb):
    data = []
    for i, (_, tool_names, labels) in enumerate(samples_info):
        q_emb_tensor = query_embs_tensor[i]
        tool_embs_tensor = torch.stack([tool_to_emb[t] for t in tool_names])
        true_layer_tensor = torch.tensor(labels, dtype=torch.float)
        data.append((q_emb_tensor, tool_embs_tensor, true_layer_tensor))
    return data

def load_dag_layers_from_predict(predict_path):
    id2layers = {}
    with open(predict_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            sample_id = idx  

            predicted_layers = obj["predicted_layers"]
            dag_layers = []
            for layer in predicted_layers:
                tools_in_layer = [call["tool"] for call in layer]
                dag_layers.append(tools_in_layer)

            id2layers[sample_id] = dag_layers

    return id2layers

def filter_multi_layer(dataset, min_max_layer=1):
    filtered = []
    for q_emb, tool_embs, labels in dataset:
        if max(labels).item() >= min_max_layer:
            filtered.append((q_emb, tool_embs, labels))
    return filtered


def merge_tool_docs_from_available_json(json_path: Path, tool_docs: Dict[str, str]) -> int:
    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))

    added = 0
    for rec in data:
        for api in rec.get("api_list", []):
            tool_name = api.get("tool_name", "")
            api_name = api.get("api_name", "")
            api_desc = api.get("api_description", "") or api.get("description", "")

            pure_api_name = change_name(standardize(api_name))
            standard_tool_name = standardize(tool_name)
            func_name = f"{pure_api_name}_for_{standard_tool_name}"
            if len(func_name) > 64:
                func_name = func_name[-64:]
            params = {
                "required_parameters": api.get("required_parameters", []),
                "optional_parameters": api.get("optional_parameters", []),
                "method": api.get("method", ""),
            }

            doc_str = (
                f"{func_name}\n"
                f"Description: {api_desc}\n"
                f"Parameters: {json.dumps(params, ensure_ascii=False)}"
            )

            if func_name not in tool_docs:
                tool_docs[func_name] = doc_str
                added += 1
            else:
                pass
    return added

def evaluate_dataset(model, dataset, device, name="test"):
    model.eval()
    full_correct_count = 0
    total_fraction_correct = 0.0

    if len(dataset) == 0:
        print(f"[{name}] dataset is empty。")
        return 0.0, 0.0

    with torch.no_grad():
        for q_emb, tool_embs, true_layers in dataset:
            q_emb = q_emb.to(device)
            tool_embs = tool_embs.to(device)
            true_layers = true_layers.to(device)

            # Forward
            logits = model(q_emb, tool_embs)

            # Predict
            pred_layers = predict_layers_from_logits(logits) # LongTensor

            max_pred_val = model.num_thresholds
            true_layers_clamped = true_layers.long().clamp(max=max_pred_val)

            correct_mask = (pred_layers == true_layers_clamped)

            if correct_mask.all().item():
                full_correct_count += 1

            fraction_correct = correct_mask.float().mean().item()
            total_fraction_correct += fraction_correct

    full_acc = full_correct_count / len(dataset)
    avg_tool_acc = total_fraction_correct / len(dataset)
    print(
        f"[{name}] fully correct = {full_acc:.4f}, avg correction per tool = {avg_tool_acc:.4f}"
    )
    return full_acc, avg_tool_acc


def make_ordinal_targets(labels, num_thresholds, device):
    thresholds = torch.arange(num_thresholds, device=device)
    return (labels.unsqueeze(1) > thresholds).float()

def predict_layers_from_logits(logits):
    probs = torch.sigmoid(logits)
    pred = (probs > 0.5).sum(dim=-1)
    return pred


def save_predictions(model, dataset, samples_info, device, output_path):
    model.eval()
    results = []

    print(f"create prediction result and save to: {output_path}")

    with torch.no_grad():
        for i, (q_emb, tool_embs, _) in enumerate(dataset):
            if i >= len(samples_info):
                break

            query_text, tool_str_list, true_labels = samples_info[i]

            q_emb = q_emb.to(device)
            tool_embs = tool_embs.to(device)

            logits = model(q_emb, tool_embs)

            pred_tensor = predict_layers_from_logits(logits)
            max_layer_idx = getattr(model, "max_layers", None)
            if max_layer_idx is not None:
                pred_tensor = pred_tensor.clamp(min=0, max=max_layer_idx - 1)
            else:
                pred_tensor = pred_tensor.clamp(min=0)

            pred_layers = pred_tensor.cpu().tolist()  # list[int]

            # key: layer_index, value: list of tool objects
            layers_dict = defaultdict(list)

            for tool_str, layer_idx in zip(tool_str_list, pred_layers):
                layer_idx = max(0, int(layer_idx))

                try:
                    tool_obj = json.loads(tool_str)
                except Exception:
                    tool_obj = {"tool": tool_str}

                layers_dict[layer_idx].append(tool_obj)

            sorted_indices = sorted(layers_dict.keys())
            if sorted_indices:
                max_layer = sorted_indices[-1]
                predicted_structure = [[] for _ in range(max_layer + 1)]
                for idx in sorted_indices:
                    predicted_structure[idx] = layers_dict[idx]
            else:
                predicted_structure = []

            result_obj = {
                "task": query_text,
                "predicted_layers": predicted_structure,
                "flat_predictions": pred_layers,
                "true_labels": true_labels
            }
            results.append(result_obj)

    with open(output_path, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"Total {len(results)} samples saved.")

def is_multi_layer_sample(sample):
    _, _, labels = sample
    return max(labels) >= 1

def to_float_tensor(x):
    return x.float() if torch.is_tensor(x) else torch.tensor(x, dtype=torch.float)


ROLE_PRI = {
    "ZERO_ARG":       0,
    "LIST":           1,
    "DETAIL_BY_ID":   2,
    "ACTION_OR_CALC": 3,
    "OTHER":          4,
}

def postprocess_layers_for_sample(
    tool_names: List[str],
    base_layers: List[int],
    schema_df
) -> List[int]:
    candidates = []
    for t, L in zip(tool_names, base_layers):
        row = schema_df.loc[t]
        candidates.append({
            "tool":       t,
            "base_layer": int(L),
            "family":     row["family"],
            "schema_role": row["schema_role"],
            "has_id_req": bool(row.get("has_id_like", False)),
        })
    from collections import defaultdict
    fam_groups = defaultdict(list)
    for c in candidates:
        fam_groups[c["family"]].append(c)

    for fam, group in fam_groups.items():
        has_list  = any(g["schema_role"] == "LIST" for g in group)
        has_iddet = any(
            g["schema_role"] in ("DETAIL_BY_ID", "ACTION_OR_CALC") and g["has_id_req"]
            for g in group
        )
        if has_list and has_iddet:
            group.sort(
                key=lambda g: (
                    ROLE_PRI.get(g["schema_role"], 99),
                    g["base_layer"],
                )
            )
        else:
            group.sort(key=lambda g: g["base_layer"])
    merged = [g for group in fam_groups.values() for g in group]
    merged_sorted = sorted(merged, key=lambda g: g["base_layer"])
    tool2layer = {}
    for i, g in enumerate(merged_sorted):
        tool2layer[g["tool"]] = i

    new_layers = [tool2layer[t] for t in tool_names]
    return new_layers

def save_predictions_with_schema(
    model,
    dataset,
    samples_info,
    device,
    output_path,
    schema_df,
):
    model.eval()
    results = []

    print(f"[with_schema] save results and save to: {output_path}")

    with torch.no_grad():
        for i, (q_emb, tool_embs, _) in enumerate(dataset):
            if i >= len(samples_info):
                break

            query_text, tool_str_list, true_labels = samples_info[i]

            q_emb = q_emb.to(device)
            tool_embs = tool_embs.to(device)

            logits = model(q_emb, tool_embs)

            pred_tensor = predict_layers_from_logits(logits)
            max_layer_idx = getattr(model, "max_layers", None)
            if max_layer_idx is not None:
                pred_tensor = pred_tensor.clamp(min=0, max=max_layer_idx - 1)
            else:
                pred_tensor = pred_tensor.clamp(min=0)

            pred_layers = pred_tensor.cpu().tolist()  # list[int]
            tool_names = []
            for tool_str in tool_str_list:
                try:
                    obj = json.loads(tool_str)
                    name = (
                        obj.get("tool")
                        or obj.get("name")
                        or obj.get("function")
                        or tool_str
                    )
                except Exception:
                    name = tool_str
                tool_names.append(name)

            try:
                new_layers = postprocess_layers_for_sample(
                    tool_names=tool_names,
                    base_layers=pred_layers,
                    schema_df=schema_df,
                )
            except KeyError as e:
                print(f"[postprocess warn] tool not in schema: {e}")
                new_layers = pred_layers
            except Exception as e:
                print(f"[postprocess warn] unexpected error: {e}")
                new_layers = pred_layers
            layers_dict = defaultdict(list)

            for tool_str, layer_idx in zip(tool_str_list, new_layers):
                layer_idx = max(0, int(layer_idx))

                try:
                    tool_obj = json.loads(tool_str)
                except Exception:
                    tool_obj = {"tool": tool_str}

                layers_dict[layer_idx].append(tool_obj)

            sorted_indices = sorted(layers_dict.keys())
            if sorted_indices:
                max_layer = sorted_indices[-1]
                predicted_structure = [[] for _ in range(max_layer + 1)]
                for idx in sorted_indices:
                    predicted_structure[idx] = layers_dict[idx]
            else:
                predicted_structure = []

            result_obj = {
                "task": query_text,
                "predicted_layers": predicted_structure,
                "flat_predictions": new_layers,
                "true_labels": true_labels,
            }
            results.append(result_obj)

    with open(output_path, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    print(f"[with_schema] saved, total: {len(results)} .")


def save_predictions_with_available_tools(
    model,
    available_map: Dict[int, Tuple[str, List[str]]],  # query_id -> (raw_query, func_names)
    layers_id_map: Dict[int, Tuple[str, List[str], List[int]]],  # query_id -> (raw_query, tool_names, layer_indices)
    tool_to_emb: Dict[str, torch.Tensor],
    device,
    output_path,
    schema_df=None,
    encoder=None,
):

    model.eval()
    results = []

    print(f"[save_with_available] save to: {output_path}")

    if encoder is None:
        raise ValueError("encoder is required for encoding queries")

    # === sanity check counters ===
    total_available = len(available_map)
    has_ground_truth = 0
    no_ground_truth = 0

    emb_total = 0
    emb_kept = 0

    LOW_KEEP_PRINT_N = 5
    low_keep_printed = 0

    with torch.no_grad():
        for query_id, (raw_query, available_funcs) in available_map.items():
            
            if query_id in layers_id_map:
                _, true_tools, true_layers = layers_id_map[query_id]
                has_gt = True
                has_ground_truth += 1
            else:
                true_tools = []
                true_layers = []
                has_gt = False
                no_ground_truth += 1

            q_emb_np = encoder.encode([raw_query])
            if isinstance(q_emb_np, np.ndarray):
                q_emb = torch.from_numpy(q_emb_np[0]).float()
            elif torch.is_tensor(q_emb_np):
                q_emb = q_emb_np[0].float()
            else:
                q_emb = torch.tensor(q_emb_np[0], dtype=torch.float)
            if not available_funcs:
                results.append({
                    "query_id": query_id,
                    "task": raw_query,
                    "predicted_layers": [],
                    "available_tools": [],
                    "flat_predictions": {},
                    "true_tools": list(true_tools),
                    "true_labels": {t: int(l) for t, l in zip(true_tools, true_layers)} if has_gt else {},
                    "has_ground_truth": has_gt,
                })
                continue

            emb_list = []
            func_list = []

            for fname in available_funcs:
                emb_total += 1
                norm_name = change_name(standardize(fname))
                emb = tool_to_emb.get(norm_name)
                if emb is None:
                    continue
                emb_kept += 1
                emb_list.append(emb)
                func_list.append(norm_name)

            if len(available_funcs) >= 10:
                keep_ratio = len(emb_list) / max(1, len(available_funcs))
                if keep_ratio < 0.3 and low_keep_printed < LOW_KEEP_PRINT_N:
                    print("\n[LOW EMB KEEP RATIO]")
                    print("  query_id:", query_id)
                    print("  query:", repr(raw_query[:120]))
                    print("  has_ground_truth:", has_gt)
                    print("  available_funcs cnt:", len(available_funcs))
                    print("  emb_kept cnt:", len(emb_list))
                    print("  keep_ratio:", f"{keep_ratio:.2%}")
                    low_keep_printed += 1

            if not emb_list:
                results.append({
                    "query_id": query_id,
                    "task": raw_query,
                    "predicted_layers": [],
                    "available_tools": list(available_funcs),
                    "flat_predictions": {},
                    "true_tools": list(true_tools),
                    "true_labels": {t: int(l) for t, l in zip(true_tools, true_layers)} if has_gt else {},
                    "has_ground_truth": has_gt,
                })
                continue

            q_emb = q_emb.to(device)
            tool_embs = torch.stack([e.to(device) for e in emb_list], dim=0)

            logits = model(q_emb, tool_embs)
            pred_tensor = predict_layers_from_logits(logits)
            max_layer_idx = getattr(model, "max_layers", None)
            if max_layer_idx is not None:
                pred_tensor = pred_tensor.clamp(min=0, max=max_layer_idx - 1)
            pred_layers = pred_tensor.cpu().tolist()

            if schema_df is not None:
                try:
                    pred_layers = postprocess_layers_for_sample(
                        tool_names=func_list,
                        base_layers=pred_layers,
                        schema_df=schema_df,
                    )
                except Exception:
                    pass

            layers_dict = defaultdict(list)
            for tool_name, layer_idx in zip(func_list, pred_layers):
                layer_idx = max(0, int(layer_idx))
                layers_dict[layer_idx].append({"tool": tool_name})

            sorted_indices = sorted(layers_dict.keys())
            if sorted_indices:
                max_layer = sorted_indices[-1]
                predicted_structure = [[] for _ in range(max_layer + 1)]
                for li in sorted_indices:
                    predicted_structure[li] = layers_dict[li]
            else:
                predicted_structure = []

            result_obj = {
                "query_id": query_id,
                "task": raw_query,
                "predicted_layers": predicted_structure,
                "available_tools": func_list,
                "flat_predictions": {t: int(p) for t, p in zip(func_list, pred_layers)},
                "true_tools": list(true_tools),
                "true_labels": {t: int(l) for t, l in zip(true_tools, true_layers)} if has_gt else {},
                "has_ground_truth": has_gt,
            }
            results.append(result_obj)

    with open(output_path, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


def standardize(string):
    res = re.compile("[^\\u4e00-\\u9fa5^a-z^A-Z^0-9^_]")
    string = res.sub("_", string)
    string = re.sub(r"(_)\1+","_", string).lower()
    while True:
        if len(string) == 0:
            return string
        if string[0] == "_":
            string = string[1:]
        else:
            break
    while True:
        if len(string) == 0:
            return string
        if string[-1] == "_":
            string = string[:-1]
        else:
            break
    if string[0].isdigit():
        string = "get_" + string
    return string

def change_name(name):
    change_list = ["from", "class", "return", "false", "true", "id", "and"]
    if name in change_list:
        name = "is_" + name
    return name

def build_available_tools_map(json_path: Path) -> Dict[int, Tuple[str, List[str]]]:

    json_path = Path(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))

    result: Dict[int, Tuple[str, List[str]]] = {}

    for rec in data:
        raw_query = rec.get("query", "")
        query_id = rec.get("query_id")  
        
        if query_id is None:
            continue

        api_list = rec.get("api_list", [])
        func_names: List[str] = []

        for api in api_list:
            tool_name = api.get("tool_name", "")
            api_name = api.get("api_name", "")

            pure_api_name = change_name(standardize(api_name))
            standard_tool_name = standardize(tool_name)

            func_name = f"{pure_api_name}_for_{standard_tool_name}"
            if len(func_name) > 64:
                func_name = func_name[-64:]

            func_names.append(func_name)

        if func_names:
            result[query_id] = (raw_query, func_names)

    print(f"[build_available_tools_map] {json_path.name}: raw={len(data)}, kept={len(result)}, lost={len(data)-len(result)}")
    return result

def is_order_consistent(true_layers: List[int], pred_layers: List[int]) -> bool:
    n = len(true_layers)
    for i in range(n):
        for j in range(i + 1, n):
            ti, tj = true_layers[i], true_layers[j]
            pi, pj = pred_layers[i], pred_layers[j]
            if ti < tj and not (pi < pj):
                return False
            if ti > tj and not (pi > pj):
                return False
    return True

            
def evaluate_with_available_tools(
    model,
    available_map: Dict[int, Tuple[str, List[str]]],  # query_id -> (raw_query, func_names)
    layers_id_map: Dict[int, Tuple[str, List[str], List[int]]],  # query_id -> (raw_query, tool_names, layer_indices)
    tool_to_emb: Dict[str, torch.Tensor],
    device,
    name: str,
    encoder,
):

    model.eval()

    num_total = len(available_map)
    num_with_gt = len(layers_id_map)
    used_samples = 0

    strict_sample_correct = 0
    order_sample_correct = 0
    strict_tool_correct = 0
    total_labeled_tools = 0

    with torch.no_grad():
        for query_id, (raw_query, true_tools, true_layers) in layers_id_map.items():
            if query_id not in available_map:
                continue
            _, available_funcs = available_map[query_id]

            if not available_funcs:
                available_funcs = list(true_tools)
            emb_list = []
            func_list = []
            for fname in available_funcs:
                norm_name = change_name(standardize(fname))
                emb = tool_to_emb.get(norm_name)
                if emb is None:
                    continue
                emb_list.append(emb)
                func_list.append(norm_name)

            if not emb_list:
                continue

            q_emb_np = encoder.encode([raw_query])
            if isinstance(q_emb_np, np.ndarray):
                q_emb = torch.from_numpy(q_emb_np[0]).float()
            elif torch.is_tensor(q_emb_np):
                q_emb = q_emb_np[0].float()
            else:
                q_emb = torch.tensor(q_emb_np[0], dtype=torch.float)

            q_emb = q_emb.to(device)
            tool_embs = torch.stack([e.to(device) for e in emb_list], dim=0)

            logits = model(q_emb, tool_embs)
            pred_layers = predict_layers_from_logits(logits).cpu().tolist()

            n = len(func_list)
            aligned_true = [-1] * n
            for tname, layer in zip(true_tools, true_layers):
                if tname in func_list:
                    k = func_list.index(tname)
                    aligned_true[k] = int(layer)

            labeled_idx = [i for i, l in enumerate(aligned_true) if l >= 0]
            if not labeled_idx:
                continue

            used_samples += 1

            t_vec = [aligned_true[i] for i in labeled_idx]
            p_vec = [int(pred_layers[i]) for i in labeled_idx]

            total_labeled_tools += len(t_vec)
            strict_tool_correct += sum(1 for t, p in zip(t_vec, p_vec) if t == p)

            if all(t == p for t, p in zip(t_vec, p_vec)):
                strict_sample_correct += 1

            if is_order_consistent(t_vec, p_vec):
                order_sample_correct += 1

    if used_samples == 0:
        print(f"[{name}] no available-eval, skip。")
        return

    print(f"\n[{name}] available tool test result:")
    print(f"  sample = {used_samples}/{num_with_gt} (总共 {num_total})")
    print(f"  relative tool correctness = {order_sample_correct / used_samples:.4f}")

    if total_labeled_tools > 0:
        print(
            f"  tool correctness rate = "
            f"{strict_tool_correct}/{total_labeled_tools} "
            f"= {strict_tool_correct / total_labeled_tools:.4f}"
        )

def build_layers_id_map(layers_path: Path, tool_docs: Dict, drop_finish: bool = True) -> Dict[int, Tuple[str, List[str], List[int]]]:
    result: Dict[int, Tuple[str, List[str], List[int]]] = {}

    with open(layers_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            
            query_id = rec.get("id")
            if query_id is None:
                continue
            query_id = int(query_id)
            
            raw_query = rec.get("task", "")
            layers_data = rec.get("layers", [])

            tool_names = []
            layer_indices = []

            for layer_idx, layer in enumerate(layers_data):
                for item in layer:
                    if isinstance(item, dict):
                        tool_name = item.get("tool", "")
                    else:
                        tool_name = str(item)
                    
                    if drop_finish and tool_name.lower() == "finish":
                        continue
                    
                    norm_name = change_name(standardize(tool_name))
                    if norm_name not in tool_docs:
                        continue
                    tool_names.append(norm_name)
                    layer_indices.append(layer_idx)

            if tool_names:
                result[query_id] = (raw_query, tool_names, layer_indices)

    print(f"[build_layers_id_map] {layers_path.name}: {len(result)} samples with ground truth")
    return result