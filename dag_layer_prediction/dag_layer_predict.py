#dag_layer_predict.py

import argparse
import ast
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from dag_model import ToolPlanningModel
from text_encoder import Encoder
from utils.tools import (
    build_available_tools_map,
    evaluate_with_available_tools,
    merge_tool_docs_from_available_json,
    make_ordinal_targets,
    build_dataset,
    load_tool_docs_from_dta_json,
    build_samples_from_layers_jsonl,
    is_multi_layer_sample,
    save_predictions_with_schema,
    save_predictions_with_available_tools,
    to_float_tensor,
    build_layers_id_map,
)

def main():
    parser = argparse.ArgumentParser(
        description="Train a DAG planning model for tool selection and ordering."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ToolBench/ToolBench_IR_bert_based_uncased",
        help="Pre-trained text encoder model name or path",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="DTA_tool.layers.jsonl",
        help="training data path",
    )
    parser.add_argument(
            "--output_dir", type=str, default="./predictions", help="prediction output directory"
        )
    parser.add_argument("--epochs", type=int, default=10, help="training epochs")
    parser.add_argument(
        "--batch_size", type=int, default=64, help="batch size for training"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument(
        "--cache_dir", type=str, default="./cache", help="text encoder cache directory"
    )
    parser.add_argument(
        "--save_model_path", type=str, default="best_model.pth", help="path to save the best model"
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    parser.add_argument(
        "--load_model",
        type=str,
        default=None,
        help="path to load a pre-trained model for evaluation",
    )
    args = parser.parse_args()

    
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except:
        torch.set_deterministic(True)


    encoder = Encoder(model_name=args.model, cache_dir=args.cache_dir)
    sample_vec = encoder.encode("hello world")
    if isinstance(sample_vec, np.ndarray):
        embed_dim = sample_vec.shape[0]
    elif torch.is_tensor(sample_vec):
        embed_dim = sample_vec.shape[0]
    else:
        embed_dim = len(sample_vec)
    print(f"Detected embedding dimension: {embed_dim}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    MAX_LAYERS = 4
    model = ToolPlanningModel(embed_dim=embed_dim, proj_dim=256, nhead=8, num_layers=2, max_layers=MAX_LAYERS)
    model.to(device)

    tool_json_path = Path("DTA-Tool/DTA_tool.json")
    tool_docs, query_tools_map = load_tool_docs_from_dta_json(tool_json_path) 
    data_path = Path(args.data)
    base_dir = data_path.parent
    print(f"Load training data: {data_path}")

    samples_info_main, tools_main = build_samples_from_layers_jsonl(
        layers_path=data_path,
        tool_docs=tool_docs,
        query_tools_map=query_tools_map,
        drop_finish=True,
    )
    if not samples_info_main:
        print("Failed to parse training data. Please check the data.")
        return

    extra_sets = {}  # name -> (samples_info, tools_set)
    
    for prefix in [
        "G1_instruction",
        "G2_instruction",
        "G3_instruction",
        "G1_category",
        "G1_tool",
        "G2_category",
    ]:
        
        p = base_dir / f"{prefix}.layers.from_DFS_parallel.jsonl"
        if p.exists():
            print(f"Observe data set {prefix}: {p}")
            si, ts = build_samples_from_layers_jsonl(
                layers_path=p,
                tool_docs=tool_docs,
                query_tools_map=query_tools_map,
                drop_finish=True,
            )
            extra_sets[prefix] = (si, ts)
        else:
            print(f"Fail to find {p}, skit.")
        

    available_maps = {}
    layers_id_maps = {}  
    for prefix in [
        "G1_instruction",
        "G2_instruction",
        "G3_instruction",
        "G1_category",
        "G1_tool",
        "G2_category",
    ]:
        json_p = base_dir / f"{prefix}.json"
        layers_p = base_dir / f"{prefix}.layers.from_DFS_parallel.jsonl"
        if json_p.exists():
            available_maps[prefix] = build_available_tools_map(json_p)
            print(f"[DEBUG] {prefix}.json -> available_map size: {len(available_maps[prefix])}")
            merge_tool_docs_from_available_json(json_p, tool_docs)
        else:
            print(f"[available_map] failed to find  {json_p}")
        
        if layers_p.exists():
            layers_id_maps[prefix] = build_layers_id_map(layers_p, tool_docs, drop_finish=True)
        else:
            print(f"[layers_id_map] failed to find {layers_p}")


    all_tools_set = set(tools_main)
    for _, (_, tools_s) in extra_sets.items():
        all_tools_set.update(tools_s)

    for split_name, amap in available_maps.items():
        for query_id, (raw_query, funcs) in amap.items():  
            all_tools_set.update(funcs)

    all_tools_list = sorted(all_tools_set)
    
    missing = [n for n in all_tools_list if n not in tool_docs]
    long_missing = [n for n in missing if len(n) > 64]

    import difflib
    for m in missing[:5]:
        close = difflib.get_close_matches(m, tool_docs.keys(), n=3, cutoff=0.75)
        print("\nmissing:", m)
        print("close:", close)

    all_tools_list = [n for n in all_tools_list if n in tool_docs]

    tool_texts = [tool_docs[name] for name in all_tools_list]
    tools_embeddings = encoder.encode(tool_texts, cache_name="tool_docs_emb")
    if isinstance(tools_embeddings, np.ndarray):
        tools_embeddings_tensor = torch.from_numpy(tools_embeddings).float()
    elif torch.is_tensor(tools_embeddings):
        tools_embeddings_tensor = tools_embeddings.float()
    else:
        tools_embeddings_tensor = torch.tensor(tools_embeddings, dtype=torch.float)
    tool_to_emb = {
        name: tools_embeddings_tensor[i] for i, name in enumerate(all_tools_list)
    }


    random.shuffle(samples_info_main)
    total_samples = len(samples_info_main)
    test_count = max(1, int(0.1 * total_samples))
    val_count = max(1, int(0.1 * total_samples))
    test_info = samples_info_main[:test_count]
    val_info = samples_info_main[test_count : test_count + val_count]
    train_info = samples_info_main[test_count + val_count :]
    print(
        f"Loaded {total_samples} samples from main dataset. "
        f"train={len(train_info)}, val={len(val_info)}, test={len(test_info)}"
    )

    original_train_len = len(train_info)
    train_info_multi = [s for s in train_info if is_multi_layer_sample(s)]
    print(
        f"Train multi-layer samples: {len(train_info_multi)}/{original_train_len} = "
        f"{len(train_info_multi)/original_train_len:.2%}"
    )
    train_info = train_info_multi

    train_queries = [q for q, _, _ in train_info]
    val_queries = [q for q, _, _ in val_info]
    test_queries = [q for q, _, _ in test_info]

    train_query_embs = encoder.encode(train_queries)
    val_query_embs = encoder.encode(val_queries)
    test_query_embs = encoder.encode(test_queries)


    train_query_embs_tensor = to_float_tensor(train_query_embs)
    val_query_embs_tensor = to_float_tensor(val_query_embs)
    test_query_embs_tensor = to_float_tensor(test_query_embs)

    extra_query_emb_tensors = {}
    for name, (si, _) in extra_sets.items():            
        q_list = [q for q, _, _ in si]
        q_embs = encoder.encode(q_list)
        q_embs_tensor = (
            torch.tensor(q_embs, dtype=torch.float)
            if not torch.is_tensor(q_embs)
            else q_embs.float()
        )
        extra_query_emb_tensors[name] = q_embs_tensor

    train_data = build_dataset(train_info, train_query_embs_tensor, tool_to_emb)
    val_data = build_dataset(val_info, val_query_embs_tensor, tool_to_emb)
    test_data = build_dataset(test_info, test_query_embs_tensor, tool_to_emb)

    extra_datasets = {}
    for name, (si, _) in extra_sets.items():
        q_emb_tensor = extra_query_emb_tensors[name]
        extra_datasets[name] = build_dataset(si, q_emb_tensor, tool_to_emb)


    all_train_labels = []
    for _, _, ls in train_data:
        all_train_labels.extend(ls.tolist())
    all_train_labels = torch.tensor(all_train_labels)

    num_thresholds = MAX_LAYERS - 1
    pos_weights = []

    print(f"  Total Labels: {len(all_train_labels)}")
    for k in range(num_thresholds):
        num_pos = (all_train_labels > k).sum().item()
        num_neg = len(all_train_labels) - num_pos
        num_pos = max(num_pos, 1)

        weight = num_neg / num_pos
        weight = min(weight, 20.0)
        pos_weights.append(weight)
        print(f"  Threshold > {k}: Positive={num_pos}, Negative={num_neg}, Weight={weight:.2f}")
    if len(pos_weights) > 0:
        pos_weights[0] = 1.0

        #print(f"  Threshold > {k}: Positive={num_pos}, Negative={num_neg}, Weight={weight:.2f}")
    pos_weight_tensor = torch.tensor(pos_weights).to(device)



    layer_counts = [max(labels) + 1 for _, _, labels in samples_info_main]
    tool_counts = [len(labels) for _, _, labels in samples_info_main]
    single_tool = sum(1 for t in tool_counts if t == 1)



    if args.load_model:
        print(f"load model from {args.load_model} ...")
        model.load_state_dict(torch.load(args.load_model, map_location=device))
        print("model loaded. Start evaluating on test set...")

    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        best_val_loss = float("inf")
        best_state_dict = None

        for epoch in range(1, args.epochs + 1):
            model.train()
            random.shuffle(train_data)


            total_loss = 0.0
            optimizer.zero_grad()

            for i, (q_emb, tool_embs, true_layers) in enumerate(train_data):
                q_emb = q_emb.to(device)
                tool_embs = tool_embs.to(device)
                true_layers = true_layers.to(device)
                true_layers_clamped = true_layers.clamp(max=MAX_LAYERS-1)
                targets = make_ordinal_targets(true_layers_clamped, num_thresholds, device)
                logits = model(q_emb, tool_embs)
                loss = criterion(logits, targets)
                alpha = 2.0
                weights = 1.0 + alpha * targets
                loss = (loss * weights).mean()
                loss.backward()
                total_loss += loss.item()
                if (i + 1) % args.batch_size == 0 or i == len(train_data) - 1:
                    optimizer.step()
                    optimizer.zero_grad()

            avg_train_loss = total_loss / len(train_data)

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for q_emb, tool_embs, true_layers in val_data:
                    q_emb, tool_embs = q_emb.to(device), tool_embs.to(device)
                    true_layers = true_layers.to(device)
                    true_layers_clamped = true_layers.clamp(max=MAX_LAYERS-1)
                    targets = make_ordinal_targets(true_layers_clamped, num_thresholds, device)
                    logits = model(q_emb, tool_embs)
                    loss = criterion(logits, targets)
                    val_loss += loss.item()
            avg_val_loss = val_loss / len(val_data)

            print(f"Epoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}")
            scheduler.step()

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_state_dict = model.state_dict()


        if best_state_dict is not None:
            parent_dir = Path(args.save_model_path).parent
            parent_dir.mkdir(parents=True, exist_ok=True)
            best_model_filename = f"best_model_loss{best_val_loss:.3f}.pth"
            best_model_path = parent_dir / best_model_filename
            torch.save(best_state_dict, best_model_path)
            print(
                f"Training Finished, val best Loss = {best_val_loss:.4f}, Model saved to {best_model_path}"
            )

            model.load_state_dict(best_state_dict)
            

    schema_path = Path("DTA-Tool/tool_schema_with_roles.csv")
    schema_df = pd.read_csv(schema_path).set_index("tool")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, (si, _) in extra_sets.items():
        dataset = extra_datasets[name]
        output_filename = output_dir / f"{name}_predictions.jsonl"

        if name in available_maps:
            """
            Docstring for main
            evaluate_with_available_tools(
                model=model,
                samples_info=si,
                query_embs_tensor=extra_query_emb_tensors[name],
                tool_to_emb=tool_to_emb,
                available_map=available_maps[name],
                device=device,
                name=f"{name}_avail",
            )
            """
            if name in layers_id_maps:  
                evaluate_with_available_tools(
                    model=model,
                    available_map=available_maps[name],
                    layers_id_map=layers_id_maps[name],
                    tool_to_emb=tool_to_emb,
                    device=device,
                    name=f"{name}_avail",
                    encoder=encoder,
                )

            output_avail = output_dir / f"{name}_predictions_available.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_proj64.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_proj128.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_proj512.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_proj1024.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_nhead2.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_nhead4.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_nhead16.jsonl"
            #output_avail = output_dir / f"{name}_predictions_available_nhead32.jsonl"

            save_predictions_with_available_tools(
                model=model,
                available_map=available_maps[name],
                layers_id_map=layers_id_maps.get(name, {}),  
                tool_to_emb=tool_to_emb,
                device=device,
                output_path=output_avail,
                schema_df=schema_df,
                encoder=encoder,
            )
        else:
            output_pp = output_dir / f"{name}_predictions_schema.jsonl"
            save_predictions_with_schema(
                model=model,
                dataset=dataset,
                samples_info=si,
                device=device,
                output_path=output_pp,
                schema_df=schema_df,
            )


if __name__ == "__main__":
    main()
