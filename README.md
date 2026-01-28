# RETO_code

Anonymous code release for review.

Many codes are based on ToolBench, StableToolBench and Divide-Then-Aggregate with Apache-2.0 License.
With tool_llama_client and tool_llama_server, we follow the same structure with ToolBench, except the modification on inference and execution strategy.

Framework infra running example:

# Start LLM Server

```bash
cd tool_llama_server
bash run_server_qwen_DAG.sh 0 "/models/Qwen2.5-7B-Instruct"
```

# Start VLLM Server from STB for API response

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve stabletoolbench/MirrorAPI \
    --served-model-name mirrorapi \
    --api-key EMPTY \
    --port 12345 \
    --gpu-memory-utilization 0.4
```

# (optional) Start MirrorAPI (only if using STB’s API-response mode). (please refer to the STB repo for details)

```bash
cd StableToolBench/server
python main_mirrorapi.py
```

# Run the pipeline

```bash
cd tool_llama_client
PARSER_URL=http://localhost:8080/virtual  # set PARSER_URL accordingly
sh run_qa_pipeline_multithread_qwen_DAG.sh \
    toolllama_net \
    DAG_llama \
    G1_tool \
    "$PARSER_URL"
```
