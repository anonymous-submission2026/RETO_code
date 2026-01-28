#tool_llama_server/run_server_llama3_DFSDT.sh

export CUDA_VISIBLE_DEVICES=$1
python llama3_server.py --llama_model_path=$2 \
                          --llama_template=tool-llama3-single-round  \
                          --llama_device=cuda:0 \
                          --port=8899
