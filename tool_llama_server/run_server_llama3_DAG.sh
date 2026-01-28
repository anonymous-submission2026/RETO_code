export CUDA_VISIBLE_DEVICES=$1
export DTA_DUMP_PROMPT=1
export DTA_DUMP_DIR=/

python llama3_server.py \
  --llama_model_path="$2" \
  --llama_template=tool-llama3-parallel \
  --llama_device=cuda:0 \
  --port=8899 \
  "${@:3}"