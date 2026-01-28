# run_convert_answer.sh


cd toolbench/tooleval
export RAW_ANSWER_PATH=../../output/answer
export CONVERTED_ANSWER_PATH=../../output/model_predictions_converted
export MODEL_NAME="$1"
export METHOD="$2"

for test_set in G1_instruction G2_instruction G3_instruction G1_category G1_tool G2_category; do
    echo "convert ${test_set}"
    export test_set=${test_set}

    mkdir -p ${CONVERTED_ANSWER_PATH}/${MODEL_NAME}
    answer_dir=${RAW_ANSWER_PATH}/${MODEL_NAME}/${test_set}
    output_file=${CONVERTED_ANSWER_PATH}/${MODEL_NAME}/${test_set}.json

    # --method DFS\
    # --method ${METHOD}\
    python convert_to_answer_format_dfs.py\
        --answer_dir ${answer_dir} \
        --method ${METHOD}\
        --output ${output_file}
done