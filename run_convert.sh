# 优先使用系统的 libstdc++，避免 conda 环境中的旧版本
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH

./build/bin/llama-quantize --output-tensor-type Q4_SA \
    --custom-qinfo model_sa_knorm/qwen3_06_w4a16_softmax_knorm_qinfo.json \
    model_sa_knorm/qwen3_06_w4a16_softmax_knorm.gguf \
    model_sa_knorm/qwen3_06_w4a16_softmax_knorm-Q4_SA.gguf \
    Q4_SA