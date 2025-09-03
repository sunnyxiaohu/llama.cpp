# ./build/bin/llama-cli -m /alg-data/gpt/datas/code-data/model_sa/qwen3-4b_ptq.gguf -n 1024
# ./build/bin/llama-cli -m /alg-data/gpt/datas/code-data/model_sa/qwen3-4b_ptq-Q4_SA.gguf -n 1024
./build/bin/llama-simple -m /alg-data/gpt/datas/code-data/model_sa/qwen3-4b_ptq_debug-Q4_SA.gguf -p "南京距离北京有多远"  -n 1024 -no-cnv
# ./build/bin/llama-cli -m /alg-data/gpt/datas/code-data/model_sa/qwen3-8b_ptq-Q4_SA.gguf -n 1024
# ./build/bin/llama-cli -m /home/wangcheng/code/projects/LLM/llama.cpp/model_sa/qwen3-0.6b_ptq-Q4_SA.gguf -n 1024
# ./build/bin/llama-cli -m ./model_sa/qwen3-0.6b_ptq.gguf -n 1024
# ./build/bin/llama-cli -m  /alg-data/gpt/datas/code-data/model_sa/qwen3-4b_ptq-Q4_SA.gguf -p "南京距离北京有多远" -n 1024 -no-cnv