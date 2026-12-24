# vllm_cutlass

bench.py 是实际 Python 基准入口，run.sh 是原有 smoke + 全量测试入口。

cutlass/ 提供底层模板，repro.cu 是本项目按 vLLM 配置构建的 C++ 复现入口。Python 基准加载 .vllm-wheel 中的预编译 vLLM 库。
