# Puli-CUDA 测试记录

Powered by Loyal Puli 30B by [Loyal](https://loyal.ai)

`legacy.json` 与 `adaptive.json` 由 `puli_app/bench_compare.py` 输出。两次启动分别测同一负载。`warmup` 不参与统计，`runs` 为三次连续请求；`first_s` 从调用引擎到收到首个 token，`decode_s` 从收到首个到收到最后一个 token，`decode_tps = (output_tokens - 1) / decode_s`。显存为每次请求的 PyTorch 峰值分配，不含全部驱动开销。输出 token 序列摘要不同不必然代表答案不同。

`tiers.jsonl` 为四档测试的逐次统计。这里的速率取自引擎内部计时，包含末尾停止判断；首 token 从聊天模板分词后开始计时。不要把这组数据和独立对照脚本的数据混算。每档第一次请求构造一个新会话，第二次在原会话提问，新增内容很短。
