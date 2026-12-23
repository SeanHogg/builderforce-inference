| model | size | backend | test | t/s |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | pp1 | 3.27 |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 | 10.79 |
draft-model k=4: prompt "<|im_start|>user\nWrite a Rust function t"… accepted 98/115
draft-model k=4: prompt "<|im_start|>user\nExplain the difference "… accepted 98/117
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 decode x3 (plain) | 10.87 |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 decode x3 (draft-model k=4) | 8.62 |
draft-model k=4: 0.79x, acceptance 87.5% (300/343 drafted over 89 verify passes, priming included), greedy output identical
draft-model k=4: prompt "<|im_start|>user\nWrite a Python function"… accepted 101/108
