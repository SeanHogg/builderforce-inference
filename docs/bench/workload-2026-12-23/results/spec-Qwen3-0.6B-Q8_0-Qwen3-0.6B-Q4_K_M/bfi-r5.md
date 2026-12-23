| model | size | backend | test | t/s |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | pp1 | 2.52 |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 | 7.32 |
draft-model k=4: prompt "<|im_start|>user\nWrite a Rust function t"… accepted 98/115
draft-model k=4: prompt "<|im_start|>user\nExplain the difference "… accepted 98/117
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 decode x3 (plain) | 6.81 |
| <bench>\models\Qwen3-0.6B-Q8_0.gguf | 609.82 MiB | cpu | tg128 decode x3 (draft-model k=4) | 5.44 |
draft-model k=4: 0.80x, acceptance 87.5% (300/343 drafted over 89 verify passes, priming included), greedy output identical
draft-model k=4: prompt "<|im_start|>user\nWrite a Python function"… accepted 101/108
