| model | size | backend | test | t/s |
| <bench>\models\Qwen3-4B-Q4_K_M.gguf | 2.33 GiB | cpu | pp1 | 0.60 |
| <bench>\models\Qwen3-4B-Q4_K_M.gguf | 2.33 GiB | cpu | tg128 | 3.54 |
draft-model k=4: prompt "<|im_start|>user\nWrite a Rust function t"… accepted 86/168
draft-model k=4: prompt "<|im_start|>user\nExplain the difference "… accepted 84/170
| <bench>\models\Qwen3-4B-Q4_K_M.gguf | 2.33 GiB | cpu | tg128 decode x3 (plain) | 3.57 |
| <bench>\models\Qwen3-4B-Q4_K_M.gguf | 2.33 GiB | cpu | tg128 decode x3 (draft-model k=4) | 1.78 |
draft-model k=4: 0.50x, acceptance 58.6% (270/461 drafted over 119 verify passes, priming included), greedy output identical
draft-model k=4: prompt "<|im_start|>user\nWrite a Python function"… accepted 97/120
