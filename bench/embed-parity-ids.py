# The token ids that Qwen3-Embedding's own tokenizer.json gives the texts of bench/embed-parity.mjs,
# special tokens added: embed-parity-ids.py <tokenizer.json> <texts.json> <ids.json>
import json
import sys

from tokenizers import Tokenizer

tokenizer_file, texts_file, ids_file = sys.argv[1:]
tokenizer = Tokenizer.from_file(tokenizer_file)
with open(texts_file, encoding="utf-8") as f:
    texts = json.load(f)
with open(ids_file, "w", encoding="utf-8") as f:
    json.dump([tokenizer.encode(text).ids for text in texts], f)
