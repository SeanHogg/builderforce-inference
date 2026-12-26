# How many chunks of the quality test's index are longer than BfiEngine's cut, and how long 2,000
# characters can get: embed-cut.py <tokenizer.json> <all.json> <input-limit>
import json
import sys

from tokenizers import Tokenizer

CUT, BODY = int(sys.argv[3]), 2000
tokenizer = Tokenizer.from_file(sys.argv[1])
count = lambda text: len(tokenizer.encode(text).ids)
with open(sys.argv[2], encoding="utf-8") as f:
    chunks = json.load(f)
sizes = sorted(((count(c["text"]), c["path"], c["startLine"]) for c in chunks), reverse=True)
print(f"- {len(sizes)} chunks, end token included: {sum(n > CUT for n, _, _ in sizes)} over {CUT} tokens, {sum(n > CUT // 2 for n, _, _ in sizes)} over {CUT // 2}; median {sizes[len(sizes) // 2][0]}")
print("- longest: " + "; ".join(f"{n} ({path}:{line})" for n, path, line in sizes[:10]))
dense = {
    "digits": "1234567890",
    "hex": "9f3A0c7E1b",
    "punctuation": "}{)(;[]&|!",
    "base64": "qZ8x+/Rk0J",
    "Chinese, common": "的是在不了有和人这中",
    "Chinese, rare": "龘靐齉爩麤灪鱻驫籲讟",
    "emoji": "🧿🪬🫧🪩🫠🧬🪤🫶🪸🧌",
    "cuneiform": "𒀀𒀁𒀂𒀃𒀄𒀅𒀆𒀇𒀈𒀉",
}
for name, ten in dense.items():
    print(f"- {BODY} characters of {name}: {count(ten * (BODY // 10))} tokens")
