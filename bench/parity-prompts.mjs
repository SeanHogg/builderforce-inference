// The prompts of bench/arch-parity.mjs (COM-G042): one per kind of input that takes another path
// through a tokenizer or a model. Every model runs every one that is not `separate`.

const LONG_TEXT = `The lighthouse at Carrow Point was finished in the autumn of 1871, after three winters in which the sea had twice carried away the scaffolding and once the stone barge that supplied it. Its first keeper, a retired ship's carpenter named Aldous Finch, moved in before the plaster was dry. He kept a log in a small, slanted hand, and because nothing much was expected of him beyond the light itself, he filled the margins with whatever else he noticed: the number of seals on the outer rocks, the price of lamp oil, the colour of the water after a storm.

For the first ten years the entries are cheerful. He describes how he taught his daughter to trim the wicks, how a crate of oranges washed ashore one January and fed the village for a week, and how the mechanism that turned the lens could be heard from the kitchen as a slow, regular tick. "When it stops," he wrote, "I wake, even from a sound sleep, as other men wake at a noise." Visitors came by boat in the summer. A professor from the university measured the height of the tower with a brass instrument and declared it four inches shorter than the plans, which Finch took as a personal insult and disputed for the rest of his life.

The tone changes after the winter of 1882. That December a steamer bound for the northern ports missed the channel in heavy snow, although the lamp was burning, and broke up on the reef in less than an hour. Finch and two fishermen brought eleven people ashore in an open boat. The inquiry found that the light had been visible for only half a mile, and that no keeper could have done more. He copied the finding into the log without comment, and underneath it he began to write down, every night, the exact distance at which the beam disappeared.

Those measurements turned out to be the most useful thing he ever did. Over the next nineteen years he recorded fog, rain, snow and clear air, together with the wind, the temperature and the state of the tide. He noticed that the beam carried furthest not on the clearest nights but on cold ones just after rain, and that a yellow flame reached deeper into fog than a white one. When the lighthouse board finally sent an engineer to replace the oil lamp, she spent two days reading the logs before she unpacked her tools, and then changed her design.

Her report, which is still kept in the harbour office, lists four recommendations. The first was to lower the lamp by the height of a man, so that it would sit beneath the usual level of the cloud. The second was to add a horn that would sound whenever the visibility fell below one mile. The third was to keep a spare mechanism in the tower, ready to be fitted within the hour. The fourth, and the one that the board resisted longest, was`;

// Lines that differ, so the model has no loop to continue; each is about 30 tokens.
const WEATHER = ['fog', 'light rain', 'clear air', 'snow', 'haze', 'a dry east wind', 'low cloud'];
const NOTES = ['a trawler passed north', 'the wick was trimmed twice', 'two seals on the outer rocks', 'the lens turned without a stop', 'oil delivered by boat'];
const LOG_TEXT = Array.from({ length: 262 }, (_, i) => `Night ${i + 1}: ${WEATHER[i % 7]}, the beam seen at ${(i * 37) % 19}.${(i * 7) % 10} miles, tide ${(i * 13) % 12} feet, ${NOTES[(i * 3) % 5]}.`).join('\n');

/**
 * `text` is the prompt, or `messages` a chat that llama-server renders with the GGUF's own
 * template (`/apply-template`). `minTokens`: with fewer the prompt would miss its purpose.
 * `context` is the tokens it needs room for. A `separate` prompt runs only when asked for by name:
 * it is too slow to share a job with the others, or it is held out: used only to look again at a
 * row that failed as "candidate only" (parity-verdict.mjs). Never change a held-out prompt.
 */
export const PROMPTS = [
  { name: 'prose', text: 'The capital of France is', why: 'the shortest useful context' },
  {
    name: 'code',
    text: '#!/usr/bin/env python3\n"""Count the words of a text file."""\n\nimport argparse\nimport collections\n\n\ndef count_words(path):\n    counts = collections.Counter()\n    with open(path, encoding="utf-8") as f:\n        for line in f:\n',
    why: 'newlines, runs of spaces, digits and punctuation',
  },
  { name: 'multibyte', text: '東京は日本の首都で、人口は約1400万人です。Москва — столица России. Der größte Fluss fließt nach Süden 🌊。北京是', why: 'three scripts, accents and an emoji: byte fallback, and tokens that are part of a character' },
  {
    name: 'chat',
    messages: [{ role: 'user', content: 'Name three things to check before a long bicycle tour, and say why each one matters.' }],
    why: "the model's chat template: its special tokens inside the text",
  },
  // The sliding window of gemma3, the one model here that has one, is 512 tokens. The prompt
  // fills it with a margin, so keys leave it during the prefill and at every decoded token.
  { name: 'long', text: LONG_TEXT, minTokens: 560, why: 'longer than a sliding window' },
  {
    name: 'past-8k',
    text: `${LOG_TEXT}\n${LONG_TEXT}`,
    minTokens: 8300,
    context: 16384,
    separate: true,
    why: "longer than the original context of 8192 tokens in Bonsai 1.7B's header, which scales the positions for more (YaRN)",
  },
  { name: 'held-out-prose', text: 'Bread rises because yeast turns sugar into carbon dioxide, and the dough', separate: true, why: 'held out: prose' },
  { name: 'held-out-code', text: 'SELECT name, COUNT(*) AS orders\nFROM customers\nJOIN orders ON orders.customer_id = customers.id\nWHERE', separate: true, why: 'held out: code' },
];

/** The prompts called `names`, or without any the ones that are not separate. */
export function promptsFor(names = []) {
  if (!names.length) return PROMPTS.filter((p) => !p.separate);
  return names.map((name) => {
    const p = PROMPTS.find((x) => x.name === name);
    if (!p) throw new Error(`no prompt ${name}; known: ${PROMPTS.map((x) => x.name).join(', ')}`);
    return p;
  });
}

/** Tokens of context for `prompts` in any of the tokenizers, plus the decoded tokens. */
export const contextFor = (prompts) => Math.max(...prompts.map((p) => p.context ?? 2048));
