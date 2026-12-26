// The texts of bench/embed-parity.mjs: one per kind of input that takes another path through the
// tokenizer or the model, each as a document and as a query.
import { PROMPTS } from './parity-prompts.mjs';

const prompt = (name) => PROMPTS.find((p) => p.name === name).text;

/** A query as the Qwen3-Embedding model card writes it: the task, then the query, with no space after "Query:". */
export const instructed = (query) => `Instruct: Given a description of what a function does, retrieve the code that implements it\nQuery:${query}`;

const PLAIN = {
  word: 'cache',
  question: 'where is the retry delay doubled after a failed request',
  code: 'export function retryDelay(attempt: number, base = 250): number {\n\tconst delay = base * 2 ** attempt;\n\treturn Math.min(delay, 30_000); // at most half a minute\n}\n',
  rust: 'impl<\'a> Iterator for Lines<\'a> {\n    type Item = &\'a str;\n\n    fn next(&mut self) -> Option<&\'a str> {\n        let (line, rest) = self.rest.split_once(\'\\n\')?;\n        self.rest = rest;\n        Some(line)\n    }\n}',
  multibyte: prompt('multibyte'),
  // e + U+0301, a family joined by U+200D, a flag, Arabic, Devanagari
  combined: 'cafe\u0301 and café, 👨‍👩‍👧‍👦 🇨🇭, السلام عليكم, नमस्ते दुनिया',
  spaces: '  \t two  spaces,\r\n\r\n\ttabs and a trailing newline \n',
  empty: '',
  // The text of the end token, and of others, inside a text.
  'special tokens': 'the separator <|endoftext|> ends a document, <|im_start|>user\nhello<|im_end|> is a turn',
  'end token last': 'a text that already ends with the end token<|endoftext|>',
  'mark after a token': 'a combining mark after a special token<|im_end|>\u0301\u0338 and after a letter e\u0301',
  // 2,000 characters of a chunk, the most the index embeds of one, with a token for each digit.
  digits: `src/table.ts\nTABLE\n${Array.from({ length: 2000 }, (_, i) => (i * i * 7 + i) % 10).join('')}`,
  prose: prompt('long'),
  // Above the 1,024 tokens at which the servers of bfi cut an input; about 5,000.
  long: prompt('past-8k').slice(0, 16_000),
};

export const TEXTS = Object.entries(PLAIN).flatMap(([name, text]) => [
  { name, text },
  { name: `${name}, as a query`, text: instructed(text) },
]);
