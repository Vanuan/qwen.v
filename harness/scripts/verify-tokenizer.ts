/**
 * Cross-check the Bun BPE encoder against a tokenizer.json.
 *
 *   bun run scripts/verify-tokenizer.ts $HOME/qwen4/tokenizer.json
 *
 * Prints one JSON object per sample so the IDs can be diffed against
 * `tokenizers.Tokenizer.from_file(path).encode(text).ids`.
 */

import { Qwen4Tokenizer } from "../src/tokenizer";

const path =
  process.argv[2] ??
  process.env["QWEN4_TOKENIZER"] ??
  `${process.env["HOME"] ?? "."}/qwen4/tokenizer.json`;

const samples = [
  "Hello, world!",
  "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
  "héllo 世界 🚀 <think>reason</think>",
  "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  "<tool_call>\n<function=bash>\n<parameter=command>\ncat /etc/hosts\n</parameter>\n</function>\n</tool_call>",
  "e\u0301 combining and cafe\u0301",
  "!!!!!!!!????????????????",
  "def f(x):\n    return x * 2  # comment\n",
];

const tokenizer = await Qwen4Tokenizer.load(path);
for (const text of samples) {
  const ids = tokenizer.encode(text);
  console.log(JSON.stringify({ text, ids, decoded: tokenizer.decode(ids) }));
}
