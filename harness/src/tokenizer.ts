/**
 * Exact Qwen4 byte-level BPE encoder, used only by the Bun control plane.
 *
 * Why here and not in the engine: V 0.5.3's regex engine rejects the checkpoint's
 * Unicode pre-tokenizer (`\p{L}`, `(?!\S)`), and the `.q4e` artifact carries no
 * tokenizer. The engine keeps its zero-allocation decode loop and receives
 * `prompt_ids`; its writer thread detokenizes IDs back to text.
 *
 * Validated against `tokenizers.Tokenizer.from_file(...).encode(text).ids`.
 */

export interface TextTokenizer {
  encode(text: string): number[];
  decode(ids: number[]): string;
}

interface AddedToken {
  id: number;
  content: string;
  special?: boolean;
  lstrip?: boolean;
  rstrip?: boolean;
}

interface TokenizerJson {
  added_tokens?: AddedToken[];
  normalizer?: unknown;
  pre_tokenizer?: {
    type?: string;
    pretokenizers?: Array<{
      type?: string;
      pattern?: { Regex?: string; String?: string };
      behavior?: string;
    }>;
    pattern?: { Regex?: string; String?: string };
  };
  model?: {
    type?: string;
    vocab?: Record<string, number>;
    merges?: Array<string | [string, string]>;
    byte_fallback?: boolean;
  };
}

const BYTE_TO_CHAR: string[] = [];
const CHAR_TO_BYTE = new Map<string, number>();

{
  let extra = 0;
  for (let byte = 0; byte < 256; byte++) {
    const printable =
      (byte >= 0x21 && byte <= 0x7e) ||
      (byte >= 0xa1 && byte <= 0xac) ||
      (byte >= 0xae && byte <= 0xff);
    const codepoint = printable ? byte : 256 + extra++;
    const char = String.fromCodePoint(codepoint);
    BYTE_TO_CHAR[byte] = char;
    CHAR_TO_BYTE.set(char, byte);
  }
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** JS has no inline `(?i:...)`; hoist it into the regex flags. */
function toJsRegex(pattern: string): RegExp {
  return new RegExp(pattern.replaceAll("(?i:", "(?:"), "giu");
}

function mergeKey(merge: string | [string, string]): string {
  return typeof merge === "string" ? merge : `${merge[0]} ${merge[1]}`;
}

export class Qwen4Tokenizer implements TextTokenizer {
  private readonly vocab: Map<string, number>;
  private readonly idToToken: Map<number, string>;
  private readonly merges = new Map<string, number>();
  private readonly added: AddedToken[];
  private readonly addedById = new Map<number, AddedToken>();
  private readonly addedRe: RegExp | null;
  private readonly splitRe: RegExp | null;
  private readonly encoder = new TextEncoder();

  private constructor(json: TokenizerJson) {
    const model = json.model ?? {};
    if (model.type !== "BPE" || model.vocab === undefined) {
      throw new Error("tokenizer.json is not a BPE model");
    }
    this.vocab = new Map(Object.entries(model.vocab));
    this.idToToken = new Map();
    for (const [token, id] of this.vocab) this.idToToken.set(id, token);

    for (const [rank, merge] of (model.merges ?? []).entries()) {
      this.merges.set(mergeKey(merge), rank);
    }

    this.added = [...(json.added_tokens ?? [])].sort((a, b) => b.content.length - a.content.length);
    for (const token of this.added) {
      this.addedById.set(token.id, token);
      this.idToToken.set(token.id, token.content);
    }
    this.addedRe =
      this.added.length === 0
        ? null
        : new RegExp(
            this.added
              .map((token) => escapeRegExp(token.content))
              .join("|"),
            "gu",
          );

    let pattern: string | undefined;
    const pre = json.pre_tokenizer;
    if (pre !== undefined) {
      if (pre.type === "Sequence") {
        for (const part of pre.pretokenizers ?? []) {
          if (part.type === "Split" && part.pattern?.Regex !== undefined) {
            pattern = part.pattern.Regex;
            break;
          }
        }
      } else if (pre.type === "Split" && pre.pattern?.Regex !== undefined) {
        pattern = pre.pattern.Regex;
      }
    }
    this.splitRe = pattern === undefined ? null : toJsRegex(pattern);
  }

  static async load(path: string): Promise<Qwen4Tokenizer> {
    const raw = await Bun.file(path).json();
    return new Qwen4Tokenizer(raw as TokenizerJson);
  }

  static fromJSON(value: unknown): Qwen4Tokenizer {
    return new Qwen4Tokenizer(value as TokenizerJson);
  }

  get vocabSize(): number {
    return this.vocab.size;
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    let cursor = 0;

    const encodeSpan = (span: string): void => {
      if (span === "") return;
      for (const piece of this.preTokenize(span)) {
        const byteLevel = this.byteLevel(piece);
        if (byteLevel === "") continue;
        for (const symbol of this.bpe(byteLevel)) {
          const id = this.vocab.get(symbol);
          if (id !== undefined) {
            ids.push(id);
            continue;
          }
          // Every byte is in the vocabulary, so this only happens if the
          // tokenizer file is inconsistent. Emit the bytes individually.
          for (const char of symbol) {
            const byteId = this.vocab.get(char);
            if (byteId === undefined) {
              throw new Error(`tokenizer vocab is missing symbol ${JSON.stringify(char)}`);
            }
            ids.push(byteId);
          }
        }
      }
    };

    if (this.addedRe === null) {
      encodeSpan(text);
      return ids;
    }

    this.addedRe.lastIndex = 0;
    for (const match of text.matchAll(this.addedRe)) {
      const index = match.index ?? 0;
      const found = this.added.find((token) => token.content === match[0])!;
      let gap = text.slice(cursor, index);
      if (found.lstrip) gap = gap.replace(/\s+$/u, "");
      encodeSpan(gap);
      ids.push(found.id);
      cursor = index + match[0].length;
      if (found.rstrip) {
        const rest = text.slice(cursor);
        const trimmed = rest.replace(/^\s+/u, "");
        cursor += rest.length - trimmed.length;
      }
    }
    encodeSpan(text.slice(cursor));
    return ids;
  }

  /** Decode a complete ID sequence. Streaming callers must buffer partial UTF-8. */
  decode(ids: number[]): string {
    const bytes: number[] = [];
    for (const id of ids) {
      const added = this.addedById.get(id);
      if (added !== undefined) {
        bytes.push(...this.encoder.encode(added.content));
        continue;
      }
      const token = this.idToToken.get(id);
      if (token === undefined) continue;
      for (const char of token) {
        const byte = CHAR_TO_BYTE.get(char);
        if (byte === undefined) {
          bytes.push(...this.encoder.encode(char));
        } else {
          bytes.push(byte);
        }
      }
    }
    return new TextDecoder().decode(Uint8Array.from(bytes));
  }

  private preTokenize(text: string): string[] {
    const regex = this.splitRe;
    if (regex === null) return [text];
    const pieces: string[] = [];
    let cursor = 0;
    regex.lastIndex = 0;
    for (const match of text.matchAll(regex)) {
      const index = match.index ?? 0;
      if (index > cursor) pieces.push(text.slice(cursor, index));
      if (match[0].length > 0) pieces.push(match[0]);
      cursor = index + match[0].length;
    }
    if (cursor < text.length) pieces.push(text.slice(cursor));
    return pieces.filter((piece) => piece.length > 0);
  }

  private byteLevel(piece: string): string {
    let out = "";
    for (const byte of this.encoder.encode(piece)) out += BYTE_TO_CHAR[byte]!;
    return out;
  }

  private bpe(piece: string): string[] {
    let symbols = Array.from(piece);
    while (symbols.length > 1) {
      let bestRank = Number.POSITIVE_INFINITY;
      let bestIndex = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.merges.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIndex = i;
        }
      }
      if (bestIndex < 0) break;
      const left = symbols[bestIndex]!;
      const right = symbols[bestIndex + 1]!;
      const merged: string[] = [];
      for (let i = 0; i < symbols.length; ) {
        if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
          merged.push(left + right);
          i += 2;
        } else {
          merged.push(symbols[i]!);
          i++;
        }
      }
      symbols = merged;
    }
    return symbols;
  }
}
