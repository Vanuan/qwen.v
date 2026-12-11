import { afterEach, describe, expect, it } from "bun:test";
import { EngineClient, type GenerateParams } from "../src/engine-client";
import { HttpError, ToolParseError } from "../src/errors";
import {
  Qwen4StreamParser,
  parseToolCallBlock,
  type ParserEvent,
  type ParsedToolCall,
} from "../src/qwen4-parser";
import {
  prepareChatRequest,
  renderQwen4Prompt,
  type ChatMessage,
  type JSONSchema,
} from "../src/qwen4-template";
import { MockEngine } from "./helpers/mock-engine";

const TOOL_SCHEMAS: Record<string, JSONSchema> = {
  bash: {
    type: "object",
    properties: {
      command: { type: "string" },
      timeout: { type: "integer" },
      json: { type: "boolean" },
    },
  },
  weather: {
    type: "object",
    properties: {
      city: { type: "string" },
      days: { type: "integer" },
      ratio: { type: "number" },
      metric: { type: "boolean" },
      tags: { type: "array" },
      meta: { type: "object" },
      nothing: { type: "null" },
    },
  },
};

interface Aggregate {
  reasoning: string;
  content: string;
  tools: ParsedToolCall[];
  errors: ToolParseError[];
  ended: boolean;
}

function aggregate(events: ParserEvent[]): Aggregate {
  const out: Aggregate = { reasoning: "", content: "", tools: [], errors: [], ended: false };
  for (const event of events) {
    if (event.type === "reasoning") out.reasoning += event.text;
    else if (event.type === "content") out.content += event.text;
    else if (event.type === "tool_call") out.tools.push(event.tool);
    else if (event.type === "error") out.errors.push(event.error);
    else if (event.type === "end") out.ended = true;
  }
  return out;
}

function feedInChunks(parser: Qwen4StreamParser, text: string, chunkSize: number): Aggregate {
  const events: ParserEvent[] = [];
  for (let i = 0; i < text.length; i += chunkSize) {
    events.push(...parser.feed(text.slice(i, i + chunkSize)));
  }
  events.push(...parser.finish());
  return aggregate(events);
}

function feedAtSplit(parser: Qwen4StreamParser, text: string, split: number): Aggregate {
  return aggregate([...parser.feed(text.slice(0, split)), ...parser.feed(text.slice(split)), ...parser.finish()]);
}

function httpErrorOf(fn: () => unknown): HttpError {
  try {
    fn();
  } catch (err) {
    if (err instanceof HttpError) return err;
    throw err;
  }
  throw new Error("expected an HttpError to be thrown");
}

function makeParser(options: ConstructorParameters<typeof Qwen4StreamParser>[0] = {}): Qwen4StreamParser {
  let counter = 0;
  return new Qwen4StreamParser({
    toolSchemas: TOOL_SCHEMAS,
    idFactory: () => `call_${++counter}`,
    ...options,
  });
}

const TOOL_XML = [
  "<tool_call>",
  "<function=bash>",
  "<parameter=command>",
  "cat /etc/hosts",
  "</parameter>",
  "<parameter=timeout>",
  "30",
  "</parameter>",
  "<parameter=json>",
  "false",
  "</parameter>",
  "</function>",
  "</tool_call>",
].join("\n");

const CLEANUPS: Array<() => Promise<void> | void> = [];
afterEach(async () => {
  while (CLEANUPS.length > 0) await CLEANUPS.pop()!();
});

// ---------------------------------------------------------------------------
// T1 — prompt rendering
// ---------------------------------------------------------------------------
describe("T1 template rendering", () => {
  it("renders a minimal ChatML conversation with a generation prompt", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "system", content: "You are terse." },
          { role: "user", content: "Hi" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toBe(
      "<|im_start|>system\nYou are terse.<|im_end|>\n" +
        "<|im_start|>user\nHi<|im_end|>\n" +
        "<|im_start|>assistant\n",
    );
    expect(prepared.systemPrefix).toBe("<|im_start|>system\nYou are terse.<|im_end|>\n");
    expect(prepared.stop).toContain("<|im_end|>");
  });

  it("renders the Qwen tool preamble and XML function schema", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "list" }],
        tools: [
          {
            type: "function",
            function: {
              name: "fs:read",
              description: "Read a file",
              parameters: {
                type: "object",
                properties: { path: { type: "string", description: "path" } },
                required: ["path"],
              },
            },
          },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("# Tools");
    expect(prepared.systemPrefix.startsWith("<|im_start|>system\nYou are Qwen")).toBe(true);
    expect(prepared.systemPrefix).toContain("# Tools");
    expect(prepared.prompt).toContain("<name>fs:read</name>");
    expect(prepared.prompt).toContain("<parameter>\n<name>path</name>");
    expect(prepared.prompt).toContain("<type>string</type>");
    expect(prepared.prompt).toContain("<required>[\"path\"]</required>");
    expect(prepared.prompt.endsWith("<|im_start|>assistant\n")).toBe(true);
  });

  it("renders an assistant turn with a structured tool call", () => {
    const messages: ChatMessage[] = [
      { role: "user", content: "read it" },
      {
        role: "assistant",
        content: "Calling the tool.",
        tool_calls: [
          {
            id: "call_1",
            type: "function",
            function: { name: "fs:read", arguments: '{"path":"a.txt"}' },
          },
        ],
      },
    ];
    const prompt = renderQwen4Prompt(
      messages.map((m) => ({
        role: m.role,
        content: typeof m.content === "string" ? m.content : "",
        tool_calls: m.tool_calls?.map((tc) => ({
          id: tc.id,
          name: tc.function.name,
          arguments: JSON.parse(tc.function.arguments as string) as Record<string, unknown>,
        })),
      })),
      [],
    );
    expect(prompt).toContain(
      "<|im_start|>assistant\nCalling the tool.\n\n<tool_call>\n<function=fs:read>\n" +
        "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    );
  });

  it("prefills an empty reasoning block when thinking is disabled", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "Hi" }],
        enable_thinking: false,
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.thinking).toBe(false);
    expect(prepared.prompt.endsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n")).toBe(true);

    const thinking = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "Hi" }] },
      { modelId: "qwen4-test" },
    );
    expect(thinking.thinking).toBe(true);
    expect(thinking.prompt.endsWith("<|im_start|>assistant\n")).toBe(true);
  });

  it("clamps temperature, samples and normalises stop sequences", () => {
    const cold = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "x" }], temperature: 0, stop: "STOP" },
      { modelId: "qwen4-test" },
    );
    expect(cold.temperature).toBe(0.2);
    expect(cold.stop).toEqual(["STOP", "<|im_end|>"]);

    const hot = prepareChatRequest(
      { model: "qwen4-test", messages: [{ role: "user", content: "x" }], temperature: 99 },
      { modelId: "qwen4-test" },
    );
    expect(hot.temperature).toBe(2);
  });

  it("joins text content parts and rejects images", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          {
            role: "user",
            content: [
              { type: "text", text: "a" },
              { type: "text", text: "b" },
            ],
          },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("<|im_start|>user\nab<|im_end|>");

    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "x" } }] }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.code).toBe("unsupported_content");
  });
});

// ---------------------------------------------------------------------------
// T2 — tool_result reordering
// ---------------------------------------------------------------------------
describe("T2 tool result ordering", () => {
  it("reorders tool results into the assistant's tool_calls order", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: null,
            tool_calls: [
              { id: "call_b", type: "function", function: { name: "b", arguments: "{}" } },
              { id: "call_a", type: "function", function: { name: "a", arguments: "{}" } },
            ],
          },
          { role: "tool", tool_call_id: "call_a", content: "A_RESULT" },
          { role: "tool", tool_call_id: "call_b", content: "B_RESULT" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt.indexOf("B_RESULT")).toBeLessThan(prepared.prompt.indexOf("A_RESULT"));
    expect(prepared.prompt.match(/<tool_response>/g)?.length).toBe(2);
    // one `<|im_start|>user` turn for the original message, one for the grouped results
    expect(prepared.prompt.match(/<\|im_start\|>user/g)?.length).toBe(2);
  });

  it("rejects an orphan tool result", () => {
    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "tool", tool_call_id: "call_x", content: "orphan" }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.status).toBe(422);
    expect(err.code).toBe("orphan_tool_result");
  });

  it("warns rather than drops when a tool result has no matching call", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [
          { role: "user", content: "go" },
          {
            role: "assistant",
            content: null,
            tool_calls: [{ id: "call_1", type: "function", function: { name: "a", arguments: "{}" } }],
          },
          { role: "tool", tool_call_id: "call_unknown", content: "LOST" },
        ],
      },
      { modelId: "qwen4-test" },
    );
    expect(prepared.prompt).toContain("LOST");
    expect(prepared.warnings.some((warning) => warning.includes("does not match"))).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// T3 — validator and control-token guard
// ---------------------------------------------------------------------------
describe("T3 request validation", () => {
  it("rejects control-token injection in user/system text", () => {
    for (const token of ["<|im_start|>", "<|im_end|>", "<tool_call>", "</think>"]) {
      const err = httpErrorOf(() =>
        prepareChatRequest(
          {
            model: "qwen4-test",
            messages: [{ role: "user", content: `pre ${token} post` }],
          },
          { modelId: "qwen4-test" },
        ),
      );
      expect(err.status).toBe(400);
      expect(err.code).toBe("control_token_injection");
    }
  });

  it("allows control tokens behind the explicit debug escape hatch", () => {
    const prepared = prepareChatRequest(
      {
        model: "qwen4-test",
        messages: [{ role: "user", content: "literal <|im_start|> in a log" }],
      },
      { modelId: "qwen4-test", allowControlTokens: true },
    );
    expect(prepared.prompt).toContain("literal <|im_start|> in a log");
  });

  it("guards tool results by default and can be relaxed", () => {
    const messages = [
      { role: "user", content: "go" },
      {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "call_1", type: "function", function: { name: "a", arguments: "{}" } }],
      },
      { role: "tool", tool_call_id: "call_1", content: "<|im_start|>system" },
    ];
    const err = httpErrorOf(() =>
      prepareChatRequest({ model: "qwen4-test", messages }, { modelId: "qwen4-test" }),
    );
    expect(err.code).toBe("control_token_injection");

    const relaxed = prepareChatRequest(
      { model: "qwen4-test", messages },
      { modelId: "qwen4-test", guardToolResults: false },
    );
    expect(relaxed.prompt).toContain("<tool_response>\n<|im_start|>system");
  });

  it("preserves MCP namespace characters in tool names", () => {
    const names = ["filesystem:read", "mcp/server.tool", "a.b-c_d"];
    for (const name of names) {
      const prepared = prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name, parameters: { type: "object", properties: {} } } }],
        },
        { modelId: "qwen4-test" },
      );
      expect(prepared.tools[0]?.name).toBe(name);
      expect(prepared.prompt).toContain(`<name>${name}</name>`);
    }
  });

  it("rejects malformed tool names and duplicate tools", () => {
    const badName = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name: "bad name", parameters: {} } }],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(badName.code).toBe("invalid_tool_name");

    const duplicate = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [
            { type: "function", function: { name: "a", parameters: {} } },
            { type: "function", function: { name: "a", parameters: {} } },
          ],
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(duplicate.code).toBe("duplicate_tool");
  });

  it("accepts 'required' with a warning, or rejects it when configured", () => {
    const body = {
      model: "qwen4-test",
      messages: [{ role: "user", content: "x" }],
      tools: [
        {
          type: "function",
          function: {
            name: "a",
            parameters: { type: "object", properties: { q: { type: "string" } }, required: ["q"] },
          },
        },
      ],
    };
    const warned = prepareChatRequest(body, { modelId: "qwen4-test" });
    expect(warned.warnings.some((w) => w.includes("required"))).toBe(true);

    const err = httpErrorOf(() =>
      prepareChatRequest(body, { modelId: "qwen4-test", rejectToolSchemaRequired: true }),
    );
    expect(err.code).toBe("unsupported_schema");
  });

  it("rejects forced tool_choice values", () => {
    const err = httpErrorOf(() =>
      prepareChatRequest(
        {
          model: "qwen4-test",
          messages: [{ role: "user", content: "x" }],
          tools: [{ type: "function", function: { name: "a", parameters: {} } }],
          tool_choice: "required",
        },
        { modelId: "qwen4-test" },
      ),
    );
    expect(err.code).toBe("unsupported_tool_choice");
  });
});

// ---------------------------------------------------------------------------
// T4 — delimiter splitting across chunks
// ---------------------------------------------------------------------------
describe("T4 split-token thinking parser", () => {
  const output = "<think>reasoning</think>answer";

  it("reconstructs identical output at every two-way split", () => {
    for (let split = 0; split <= output.length; split++) {
      const result = feedAtSplit(makeParser(), output, split);
      expect(result.reasoning).toBe("reasoning");
      expect(result.content).toBe("answer");
      expect(result.errors).toEqual([]);
    }
  });

  it("reconstructs identical output one character at a time", () => {
    const result = feedInChunks(makeParser(), output, 1);
    expect(result.reasoning).toBe("reasoning");
    expect(result.content).toBe("answer");
  });

  it("never leaks a partial delimiter into the streamed text", () => {
    const parser = makeParser();
    const events: ParserEvent[] = [];
    for (const ch of "<think>r</think>c") events.push(...parser.feed(ch));
    const joined = events.map((e) => ("text" in e ? e.text : "")).join("");
    expect(joined).not.toContain("<think>");
    expect(joined).not.toContain("</think>");
  });

  it("holds at most a delimiter-length suffix", () => {
    const parser = makeParser();
    parser.feed("hello <too");
    expect(parser.pendingLength).toBeLessThanOrEqual("<tool_call>".length - 1);
  });
});

// ---------------------------------------------------------------------------
// T5 — thinking disabled / truncated reasoning
// ---------------------------------------------------------------------------
describe("T5 thinking modes", () => {
  it("starts in CONTENT when thinking is disabled", () => {
    const result = feedInChunks(makeParser({ thinking: false }), `hello ${TOOL_XML}`, 3);
    expect(result.reasoning).toBe("");
    expect(result.content).toBe("hello ");
    expect(result.tools).toHaveLength(1);
    expect(result.tools[0]?.name).toBe("bash");
  });

  it("treats unterminated reasoning as all-reasoning (vLLM semantics)", () => {
    const result = feedInChunks(makeParser(), "still thinking", 2);
    expect(result.reasoning).toBe("still thinking");
    expect(result.content).toBe("");
  });

  it("emits content when the close marker arrives immediately", () => {
    const result = feedInChunks(makeParser(), "</think>hello", 1);
    expect(result.reasoning).toBe("");
    expect(result.content).toBe("hello");
  });
});

// ---------------------------------------------------------------------------
// T6 — tool call parsing across chunks
// ---------------------------------------------------------------------------
describe("T6 streamed tool calls", () => {
  it("parses XML split at every byte with schema coercion", () => {
    const text = `I will run it.\n${TOOL_XML}`;
    const result = feedInChunks(makeParser(), text, 1);
    expect(result.reasoning).toBe("I will run it.\n");
    expect(result.content).toBe("");
    expect(result.tools).toHaveLength(1);
    const tool = result.tools[0]!;
    expect(tool.name).toBe("bash");
    expect(tool.arguments).toEqual({ command: "cat /etc/hosts", timeout: 30, json: false });
    expect(tool.rawArguments).toBe('{"command":"cat /etc/hosts","timeout":30,"json":false}');
    expect(tool.id).toBe("call_1");
  });

  it("parses multiple <function> blocks inside one <tool_call>", () => {
    const body =
      "<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n" +
      "<function=b>\n<parameter=y>\n2\n</parameter>\n</function>";
    const schemas: Record<string, JSONSchema> = {
      a: { type: "object", properties: { x: { type: "integer" } } },
      b: { type: "object", properties: { y: { type: "integer" } } },
    };
    const calls = parseToolCallBlock(body, schemas, (() => {
      let i = 0;
      return () => `call_${++i}`;
    })());
    expect(calls.map((call) => call.name)).toEqual(["a", "b"]);
    expect(calls.map((call) => call.rawArguments)).toEqual(['{"x":1}', '{"y":2}']);
  });

  it("accepts JSON tool calls as a compatibility fallback", () => {
    const calls = parseToolCallBlock(
      '{"name":"bash","arguments":{"command":"ls","timeout":"5"}}',
      TOOL_SCHEMAS,
      () => "call_json",
    );
    expect(calls[0]?.arguments).toEqual({ command: "ls", timeout: 5 });
  });
});

// ---------------------------------------------------------------------------
// T7 — exact thinking open markers
// ---------------------------------------------------------------------------
describe("T7 thinking open marker variants", () => {
  it("strips the exact <think> open marker", () => {
    for (const input of ["<think>reason</think>content", "<think>only reasoning"]) {
      const result = feedInChunks(makeParser(), input, 1);
      expect(result.reasoning.trim()).toBe(input.endsWith("content") ? "reason" : "only reasoning");
      expect(result.reasoning).not.toContain("<think>");
    }
  });

  it("does not swallow prose that starts with the word Thinking", () => {
    for (const input of ["Thinking hard</think>done", " Thinking hard</think>done"]) {
      const result = feedInChunks(makeParser(), input, 1);
      expect(result.reasoning.trim()).toBe("Thinking hard");
      expect(result.content).toBe("done");
    }
  });
});

// ---------------------------------------------------------------------------
// T8 — schema-aware coercion and errors
// ---------------------------------------------------------------------------
describe("T8 schema-aware parameter coercion", () => {
  it("coerces every JSON type from the XML body", () => {
    const body = [
      "<tool_call>",
      "<function=weather>",
      "<parameter=city>",
      "New",
      "York",
      "</parameter>",
      "<parameter=days>",
      "3",
      "</parameter>",
      "<parameter=ratio>",
      "0.75",
      "</parameter>",
      "<parameter=metric>",
      "true",
      "</parameter>",
      "<parameter=tags>",
      '["a","b"]',
      "</parameter>",
      "<parameter=meta>",
      '{"x":1}',
      "</parameter>",
      "<parameter=nothing>",
      "ignored",
      "</parameter>",
      "</function>",
      "</tool_call>",
    ].join("\n");
    const result = feedInChunks(makeParser(), body, 4);
    expect(result.errors).toEqual([]);
    expect(result.tools[0]?.arguments).toEqual({
      city: "New\nYork",
      days: 3,
      ratio: 0.75,
      metric: true,
      tags: ["a", "b"],
      meta: { x: 1 },
      nothing: null,
    });
  });

  it("keeps raw text when no schema exists", () => {
    const calls = parseToolCallBlock(
      "<function=unknown>\n<parameter=anything>\n42\n</parameter>\n</function>",
      {},
      () => "call_x",
    );
    expect(calls[0]?.arguments).toEqual({ anything: "42" });
  });

  it("emits tool_parse_error for malformed JSON-typed values", () => {
    const result = feedInChunks(
      makeParser(),
      "<tool_call><function=weather><parameter=meta>{x:1}</parameter></function></tool_call>",
      2,
    );
    expect(result.tools).toHaveLength(0);
    expect(result.errors).toHaveLength(1);
    expect(result.errors[0]?.code).toBe("tool_parse_error");
  });

  it("emits tool_parse_error for an unterminated tool call at EOS", () => {
    const result = feedInChunks(makeParser(), "<tool_call><function=bash>", 3);
    expect(result.errors).toHaveLength(1);
    expect(result.errors[0]?.code).toBe("tool_parse_error");
  });
});

// ---------------------------------------------------------------------------
// T9 — sequential calls, implicit reasoning end
// ---------------------------------------------------------------------------
describe("T9 sequential tool calls", () => {
  it("emits content between two tool calls", () => {
    const first = `<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>`;
    const second = `<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n</tool_call>`;
    const result = feedInChunks(makeParser({ thinking: false }), `answer${first}then${second}`, 5);
    expect(result.content).toBe("answerthen");
    expect(result.tools.map((tool) => tool.arguments["command"])).toEqual(["ls", "pwd"]);
    expect(result.tools.map((tool) => tool.id)).toEqual(["call_1", "call_2"]);
  });

  it("treats a tool call as an implicit end of reasoning", () => {
    const result = feedInChunks(makeParser(), `need a file\n${TOOL_XML}`, 7);
    expect(result.reasoning).toBe("need a file\n");
    expect(result.tools).toHaveLength(1);
  });

  it("stops at <|im_end|> without leaking the token", () => {
    const result = feedInChunks(makeParser({ thinking: false }), "hello<|im_end|>ignored", 1);
    expect(result.content).toBe("hello");
    expect(result.ended).toBe(true);
  });
});

// ---------------------------------------------------------------------------
// T10 — UDS engine client
// ---------------------------------------------------------------------------
describe("T10 UDS engine client", () => {
  it("connects, reads meta, multiplexes generate/tok/done across split frames", async () => {
    const mock = await MockEngine.start();
    CLEANUPS.push(() => mock.stop());
    mock.serveMeta({ model_id: "qwen4-test", max_ctx: 4096 });

    const client = new EngineClient({ path: mock.path, autoReconnect: false });
    CLEANUPS.push(() => client.close());
    await client.connect();
    const meta = await client.waitForReady(1000);
    expect(meta.model_id).toBe("qwen4-test");
    expect(meta.max_ctx).toBe(4096);
    expect(client.connected).toBe(true);

    const tokens: string[] = [];
    let done: { tokens?: number; reason: string } | null = null;
    mock.handler = (frame, socket) => {
      if (frame.op !== "generate") return;
      const line = JSON.stringify({
        op: "tok",
        req_id: frame.req_id,
        text: "hello",
        is_prefill_done: true,
        kv_used: 42,
      });
      mock.sendRaw(socket, [line.slice(0, 12), line.slice(12) + "\n"]);
      mock.sendDone(socket, frame.req_id, { tokens: 1 });
    };

    const params: GenerateParams = {
      prompt: "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
      temperature: 0.7,
      top_p: 0.95,
      top_k: 20,
      max_tokens: 16,
      stop: ["<|im_end|>"],
      preserve_thinking: true,
    };
    client.generate("req-1", params, {
      onToken: (frame) => {
        tokens.push(frame.text);
        expect(frame.kv_used).toBe(42);
      },
      onDone: (frame) => {
        done = { tokens: frame.tokens, reason: frame.reason };
      },
    });
    await Bun.sleep(60);

    expect(tokens.join("")).toBe("hello");
    expect(done).not.toBeNull();
    expect(done!.tokens).toBe(1);
    const generate = mock.received.find((frame) => frame.op === "generate");
    expect(generate).toBeDefined();
    expect(generate!.prompt).toBe(params.prompt);
    expect(generate!["preserve_thinking"]).toBe(true);
  });

  it("sends cancel and surfaces engine_disconnected", async () => {
    const mock = await MockEngine.start();
    CLEANUPS.push(() => mock.stop());
    mock.serveMeta();
    const client = new EngineClient({ path: mock.path, autoReconnect: false });
    CLEANUPS.push(() => client.close());
    await client.connect();
    await client.waitForReady(1000);

    const params: GenerateParams = {
      prompt: "p",
      temperature: 0.7,
      top_p: 0.95,
      top_k: 20,
      max_tokens: 8,
      stop: ["<|im_end|>"],
      preserve_thinking: true,
    };

    mock.handler = () => {};
    client.generate("req-cancel", params, {});
    client.cancel("req-cancel");
    await Bun.sleep(30);
    expect(
      mock.received.some((frame) => frame.op === "cancel" && frame.req_id === "req-cancel"),
    ).toBe(true);

    const errors: string[] = [];
    mock.handler = (_frame, socket) => {
      setTimeout(() => socket.end(), 5);
    };
    client.generate("req-drop", params, { onError: (frame) => errors.push(frame.code) });
    await Bun.sleep(80);
    expect(errors).toContain("engine_disconnected");
  });
});
