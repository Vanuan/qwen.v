/**
 * Live HUD demo with no GPU and no engine binary.
 *
 *   bun run demo
 *   open http://127.0.0.1:8000/hud
 *
 * A fake engine emits a thinking trace, content and a tool call every few
 * seconds so the sparkline, phase pill and TTFT panel have something to show.
 */

import { createGateway } from "../src/server";
import { FakeEngine } from "../tests/helpers/mock-engine";

const REASONING = "The user wants the host table. I should read /etc/hosts.";
const CONTENT = "\nI'll check the host table.";
const TOOL =
  "\n<tool_call>\n<function=bash>\n<parameter=command>\ncat /etc/hosts\n</parameter>\n" +
  "<parameter=timeout>\n30\n</parameter>\n<parameter=json>\nfalse\n</parameter>\n" +
  "</function>\n</tool_call>";

const engine = new FakeEngine(
  async (reqId, _params, handlers) => {
    const chunks = [REASONING, "</think>", CONTENT, TOOL];
    let tokens = 0;
    for (const text of chunks) {
      tokens += Math.max(1, Math.ceil(text.length / 4));
      handlers.onToken?.({
        op: "tok",
        req_id: reqId,
        text,
        is_prefill_done: true,
        kv_used: 640,
        kv_hit_pct: 87.5,
      });
      await Bun.sleep(220);
    }
    handlers.onDone?.({
      op: "done",
      req_id: reqId,
      reason: "stop",
      tokens,
      prompt_tokens: 1180,
      elapsed_ms: 1100,
    });
  },
  { model_id: "qwen4-35b-a3b", quant: "IQ3_XXS", max_ctx: 8192, engine_version: "demo" },
);

const gateway = await createGateway({
  engine,
  port: Number(process.env["QWEN4_PORT"] ?? 8000),
  hostname: process.env["QWEN4_HOST"] ?? "127.0.0.1",
  // The demo is intentionally unauthenticated; remove this to exercise auth.
  apiKey: "",
});

console.log(`qwen4 harness demo`);
console.log(`  HUD:    ${gateway.url}/hud`);
console.log(`  OpenAI: ${gateway.url}/v1`);
console.log(`  press Ctrl+C to stop`);

let stopped = false;
async function pulse(): Promise<void> {
  while (!stopped) {
    try {
      const response = await fetch(`${gateway.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "qwen4-35b-a3b",
          messages: [{ role: "user", content: "demo turn" }],
          tools: [
            {
              type: "function",
              function: {
                name: "bash",
                parameters: {
                  type: "object",
                  properties: {
                    command: { type: "string" },
                    timeout: { type: "integer" },
                    json: { type: "boolean" },
                  },
                },
              },
            },
          ],
          stream: true,
        }),
      });
      await response.text();
    } catch (err) {
      console.error("demo request failed:", err);
    }
    await Bun.sleep(3000);
  }
}

void pulse();

const shutdown = async (): Promise<void> => {
  if (stopped) return;
  stopped = true;
  await gateway.stop();
  process.exit(0);
};
process.on("SIGINT", () => void shutdown());
process.on("SIGTERM", () => void shutdown());
