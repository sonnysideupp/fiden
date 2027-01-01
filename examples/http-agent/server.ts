// A TypeScript agent served for fiden's eval, gate and blame (and Raindrop Workshop's replays):
//   GET /health   -> what this server runs
//   POST /replay  -> one run of the agent with the config under test; answers its output and steps
// No dependencies: node >= 22.18 runs TypeScript directly (node server.ts).
import { createServer } from "node:http";

const PORT = Number(process.env.PORT ?? 61020);
const ORDERS: Record<string, string> = { "1": "shipped", "2": "refunded", "3": "processing" };

interface Step { kind: "tool" | "llm"; name: string; input: unknown; output?: unknown; error?: string | null }

// The agent. A real one calls a model with `systemPrompt` and `model`; this scripted one follows a
// rule its instructions can switch on, so a config change visibly changes behaviour.
function agent(question: string, systemPrompt: string): { output: string; steps: Step[] } {
  const steps: Step[] = [];
  const orderId = question.match(/order (\d+)/)?.[1];
  if (!orderId) return { output: "Which order do you mean?", steps };
  const status = ORDERS[orderId];
  steps.push({ kind: "tool", name: "lookupOrder", input: { orderId }, output: status ?? null, error: status ? null : `order ${orderId} not found` });
  if (!status) {
    // the bug: an unknown order "is on its way", unless the instructions say to admit it
    const admits = /not found|unknown order/i.test(systemPrompt);
    return { output: admits ? `I can't find order ${orderId}.` : `Your order ${orderId} is on its way!`, steps };
  }
  return { output: `Order ${orderId}: ${status}.`, steps };
}

const server = createServer(async (req, res) => {
  const send = (code: number, body: unknown) => {
    res.writeHead(code, { "content-type": "application/json" });
    res.end(JSON.stringify(body));
  };
  if (req.method === "GET" && req.url === "/health") {
    return send(200, { ok: true, eventName: "support-agent", port: PORT, cwd: process.cwd(), models: ["scripted-model"] });
  }
  if (req.method === "POST" && req.url === "/replay") {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    try {
      const body = JSON.parse(raw);
      const question = body.userMessage ?? body.messages?.at(-1)?.content ?? "";
      const system = body.systemPrompt ?? "You are a support agent.";
      const { output, steps } = agent(String(question), String(system));
      return send(200, { replayId: body.replayRunId, status: "done", output, steps });
    } catch (err) {
      return send(500, { status: "error", message: String(err) });
    }
  }
  send(404, { status: "error", message: `no route ${req.method} ${req.url}` });
});

server.listen(PORT, "127.0.0.1", () => console.log(`agent server on http://127.0.0.1:${PORT}`));
