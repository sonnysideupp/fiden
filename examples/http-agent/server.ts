// A TypeScript agent served for fiden's eval, gate and blame, with fiden's SDK (`fiden/server`):
//   GET /health   -> ready
//   POST /replay  -> one run of the agent with the config under test; answers its output and the
//                    tool calls it made (the steps), recorded by fd.tool
// fiden_project.py's fd.http_agent starts it (node server.ts) when nothing answers on the port.
// The same server answers Raindrop Workshop's replays, and fiden's http template at /agent.
import * as fd from "fiden";
import { serve } from "fiden/server";

const PORT = Number(process.env.PORT ?? 61020);
const ORDERS: Record<string, string> = { "1": "shipped", "2": "refunded", "3": "processing" };

const lookupOrder = fd.tool(async function lookupOrder(orderId: string) {
  const status = ORDERS[orderId];
  if (!status) throw new Error(`order ${orderId} not found`);
  return status;
});

// The agent. A real one calls a model with the config's `instructions` and `model`; this scripted one
// follows a rule its instructions can switch on, so a config change visibly changes behaviour.
async function agent(question: string, instructions: string): Promise<string> {
  const orderId = question.match(/order (\d+)/)?.[1];
  if (!orderId) return "Which order do you mean?";
  const status = await lookupOrder(orderId).catch(() => undefined);
  if (!status) {
    // the bug: an unknown order "is on its way", unless the instructions say to admit it
    const admits = /not found|unknown order/i.test(instructions);
    return admits ? `I can't find order ${orderId}.` : `Your order ${orderId} is on its way!`;
  }
  return `Order ${orderId}: ${status}.`;
}

// input: the case's inputs; config: the config under test (agent_config.json, or a candidate's)
const { origin } = await serve(
  (input, config) => agent(String(input["question"] ?? ""), String(config["instructions"] ?? "You are a support agent.")),
  { port: PORT, name: "support-agent" },
);
console.log(`agent server on ${origin}`);
