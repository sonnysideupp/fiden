/**
 * Let fiden run this agent: `fiden eval`, `gate` and `optimize` post each test case to it, with the
 * config they are trying (the http project template: `fiden init --template http`).
 *
 *     FIDEN_TEST_SECRET=<a secret> npx tsx examples/server.ts     # then, in the fiden project:
 *     AGENT_URL=http://127.0.0.1:8000/agent FIDEN_TEST_SECRET=<the same> fiden eval
 */
import * as fd from "fiden";
import { serve } from "fiden/server";

const lookupOrder = fd.tool(async function lookupOrder(orderId: string) {
  return { orderId, status: "shipped" };
});

async function supportAgent(input: Record<string, unknown>, config: Record<string, unknown>) {
  const order = await lookupOrder(String(input["orderId"] ?? ""));
  // the config is what fiden is trying: the system prompt, the model, any knob you expose
  return `${String(config["greeting"] ?? "Hi!")} Order ${order.orderId} has ${order.status}.`;
}

const { url } = await serve(supportAgent, { port: 8000 });
console.log(`fiden can run the agent at ${url}`);
