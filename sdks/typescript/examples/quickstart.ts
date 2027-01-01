/**
 * The 2-minute quickstart: a small support agent, traced. Run `fiden ui` (or `fiden collect`) in one
 * terminal, then this in another:
 *
 *     FIDEN_LIVE=http://127.0.0.1:4318 npx tsx examples/quickstart.ts
 *
 * and watch the run appear in the page as it happens. No model or API key needed: the "model" here is
 * a stub, so you can see the shape of a trace before wiring in a real one.
 */
import * as fd from "fiden";

fd.init({ service: "support-api" }); // to `fiden collect` / `fiden ui` on this machine, by default

const searchHelpCenter = fd.retriever(async function searchHelpCenter(query: string) {
  return [`Returns are accepted within 30 days (matched "${query}").`];
});

const lookupOrder = fd.tool(async function lookupOrder(orderId: string) {
  return { orderId, status: "shipped", carrier: "UPS" };
});

const answer = fd.llm(async function answer(question: string, context: string[]) {
  fd.setAttrs({ model: "stub-model", provider: "stub", usage: { input_tokens: 180, output_tokens: 24 } });
  const reply = `About "${question}": your order has shipped. ${context[0] ?? ""}`;
  for (const word of reply.split(" ")) {
    fd.streamText(`${word} `); // shown live in fiden ui, as a streamed reply would be
    await new Promise((r) => setTimeout(r, 40));
  }
  return reply;
});

const supportAgent = fd.agent(async function supportAgent(question: string, orderId: string) {
  const [docs, order] = await Promise.all([searchHelpCenter(question), lookupOrder(orderId)]);
  return answer(`${question} (order ${order.orderId}: ${order.status})`, docs);
});

const reply = await fd.trace(
  "support",
  { inputs: { question: "Where is my order?" }, user: "customer-123", session: "conversation-9", flags: { new_ranker: true } },
  async () => {
    const r = await supportAgent("Where is my order?", "A-1001");
    fd.feedback("resolved", true); // a score for this run: a user's thumbs up, a check your app makes
    return r;
  },
);
console.log(reply);
await fd.flush();
