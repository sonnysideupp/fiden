// Run the agent on a few questions, the way production would, with the user's thumbs on each reply,
// traced with fiden's SDK (its Vercel AI SDK integration records the model calls and the tool).
//   fiden collect --out traces/prod.jsonl        (or fiden ui; in another terminal)
//   node agent.ts
import { registerTelemetry } from "ai";
import * as fd from "fiden";
import { fidenTelemetry } from "fiden/ai-sdk";
import { QUESTIONS, reply, thumbs } from "./support.ts";

fd.init(); // to fiden collect / fiden ui on 127.0.0.1:4318 (FIDEN_ENDPOINT to change it)
registerTelemetry(fidenTelemetry());

for (const question of QUESTIONS) {
  // one run: its input and output, the model calls and tool calls inside it, and the user's verdict
  const text = await fd.trace("support-agent", { inputs: { question } }, async () => {
    const text = await reply(question);
    fd.feedback("thumbs", thumbs(text)); // 0 to 1: the verdict fiden counts failures from
    return text;
  });
  console.log(`${question} -> ${text}`);
}
await fd.shutdown(); // a short-lived process sends what is queued before it exits
