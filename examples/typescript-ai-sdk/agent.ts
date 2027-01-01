// Run the agent on a few questions, the way production would, with the user's thumbs on each reply.
//   fiden collect --out traces/prod.jsonl        (in another terminal)
//   node agent.ts
import { answer } from "./support.ts";
import { startTracing, stopTracing } from "./tracing.ts";

// Here the "user" gives a thumbs down when an unknown order is said to be on its way.
const thumbs = (reply: string) => (/on its way!/.test(reply) ? 0 : 1);

startTracing();
for (const id of ["1", "2", "3", "4", "7", "8", "9", "1", "2", "12"]) {
  const question = `Where is order ${id}?`;
  console.log(`${question} -> ${await answer(question, { feedback: thumbs })}`);
}
await stopTracing();
