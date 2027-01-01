// An OpenAI Agents SDK agent, traced into fiden with fiden's SDK: its trace processor records the
// agent, each model call and each tool call, nested under the run.
//   fiden collect --out traces/prod.jsonl        (or fiden ui; in another terminal)
//   node agent.ts
import { run, setTraceProcessors } from "@openai/agents";
import * as fd from "fiden";
import { FidenTracingProcessor } from "fiden/openai-agents";
import { ORDER_IDS, agent, thumbs } from "./refund.ts";

fd.init(); // to fiden collect / fiden ui on 127.0.0.1:4318 (FIDEN_ENDPOINT to change it)
setTraceProcessors([new FidenTracingProcessor()]); // addTraceProcessor keeps OpenAI's dashboard too

// Production traffic, with the user's verdict on each reply.
for (const id of ORDER_IDS) {
  const question = `Please refund order ${id}.`;
  const reply = await fd.trace("refund-agent", { inputs: { question } }, async () => {
    const r = await run(agent, question, { workflowName: "refund-agent" });
    const reply = String(r.finalOutput);
    fd.feedback("thumbs", thumbs(id, reply)); // 0 to 1: the verdict fiden counts failures from
    return reply;
  });
  console.log(`order ${id} -> ${reply}`);
}
await fd.shutdown(); // a short-lived process sends what is queued before it exits
