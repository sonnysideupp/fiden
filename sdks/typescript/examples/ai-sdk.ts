/**
 * The Vercel AI SDK: every generateText / streamText call, its model calls and the tools it ran.
 *
 *     npm i ai @ai-sdk/openai && OPENAI_API_KEY=... npx tsx examples/ai-sdk.ts
 */
import { generateText, isStepCount, registerTelemetry, tool } from "ai";
import { z } from "zod";
import * as fd from "fiden";
import { fidenTelemetry } from "fiden/ai-sdk";

fd.init();
registerTelemetry(fidenTelemetry());

export async function main(model: Parameters<typeof generateText>[0]["model"]) {
  const result = await fd.trace("support", { user: "customer-123", session: "conversation-9" }, () =>
    generateText({
      model,
      prompt: "Where is order A-1001?",
      stopWhen: isStepCount(3),
      tools: {
        lookupOrder: tool({
          description: "Find an order by id",
          inputSchema: z.object({ orderId: z.string() }),
          execute: async ({ orderId }) => ({ orderId, status: "shipped" }),
        }),
      },
      telemetry: { functionId: "support-agent" },
    }),
  );
  console.log(result.text);
  await fd.flush();
}
