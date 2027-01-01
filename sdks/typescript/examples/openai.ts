/**
 * The OpenAI and Anthropic SDKs: wrap the client once; every call is a span (streamed ones too).
 *
 *     OPENAI_API_KEY=... ANTHROPIC_API_KEY=... npx tsx examples/openai.ts
 */
import Anthropic from "@anthropic-ai/sdk";
import OpenAI from "openai";
import * as fd from "fiden";
import { wrapAnthropic } from "fiden/anthropic";
import { wrapOpenAI } from "fiden/openai";

fd.init();
const openai = wrapOpenAI(new OpenAI());
const anthropic = wrapAnthropic(new Anthropic());

export async function main() {
  await fd.trace("compare", { inputs: { question: "One word for fast?" } }, async () => {
    const stream = await openai.chat.completions.create({
      model: "gpt-4o-mini",
      messages: [{ role: "user", content: "One word for fast?" }],
      stream: true,
    });
    for await (const chunk of stream) process.stdout.write(chunk.choices[0]?.delta.content ?? "");
    const m = await anthropic.messages.create({ model: "claude-haiku-4-5", max_tokens: 20, messages: [{ role: "user", content: "One word for fast?" }] });
    console.log("\n", m.content);
  });
  await fd.flush();
}
