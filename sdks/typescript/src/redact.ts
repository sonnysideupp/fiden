/**
 * Client-side redaction: personal data and secrets replaced with placeholders before a span leaves
 * the process.
 *
 * The patterns, their order and the placeholder format are those of fiden's Python `fiden.redact`
 * (`[privacy] pii` in fiden.toml), so a value redacted here reads the same as one redacted there:
 * `<email_1>`, `<secret_2>`, ... The same value gets the same placeholder throughout one trace, so a
 * reader (or a judge) can still tell that two mentions are the same customer.
 *
 * Pattern matching is a floor, not a guarantee: names and street addresses are not caught. Add your
 * own formats with `patterns: { account: "ACC-\\d{8}" }`.
 */

export const PII_KINDS = ["secret", "email", "card", "ssn", "phone", "ip"] as const;
export type PiiKind = (typeof PII_KINDS)[number];

// Secret-shaped key names: the value after `name=` / `name:` is a secret, whatever it looks like.
const FIELDS =
  "pass(?:word|wd|phrase)?|pwd|secret|client[_-]?secret|api[_-]?key|apikey|access[_-]?key(?:[_-]?id)?" +
  "|secret[_-]?key|private[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|session[_-]?token" +
  "|token|credentials?";

// [pattern, flags]. Python's inline `(?i:...)` groups become the `i` flag on the whole pattern: the
// rest of each such pattern only uses character classes that already take both cases.
const PATTERNS: Record<PiiKind, Array<[string, string]>> = {
  // secrets first (whatever order the kinds are listed in): a key may contain digit runs that look
  // like other kinds, and a URL's password sits right before an `@`
  secret: [
    ["-----BEGIN [A-Z ]*PRIVATE KEY-----[\\s\\S]+?-----END [A-Z ]*PRIVATE KEY-----", ""],
    ["\\b(?:sk|pk|rk)-(?:[a-z]+-)?[A-Za-z0-9_\\-]{16,}", ""],
    ["\\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}", ""], // Stripe API keys
    ["\\bwhsec_[A-Za-z0-9+/=]{16,}", ""], // a Stripe webhook signing secret
    ["\\bAKIA[0-9A-Z]{16}\\b|\\bgh[pousr]_[A-Za-z0-9]{30,}\\b|\\bgithub_pat_[A-Za-z0-9_]{30,}", ""],
    ["\\bglpat-[A-Za-z0-9_\\-]{20,}", ""], // GitLab
    ["\\bxox[abposr]-[A-Za-z0-9-]{10,}|\\bhf_[A-Za-z0-9]{30,}\\b|\\bAIza[0-9A-Za-z_\\-]{35}\\b", ""],
    ["\\beyJ[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,}\\.[A-Za-z0-9_-]{8,}", ""],
    // an Authorization header's credentials, whatever the scheme (Bearer, Basic, Token, ...)
    [
      "\\bauthorization\\b[\"']?\\s*[:=]\\s*[\"']?(?<value>(?:[A-Za-z]+\\s+)?[A-Za-z0-9._~+/\\-]{8,}=*)",
      "i",
    ],
    ["\\bbearer\\s+[A-Za-z0-9._~+/\\-]{16,}=*", "i"],
    // the password in a URL: scheme://user:PASSWORD@host
    ["\\b[A-Za-z][A-Za-z0-9+.\\-]*://[^\\s/:@]+:(?<value>[^\\s/@]+)@", ""],
    // password=..., "api_key": "...", token: ... (a value of 6 characters or more)
    [`\\b(?:${FIELDS})\\b["']?\\s*[:=]\\s*["']?(?<value>[^\\s"',;&<>]{6,})`, "i"],
  ],
  email: [["\\b[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}\\b", ""]],
  card: [["\\b(?:\\d[ \\-]?){12,18}\\d\\b", ""]],
  ssn: [["\\b(?!000|666|9\\d\\d)\\d{3}-(?!00)\\d{2}-(?!0000)\\d{4}\\b", ""]],
  // not inside a longer run of digit groups (a card number that failed Luhn, an id)
  phone: [
    [
      "(?<![\\w.])(?<!\\d[\\s.\\-])(?:\\+\\d{1,3}[\\s.\\-]?)?(?:\\(\\d{2,4}\\)[\\s.\\-]?|\\d{2,4}[\\s.\\-])" +
        "\\d{3,4}[\\s.\\-]?\\d{3,4}(?![\\w.]|[\\s.\\-]\\d)",
      "",
    ],
  ],
  ip: [["\\b(?:(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\.){3}(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)\\b", ""]],
};

function luhn(digits: string): boolean {
  let total = 0;
  let alt = false;
  for (let i = digits.length - 1; i >= 0; i--) {
    let d = digits.charCodeAt(i) - 48;
    if (alt) d = d > 4 ? d * 2 - 9 : d * 2;
    total += d;
    alt = !alt;
  }
  return total % 10 === 0;
}

interface Rule {
  kind: string;
  rx: RegExp;
}

/** Compiled rules for `kinds` (in fiden's order: secrets first) and `patterns` (yours, after them). */
export class RedactionRules {
  readonly rules: readonly Rule[];

  constructor(kinds: readonly string[] = PII_KINDS, patterns: Record<string, string> = {}) {
    const unknown = kinds.filter((k) => !(PII_KINDS as readonly string[]).includes(k));
    if (unknown.length) {
      throw new Error(`unknown redaction kinds ${unknown.join(", ")}; known: ${PII_KINDS.join(", ")}`);
    }
    const rules: Rule[] = [];
    for (const kind of PII_KINDS) {
      if (!kinds.includes(kind)) continue;
      for (const [source, flags] of PATTERNS[kind]) rules.push({ kind, rx: new RegExp(source, flags + "dg") });
    }
    for (const [kind, source] of Object.entries(patterns)) {
      if (!/^[a-z_]+$/.test(kind)) {
        throw new Error(`a redaction pattern's name is lower-case letters and _, not ${JSON.stringify(kind)}`);
      }
      rules.push({ kind, rx: new RegExp(source, "dg") });
    }
    this.rules = rules;
  }

  get empty(): boolean {
    return this.rules.length === 0;
  }
}

/** Replaces sensitive values with stable placeholders (one instance per trace). */
export class Redactor {
  private readonly toPlaceholder = new Map<string, string>();
  private readonly counts = new Map<string, number>();

  constructor(private readonly rules: RedactionRules) {}

  private placeholder(kind: string, value: string): string {
    let ph = this.toPlaceholder.get(value);
    if (ph === undefined) {
      const n = (this.counts.get(kind) ?? 0) + 1;
      this.counts.set(kind, n);
      ph = `<${kind}_${n}>`;
      this.toPlaceholder.set(value, ph);
    }
    return ph;
  }

  redact(text: string): string {
    if (this.rules.empty || text.length === 0) return text;
    for (const rule of this.rules.rules) text = this.apply(rule, text);
    return text;
  }

  private apply({ kind, rx }: Rule, text: string): string {
    let out = "";
    let last = 0;
    rx.lastIndex = 0;
    for (let m = rx.exec(text); m !== null; m = rx.exec(text)) {
      const match = m[0];
      if (match.length === 0) {
        rx.lastIndex++; // a pattern that can match nothing must not loop
        continue;
      }
      let replaced = match;
      const digits = match.replace(/\D/g, "");
      const skip = (kind === "card" && !luhn(digits)) || (kind === "phone" && digits.length < 7);
      if (!skip) {
        const span = m.indices?.groups?.["value"];
        const value = m.groups?.["value"];
        if (span && value !== undefined) {
          // only the value: keep the field's name (`password=<secret_1>`)
          const [a, b] = [span[0] - m.index, span[1] - m.index];
          replaced = match.slice(0, a) + this.placeholder(kind, value) + match.slice(b);
        } else {
          replaced = this.placeholder(kind, match);
        }
      }
      out += text.slice(last, m.index) + replaced;
      last = m.index + match.length;
    }
    return last === 0 ? text : out + text.slice(last);
  }

  /** How many distinct values of each kind were redacted so far. */
  get found(): Record<string, number> {
    return Object.fromEntries(this.counts);
  }
}
