import type { Model } from "@mariozechner/pi-ai";
import {
  BorderedLoader,
  createAgentSession,
  DefaultResourceLoader,
  getAgentDir,
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  SessionManager,
  SettingsManager,
} from "@mariozechner/pi-coding-agent";
import {
  Editor,
  type EditorTheme,
  fuzzyFilter,
  Key,
  matchesKey,
  truncateToWidth,
  type AutocompleteItem,
  wrapTextWithAnsi,
} from "@mariozechner/pi-tui";

type ThinkingLevel = "off" | "minimal" | "low" | "medium" | "high" | "xhigh";
type QuestionsHelperState = {
  helperModel?: string;
  helperThinking: ThinkingLevel;
  autoOpen: boolean;
};

type ContextPair = {
  lastUserPrompt: string;
  lastAssistantReply: string;
};

type DraftOption = {
  text: string;
  recommended?: boolean;
  recommendationReason?: string;
};

type DraftQuestion = {
  id: string;
  question: string;
  context?: string;
  options?: DraftOption[];
};

type DraftAnswer = {
  questionId: string;
  question: string;
  answer: string;
  skipped: boolean;
};

type TokenUsage = {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
  total: number;
};

type HelperRunResult = {
  text: string;
  tokens?: TokenUsage;
  cost?: number;
};

type HelperRunMetadata = {
  model: string;
  thinking: ThinkingLevel;
  usage?: string;
  cost?: string;
};

type HelperSessionLike = {
  abort?: () => Promise<void> | void;
};

type ModelInfo = {
  provider: string;
  id: string;
  name?: string;
  reasoning?: boolean;
};

type ModelRegistryLike = {
  find: (provider: string, modelId: string) => unknown;
  getAvailable?: () => Promise<unknown[]> | unknown[];
  getAll?: () => unknown[];
};

type ResolvedHelperModel = {
  model?: unknown;
  info?: ModelInfo;
};

type LoaderResult<T> =
  | { status: "ok"; value: T }
  | { status: "cancelled" }
  | { status: "error"; error: unknown };

const COMMAND = "questions-helper";
const STATE_ENTRY = "questions-helper:state";
const STATUS_KEY = "questions-helper";
const DEFAULT_THINKING: ThinkingLevel = "off";
const CONFIG_TEST_PROMPT = "Reply with exactly OK and nothing else.";
const ROOT_COMMAND_OPTIONS = [
  "status",
  "help",
  "model",
  "thinking",
  "auto",
] as const;
const AUTO_OPEN_OPTIONS = ["on", "off"] as const;
const THINKING_LEVEL_OPTIONS = ["off", "minimal", "low", "medium", "high", "xhigh"] as const;
const AUTO_HELPER_MODEL_CANDIDATES = [
  "haiku",
  "gpt-5.4-mini",
  "gpt-5-mini",
  "gpt-5-nano",
  "gpt-4.1-mini",
  "gemini-2.5-flash",
  "gemini-flash",
  "flash",
  "mini",
  "nano",
] as const;
const AUTO_HELPER_MODEL_CANDIDATES_BY_PROVIDER: Record<string, readonly string[]> = {
  anthropic: ["haiku"],
  openai: ["gpt-5.4-mini", "gpt-5-mini", "gpt-5-nano", "gpt-4.1-mini"],
  "openai-codex": ["gpt-5.4-mini", "gpt-5-mini", "gpt-5-nano", "gpt-4.1-mini"],
  google: ["gemini-2.5-flash", "gemini-flash", "flash"],
};

const QUESTION_EXTRACTOR_SYSTEM_PROMPT = [
  "# Questions Helper: Question Extractor",
  "",
  "You extract questions and explicit requests for user input from an assistant reply.",
  "",
  "Rules:",
  "- Preserve the assistant's question wording exactly where possible.",
  "- Keep questions in the order they appear.",
  "- Include explicit requests for choices, preferences, missing details, confirmations, or user-provided information.",
  "- Do not answer the questions.",
  "- Do not summarize the whole assistant reply.",
  "- Do not invent questions.",
  "- If one sentence contains multiple distinct questions, split them into separate entries.",
  "- Include options when the assistant gives alternatives or recommends a concrete answer.",
  "- Do not create generic alternatives yourself. Do not add yes/no options unless yes/no choices are explicit.",
  "- Mark an option as recommended when the assistant indicates it recommends, suggests, prefers, or would choose that answer.",
  "- Recommendations may appear near the question or later in the reply, including at the end.",
  "- Include a recommendation reason only when the assistant provides one.",
  "- If there are no questions requiring user input, return an empty array.",
  "- Return only the required marker-delimited JSON.",
].join("\n");

let completionCtx: ExtensionContext | undefined;

function splitArgs(input: string): string[] {
  return input.trim().split(/\s+/).filter(Boolean);
}

function normalizeCommand(value: string): string {
  return value.trim().toLowerCase();
}

function isThinkingLevel(value: string): value is ThinkingLevel {
  return THINKING_LEVEL_OPTIONS.includes(value as ThinkingLevel);
}

function extractTextContent(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";

  return content
    .map((block) => {
      if (!block || typeof block !== "object") return "";
      const candidate = block as { type?: string; text?: unknown };
      return candidate.type === "text" && typeof candidate.text === "string" ? candidate.text : "";
    })
    .filter(Boolean)
    .join("\n")
    .trim();
}

function findLastUserAndAssistant(ctx: ExtensionContext): ContextPair | undefined {
  const branch = ctx.sessionManager.getBranch() as Array<{
    type?: string;
    message?: { role?: string; content?: unknown; stopReason?: string };
  }>;

  let assistantIndex = -1;
  let lastAssistantReply = "";

  for (let index = branch.length - 1; index >= 0; index -= 1) {
    const entry = branch[index];
    if (entry?.type !== "message") continue;
    if (entry.message?.role !== "assistant") continue;

    const text = extractTextContent(entry.message.content);
    if (!text) continue;

    assistantIndex = index;
    lastAssistantReply = text;
    break;
  }

  if (assistantIndex < 0 || !lastAssistantReply) return undefined;

  for (let index = assistantIndex - 1; index >= 0; index -= 1) {
    const entry = branch[index];
    if (entry?.type !== "message") continue;
    if (entry.message?.role !== "user") continue;

    const text = extractTextContent(entry.message.content);
    if (text) {
      return {
        lastUserPrompt: text,
        lastAssistantReply,
      };
    }
  }

  return undefined;
}

function getLastAssistantMessageText(messages: Array<{ role?: string; content?: unknown }>): string {
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.role !== "assistant") continue;
    const text = extractTextContent(message.content);
    if (text) return text;
  }
  return "";
}

/**
 * Deterministic, LLM-free question detection.
 *
 * questionCount: lines ending with "?" (after trimming trailing whitespace).
 * hasAlternatives: at least two list items that look like options
 *   (e.g. "- a) …", "b) …", "1. …", "2. …").
 */
function detectQuestions(text: string): { questionCount: number; hasAlternatives: boolean } {
  let questionCount = 0;
  let optionCount = 0;

  const lines = text.split("\n");
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;

    // Strip trailing markdown emphasis/formatting (e.g. "**…?**") before
    // checking for a trailing question mark.
    const content = line.replace(/[`*_~#>"')\]}]+\s*$/, "").trim();
    if (content.endsWith("?")) {
      questionCount += 1;
    }

    const optionPattern =
      /^[-*•]?\s*(?:[a-zA-Z]|\([a-zA-Z]\))[).]\s*\S/;
    const numberPattern = /^[-*•]?\s*\d+[).]\s*\S/;
    if (optionPattern.test(line) || numberPattern.test(line)) {
      optionCount += 1;
    }
  }

  return {
    questionCount,
    hasAlternatives: optionCount >= 2,
  };
}

function shouldAutoOpen(text: string): boolean {
  const { questionCount, hasAlternatives } = detectQuestions(text);
  return questionCount >= 2 || (questionCount >= 1 && hasAlternatives);
}

function readState(ctx: ExtensionContext): QuestionsHelperState {
  let state: QuestionsHelperState = {
    helperModel: undefined,
    helperThinking: DEFAULT_THINKING,
    autoOpen: true,
  };

  const branch = ctx.sessionManager.getBranch() as Array<{
    type?: string;
    customType?: string;
    data?: unknown;
  }>;

  for (const entry of branch) {
    if (entry.type !== "custom" || entry.customType !== STATE_ENTRY) continue;
    const data = entry.data as Partial<QuestionsHelperState> | undefined;

    if (typeof data?.helperModel === "string" && data.helperModel.trim()) {
      state = {
        ...state,
        helperModel: data.helperModel.trim() === "auto" ? undefined : data.helperModel.trim(),
      };
    }
    if (typeof data?.helperThinking === "string" && isThinkingLevel(data.helperThinking)) {
      state = { ...state, helperThinking: data.helperThinking };
    }
    if (typeof data?.autoOpen === "boolean") {
      state = { ...state, autoOpen: data.autoOpen };
    }
  }

  return state;
}

function persistState(pi: ExtensionAPI, state: QuestionsHelperState): void {
  pi.appendEntry(STATE_ENTRY, {
    ...state,
    helperModel: state.helperModel ?? "auto",
  });
}

function updateStatus(
  ctx: ExtensionContext | undefined,
  helperModel: string | undefined,
  busy: boolean,
): void {
  if (!ctx?.hasUI) return;

  if (busy) {
    ctx.ui.setStatus(STATUS_KEY, ctx.ui.theme.fg("warning", "QH:working"));
    return;
  }

  ctx.ui.setStatus(
    STATUS_KEY,
    ctx.ui.theme.fg("accent", `QH:${helperModel ? "custom" : "auto"}`),
  );
}

function formatStatusText(state: QuestionsHelperState): string {
  return `questions-helper: model=${state.helperModel ?? "auto"}, thinking=${state.helperThinking}, auto=${state.autoOpen ? "on" : "off"}`;
}

function buildHelpText(state: QuestionsHelperState): string {
  return [
    "Usage:",
    `  /${COMMAND}`,
    `  /${COMMAND} status`,
    `  /${COMMAND} help`,
    `  /${COMMAND} model`,
    `  /${COMMAND} model auto`,
    `  /${COMMAND} model <model-pattern>`,
    `  /${COMMAND} thinking off|minimal|low|medium|high|xhigh`,
    `  /${COMMAND} auto on|off`,
    "",
    `Current helper model: ${state.helperModel ?? "auto"}`,
    `Current helper thinking: ${state.helperThinking}`,
    `Auto-open: ${state.autoOpen ? "on" : "off"}`,
    "",
    "Auto-open: after the agent settles, a deterministic (LLM-free) check opens the helper when the reply contains at least two questions, or one question with alternatives.",
    "The helper inserts the exact extracted questions and your answers into the prompt editor.",
    "The helper uses isolated in-memory sessions with no tools, extensions, skills, prompt templates, or context files.",
    "The prepared reply is only loaded into the editor; it is not submitted automatically.",
  ].join("\n");
}

function formatTokenUsage(tokens: TokenUsage | undefined): string | undefined {
  if (!tokens) return undefined;
  const parts = [`${tokens.input.toLocaleString()} in`, `${tokens.output.toLocaleString()} out`];
  if (tokens.cacheRead > 0) parts.push(`${tokens.cacheRead.toLocaleString()} cache read`);
  if (tokens.cacheWrite > 0) parts.push(`${tokens.cacheWrite.toLocaleString()} cache write`);
  parts.push(`${tokens.total.toLocaleString()} total`);
  return parts.join(" · ");
}

function formatCost(cost: number | undefined): string | undefined {
  if (cost == null || cost <= 0) return undefined;
  return `$${cost.toFixed(4)}`;
}

async function getAvailableModels(ctx: ExtensionContext): Promise<ModelInfo[]> {
  const registry = ctx.modelRegistry as ModelRegistryLike;

  if (typeof registry.getAvailable === "function") {
    const models = await Promise.resolve(registry.getAvailable());
    if (Array.isArray(models) && models.length > 0) return models as ModelInfo[];
  }

  if (typeof registry.getAll === "function") {
    const models = registry.getAll();
    return Array.isArray(models) ? (models as ModelInfo[]) : [];
  }

  return [];
}

function toCanonicalModelId(info: ModelInfo): string {
  return `${info.provider}/${info.id}`;
}

function formatModelLabel(model: { name?: string; provider?: string; id?: string } | undefined): string {
  if (!model) return "current session model";
  if (model.name) return model.name;
  if (model.provider && model.id) return `${model.provider}/${model.id}`;
  return model.id ?? "current session model";
}

function scoreModelMatch(query: string, model: ModelInfo): number {
  const normalizedQuery = query.toLowerCase();
  const canonical = `${model.provider}/${model.id}`.toLowerCase();
  const id = model.id.toLowerCase();
  const name = model.name?.toLowerCase() ?? "";

  if (normalizedQuery === canonical || normalizedQuery === id) return 100;
  if (canonical.includes(normalizedQuery) || id.includes(normalizedQuery)) return 75;
  if (name.includes(normalizedQuery)) return 60;

  const parts = normalizedQuery.split(/[\s\-/]+/).filter(Boolean);
  if (parts.length > 0 && parts.every((part) => canonical.includes(part) || name.includes(part))) return 40;

  return 0;
}

async function resolveModelPattern(
  ctx: ExtensionContext,
  input: string,
): Promise<ResolvedHelperModel | undefined> {
  const normalizedInput = input.trim();
  if (!normalizedInput) return undefined;

  const registry = ctx.modelRegistry as ModelRegistryLike;
  const availableModels = await getAvailableModels(ctx);
  if (availableModels.length === 0) return undefined;

  let bestMatch: ModelInfo | undefined;
  let bestScore = 0;

  for (const model of availableModels) {
    const score = scoreModelMatch(normalizedInput, model);
    if (score > bestScore) {
      bestScore = score;
      bestMatch = model;
    }
  }

  if (!bestMatch || bestScore <= 0) return undefined;

  return {
    model: registry.find(bestMatch.provider, bestMatch.id) ?? bestMatch,
    info: bestMatch,
  };
}

function getAutoModelCandidates(ctx: ExtensionContext): string[] {
  const provider = ctx.model?.provider?.toLowerCase();
  const providerCandidates = provider ? AUTO_HELPER_MODEL_CANDIDATES_BY_PROVIDER[provider] ?? [] : [];
  return Array.from(new Set([...providerCandidates, ...AUTO_HELPER_MODEL_CANDIDATES]));
}

async function resolveHelperModel(
  ctx: ExtensionContext,
  helperModel: string | undefined,
): Promise<ResolvedHelperModel | undefined> {
  if (helperModel) {
    const explicit = await resolveModelPattern(ctx, helperModel);
    if (explicit) return explicit;
  }

  for (const candidate of getAutoModelCandidates(ctx)) {
    const resolved = await resolveModelPattern(ctx, candidate);
    if (resolved) return resolved;
  }

  if (!ctx.model) return undefined;
  return {
    model: ctx.model,
    info: {
      provider: ctx.model.provider,
      id: ctx.model.id,
      name: ctx.model.name,
      reasoning: ctx.model.reasoning,
    },
  };
}

function normalizeThinking(thinking: ThinkingLevel, resolvedModel: ResolvedHelperModel | undefined): ThinkingLevel {
  if (thinking === "off") return "off";
  if (resolvedModel?.info?.reasoning === false) return "off";
  return thinking;
}

async function getModelCommandCompletions(modelPrefix: string): Promise<AutocompleteItem[] | null> {
  const items: AutocompleteItem[] = [{ value: "model auto", label: "model auto" }];
  if (!completionCtx) return items;

  const models = await getAvailableModels(completionCtx);
  if (models.length === 0) return items;

  const filtered = fuzzyFilter(models, modelPrefix, (model) => {
    const canonical = toCanonicalModelId(model);
    return `${model.id} ${model.provider} ${model.name ?? ""} ${canonical}`;
  });

  if (filtered.length === 0) return items;

  const seen = new Set<string>();
  const modelItems = filtered
    .map((model) => {
      const canonical = toCanonicalModelId(model);
      const description = model.name ? `${model.provider} — ${model.name}` : model.provider;
      return {
        value: `model ${canonical}`,
        label: model.id,
        description,
      } satisfies AutocompleteItem;
    })
    .filter((item) => {
      if (seen.has(item.value)) return false;
      seen.add(item.value);
      return true;
    });

  return [...items, ...modelItems];
}

async function getCommandCompletions(prefix: string): Promise<AutocompleteItem[] | null> {
  const trimmed = prefix.replace(/^\s+/, "");
  const hasTrailingSpace = /\s$/.test(trimmed);
  const tokens = splitArgs(trimmed);

  if (tokens.length === 0) {
    return ROOT_COMMAND_OPTIONS.map((value) => ({ value, label: value }));
  }

  if (tokens.length === 1 && !hasTrailingSpace) {
    const values = ROOT_COMMAND_OPTIONS.filter((value) => value.startsWith(tokens[0]!));
    if (values.length === 0) return null;
    return values.map((value) => ({ value, label: value }));
  }

  if (tokens.length > 2) return null;

  if (tokens[0] === "thinking") {
    const levelPrefix = hasTrailingSpace ? "" : (tokens[1] ?? "");
    const values = THINKING_LEVEL_OPTIONS
      .filter((value) => value.startsWith(levelPrefix))
      .map((value) => ({ value: `thinking ${value}`, label: `thinking ${value}` }));
    return values.length > 0 ? values : null;
  }

  if (tokens[0] === "auto") {
    const valuePrefix = hasTrailingSpace ? "" : (tokens[1] ?? "");
    const values = AUTO_OPEN_OPTIONS
      .filter((value) => value.startsWith(valuePrefix))
      .map((value) => ({ value: `auto ${value}`, label: `auto ${value}` }));
    return values.length > 0 ? values : null;
  }

  if (tokens[0] === "model") {
    return await getModelCommandCompletions(hasTrailingSpace ? "" : (tokens[1] ?? ""));
  }

  return null;
}

function buildQuestionExtractionPrompt(context: ContextPair, strict = false): string {
  return [
    strict
      ? "STRICT MODE: You previously returned invalid JSON. Output NOTHING but the marker-delimited JSON array below — no prose, no explanations, no markdown code fences, no comments."
      : "Extract questions the user should answer from the assistant reply.",
    "Use the previous user prompt only as context for understanding references.",
    "",
    "Return exactly this format:",
    "QUESTIONS_JSON_START",
    "[",
    "  {",
    "    \"id\": \"q1\",",
    "    \"question\": \"exact question text\",",
    "    \"context\": \"short exact surrounding context if useful\",",
    "    \"options\": [",
    "      {",
    "        \"text\": \"exact alternative text only when explicitly present or clearly implied\",",
    "        \"recommended\": true,",
    "        \"recommendationReason\": \"reason only for a recommended option; omit otherwise\"",
    "      }",
    "    ]",
    "  }",
    "]",
    "QUESTIONS_JSON_END",
    "",
    "Schema notes:",
    "- Follow the system rules for options and recommendations.",
    "- Inspect the entire assistant reply; recommendations may appear at the end instead of near the question.",
    "- Omit options for open-ended questions unless the assistant recommends a concrete answer.",
    "- Omit recommendationReason unless the assistant gave a reason for the recommended choice.",
    "- Return ONLY the marker-delimited JSON array; no prose outside the markers and no markdown code fences.",
    "- The JSON must be strictly valid: escape newlines as \\n, tabs as \\t, and double quotes as \\\" inside string values; never use trailing commas.",
    "",
    "PREVIOUS_USER_PROMPT_START",
    context.lastUserPrompt,
    "PREVIOUS_USER_PROMPT_END",
    "",
    "ASSISTANT_REPLY_START",
    context.lastAssistantReply,
    "ASSISTANT_REPLY_END",
  ].join("\n");
}

function extractMarkerBlock(text: string, start: string, end: string): string | undefined {
  const pattern = new RegExp(`${start}\\s*([\\s\\S]*?)\\s*${end}`, "i");
  return text.match(pattern)?.[1]?.trim();
}

function extractBalancedBlock(text: string, open: string, close: string): string | undefined {
  const start = text.indexOf(open);
  if (start < 0) return undefined;

  let depth = 0;
  let inString = false;
  let escaped = false;

  for (let i = start; i < text.length; i += 1) {
    const ch = text[i]!;

    if (inString) {
      if (escaped) {
        escaped = false;
        continue;
      }
      if (ch === "\\") {
        escaped = true;
        continue;
      }
      if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
      continue;
    }
    if (ch === open) {
      depth += 1;
      continue;
    }
    if (ch === close) {
      depth -= 1;
      if (depth === 0) {
        return text.slice(start, i + 1);
      }
    }
  }

  return undefined;
}

function extractJsonBlock(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return trimmed;

  const marked = extractMarkerBlock(text, "QUESTIONS_JSON_START", "QUESTIONS_JSON_END");
  if (marked) return marked.trim();

  const array = extractBalancedBlock(trimmed, "[", "]");
  if (array !== undefined) return array;

  const object = extractBalancedBlock(trimmed, "{", "}");
  if (object !== undefined) return object;

  return trimmed;
}

function repairJsonText(text: string): string {
  let out = "";
  let inString = false;
  let escaped = false;

  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i]!;

    if (inString) {
      if (escaped) {
        out += ch;
        escaped = false;
        continue;
      }
      if (ch === "\\") {
        out += ch;
        escaped = true;
        continue;
      }
      if (ch === '"') {
        // Decide whether this quote closes the string or is an unescaped
        // quote inside the value. If the next non-whitespace character is a
        // structural delimiter (or end of input), the quote terminates the
        // string. Otherwise it is content and must be escaped.
        let j = i + 1;
        while (j < text.length && (text[j] === " " || text[j] === "\t" || text[j] === "\r" || text[j] === "\n")) {
          j += 1;
        }
        const next = text[j];
        if (next === undefined || next === ":" || next === "," || next === "}" || next === "]") {
          out += ch;
          inString = false;
        } else {
          out += '\\"';
        }
        continue;
      }
      if (ch === "\n") {
        out += "\\n";
        continue;
      }
      if (ch === "\r") {
        out += "\\r";
        continue;
      }
      if (ch === "\t") {
        out += "\\t";
        continue;
      }
      out += ch;
      continue;
    }

    if (ch === '"') {
      out += ch;
      inString = true;
      continue;
    }

    if (ch === ",") {
      let j = i + 1;
      while (j < text.length && (text[j] === " " || text[j] === "\t" || text[j] === "\n" || text[j] === "\r")) {
        j += 1;
      }
      if (text[j] === "}" || text[j] === "]") {
        continue;
      }
    }

    out += ch;
  }

  return out;
}

function parseJsonLenient(text: string): unknown {
  const cleaned = text
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  try {
    return JSON.parse(cleaned);
  } catch {
    return JSON.parse(repairJsonText(cleaned));
  }
}

function nonEmptyString(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() ? value.trim() : undefined;
}

function booleanish(value: unknown): boolean {
  if (value === true) return true;
  if (typeof value !== "string") return false;
  return ["true", "yes", "recommended"].includes(value.trim().toLowerCase());
}

function normalizeOptionText(value: string): string {
  return value.toLowerCase().replace(/\s+/g, " ").trim();
}

function parseDraftOptions(options: unknown): DraftOption[] | undefined {
  if (!Array.isArray(options)) return undefined;

  const parsed = options
    .map((option): DraftOption | undefined => {
      if (typeof option === "string") {
        const text = option.trim();
        return text ? { text } : undefined;
      }
      if (!option || typeof option !== "object") return undefined;

      const candidate = option as {
        text?: unknown;
        value?: unknown;
        option?: unknown;
        answer?: unknown;
        recommended?: unknown;
        recommendationReason?: unknown;
        recommendedReason?: unknown;
        reason?: unknown;
      };
      const text =
        nonEmptyString(candidate.text) ??
        nonEmptyString(candidate.value) ??
        nonEmptyString(candidate.option) ??
        nonEmptyString(candidate.answer);
      if (!text) return undefined;

      const recommendationReason =
        nonEmptyString(candidate.recommendationReason) ??
        nonEmptyString(candidate.recommendedReason) ??
        nonEmptyString(candidate.reason);

      return {
        text,
        recommended: booleanish(candidate.recommended) || undefined,
        recommendationReason,
      };
    })
    .filter((option): option is DraftOption => option !== undefined);

  return parsed.length > 0 ? parsed : undefined;
}

function parseRecommendationIndex(value: unknown, optionCount: number): number | undefined {
  const numericValue = typeof value === "number" ? value : typeof value === "string" ? Number.parseInt(value, 10) : NaN;
  if (!Number.isInteger(numericValue)) return undefined;

  const oneBasedIndex = numericValue - 1;
  if (oneBasedIndex >= 0 && oneBasedIndex < optionCount) return oneBasedIndex;
  if (numericValue >= 0 && numericValue < optionCount) return numericValue;
  return undefined;
}

function applyQuestionLevelRecommendation(options: DraftOption[] | undefined, candidate: {
  recommendedOption?: unknown;
  recommendedAnswer?: unknown;
  recommendedOptionIndex?: unknown;
  recommendationReason?: unknown;
  recommendedReason?: unknown;
}): DraftOption[] | undefined {
  const reason = nonEmptyString(candidate.recommendationReason) ?? nonEmptyString(candidate.recommendedReason);
  const recommendedText = nonEmptyString(candidate.recommendedOption) ?? nonEmptyString(candidate.recommendedAnswer);

  if (!options?.length) {
    return recommendedText
      ? [{ text: recommendedText, recommended: true, recommendationReason: reason }]
      : options;
  }

  const hasRecommendedOption = options.some((option) => option.recommended);
  let recommendedIndex = hasRecommendedOption
    ? undefined
    : parseRecommendationIndex(candidate.recommendedOptionIndex, options.length);

  if (recommendedIndex === undefined && !hasRecommendedOption) {
    const normalizedRecommendation = recommendedText ? normalizeOptionText(recommendedText) : undefined;
    if (normalizedRecommendation) {
      recommendedIndex = options.findIndex((option) => normalizeOptionText(option.text) === normalizedRecommendation);
    }
  }

  return options.map((option, index) => {
    const recommended = option.recommended || index === recommendedIndex;
    return {
      ...option,
      recommended: recommended || undefined,
      recommendationReason: recommended ? option.recommendationReason ?? reason : option.recommendationReason,
    };
  });
}

function parseQuestions(text: string): DraftQuestion[] {
  const jsonText = extractJsonBlock(text);

  let parsed: unknown;
  try {
    parsed = parseJsonLenient(jsonText);
  } catch (error) {
    const cause = error instanceof Error ? error.message : String(error);
    throw new Error(`question extractor returned invalid JSON (${cause})`, { cause: error });
  }

  if (!Array.isArray(parsed)) {
    throw new Error("question extractor returned JSON that is not an array");
  }

  return parsed
    .map((item, index): DraftQuestion | undefined => {
      if (!item || typeof item !== "object") return undefined;
      const candidate = item as {
        id?: unknown;
        question?: unknown;
        context?: unknown;
        options?: unknown;
        recommendedOption?: unknown;
        recommendedAnswer?: unknown;
        recommendedOptionIndex?: unknown;
        recommendationReason?: unknown;
        recommendedReason?: unknown;
      };
      if (typeof candidate.question !== "string" || !candidate.question.trim()) return undefined;

      const options = applyQuestionLevelRecommendation(parseDraftOptions(candidate.options), candidate);

      return {
        id: typeof candidate.id === "string" && candidate.id.trim() ? candidate.id.trim() : `q${index + 1}`,
        question: candidate.question.trim(),
        context: typeof candidate.context === "string" && candidate.context.trim() ? candidate.context.trim() : undefined,
        options,
      };
    })
    .filter((question): question is DraftQuestion => question !== undefined);
}

function formatQaDraft(questions: DraftQuestion[], answers: DraftAnswer[]): string {
  const lines = ["Here are my answers to your questions:", ""];

  answers.forEach((answer, index) => {
    lines.push(`${index + 1}. ${answer.question}`);
    lines.push("Answer:");
    lines.push(answer.skipped ? "(No answer provided.)" : answer.answer);
    if (index < answers.length - 1) lines.push("");
  });

  return lines.join("\n");
}

async function runHelperSession(
  ctx: ExtensionContext,
  systemPrompt: string,
  prompt: string,
  model: Model<any> | undefined,
  thinkingLevel: ThinkingLevel,
  onSession?: (session: HelperSessionLike) => void,
): Promise<HelperRunResult> {
  const agentDir = getAgentDir();
  const settingsManager = SettingsManager.create(ctx.cwd, agentDir);
  const resourceLoader = new DefaultResourceLoader({
    cwd: ctx.cwd,
    agentDir,
    settingsManager,
    noExtensions: true,
    noSkills: true,
    noPromptTemplates: true,
    noThemes: true,
    noContextFiles: true,
    systemPromptOverride: () => systemPrompt,
    appendSystemPromptOverride: () => [],
  });
  await resourceLoader.reload();

  const { session } = await createAgentSession({
    cwd: ctx.cwd,
    agentDir,
    modelRegistry: ctx.modelRegistry,
    model,
    thinkingLevel,
    noTools: "all",
    tools: [],
    resourceLoader,
    sessionManager: SessionManager.inMemory(ctx.cwd),
    settingsManager,
  });

  onSession?.(session as HelperSessionLike);

  try {
    await session.prompt(prompt);
    const stats = typeof (session as any).getSessionStats === "function" ? (session as any).getSessionStats() : undefined;
    return {
      text: getLastAssistantMessageText(session.messages),
      tokens: stats
        ? {
          input: stats.tokens.input,
          output: stats.tokens.output,
          cacheRead: stats.tokens.cacheRead,
          cacheWrite: stats.tokens.cacheWrite,
          total: stats.tokens.total,
        }
        : undefined,
      cost: stats?.cost,
    };
  } finally {
    session.dispose();
  }
}

async function runWithLoader<T>(
  ctx: ExtensionContext,
  title: string,
  work: (onSession: (session: HelperSessionLike) => void) => Promise<T>,
): Promise<LoaderResult<T>> {
  if (!ctx.hasUI) {
    try {
      return { status: "ok", value: await work(() => { }) };
    } catch (error) {
      return { status: "error", error };
    }
  }

  return await ctx.ui.custom<LoaderResult<T>>((tui, theme, _kb, done) => {
    const loader = new BorderedLoader(tui, theme, title);
    let settled = false;
    let helperSession: HelperSessionLike | undefined;

    const finish = (result: LoaderResult<T>) => {
      if (settled) return;
      settled = true;
      done(result);
    };

    loader.onAbort = () => {
      try {
        void helperSession?.abort?.();
      } catch {
        // Ignore abort errors. The UI has already been cancelled.
      }
      finish({ status: "cancelled" });
    };

    work((session) => {
      helperSession = session;
    })
      .then((value) => finish({ status: "ok", value }))
      .catch((error) => finish({ status: "error", error }));

    return loader;
  });
}

async function runConfigurationTest(
  ctx: ExtensionContext,
  model: Model<any> | undefined,
  thinking: ThinkingLevel,
): Promise<void> {
  const result = await runHelperSession(ctx, QUESTION_EXTRACTOR_SYSTEM_PROMPT, CONFIG_TEST_PROMPT, model, thinking);
  if (!result.text.trim()) {
    throw new Error("helper test returned no text");
  }
}

function addWrappedLine(lines: string[], width: number, text: string, indent = ""): void {
  const contentWidth = Math.max(10, width - indent.length);
  const paragraphs = text.split("\n");

  for (const paragraph of paragraphs) {
    const wrapped = paragraph.trim()
      ? wrapTextWithAnsi(paragraph, contentWidth)
      : [""];
    for (const line of wrapped) {
      lines.push(truncateToWidth(`${indent}${line}`, width));
    }
  }
}

async function collectAnswers(
  ctx: ExtensionContext,
  questions: DraftQuestion[],
  metadata: HelperRunMetadata,
): Promise<DraftAnswer[] | undefined> {
  if (!ctx.hasUI) return undefined;

  return await ctx.ui.custom<DraftAnswer[] | undefined>((tui, theme, _kb, done) => {
    let index = 0;
    let reviewMode = false;
    let cachedLines: string[] | undefined;
    let alternativeMessage: string | undefined;
    let selectedAlternative: { questionId: string; text: string } | undefined;
    const answerTexts = new Map<string, string>();

    const editorTheme: EditorTheme = {
      borderColor: (s) => theme.fg("accent", s),
      selectList: {
        selectedPrefix: (text) => theme.fg("accent", text),
        selectedText: (text) => theme.fg("accent", text),
        description: (text) => theme.fg("muted", text),
        scrollInfo: (text) => theme.fg("dim", text),
        noMatch: (text) => theme.fg("warning", text),
      },
    };
    const editor = new Editor(tui, editorTheme);

    const refresh = () => {
      cachedLines = undefined;
      tui.requestRender();
    };

    const buildAnswers = (): DraftAnswer[] => questions.map((question) => {
      const answer = answerTexts.get(question.id)?.trim() ?? "";
      return {
        questionId: question.id,
        question: question.question,
        answer,
        skipped: answer.length === 0,
      };
    });

    const addMetadata = (lines: string[], width: number) => {
      const usageText = metadata.usage ?? "unavailable";
      const costText = metadata.cost ?? "unavailable";
      addWrappedLine(
        lines,
        width,
        theme.fg(
          "dim",
          `Helper: ${metadata.model} • thinking: ${metadata.thinking} • tokens: ${usageText} • cost: ${costText}`,
        ),
      );
    };

    const loadCurrentAnswer = () => {
      selectedAlternative = undefined;
      alternativeMessage = undefined;
      editor.setText(answerTexts.get(questions[index]!.id) ?? "");
    };

    const saveAndAdvance = (value: string) => {
      selectedAlternative = undefined;
      alternativeMessage = undefined;
      answerTexts.set(questions[index]!.id, value);
      if (index < questions.length - 1) {
        index += 1;
        loadCurrentAnswer();
      } else {
        reviewMode = true;
      }
      refresh();
    };

    editor.onSubmit = (value) => {
      const question = questions[index]!;
      const trimmed = value.trim();
      const isPureNumber = /^\d+$/.test(trimmed);

      if (question.options?.length && isPureNumber) {
        if (selectedAlternative?.questionId === question.id && selectedAlternative.text.trim() === trimmed) {
          saveAndAdvance(value);
          return;
        }

        const optionIndex = Number.parseInt(trimmed, 10) - 1;
        const option = question.options[optionIndex];
        if (option) {
          const insertedText = option.text;
          selectedAlternative = { questionId: question.id, text: insertedText };
          alternativeMessage = option.recommended
            ? `Selected recommended alternative ${optionIndex + 1}. Press Enter again to submit, or edit first.`
            : `Selected alternative ${optionIndex + 1}. Press Enter again to submit, or edit first.`;
          editor.setText(insertedText);
          refresh();
          return;
        }

        selectedAlternative = undefined;
        alternativeMessage = `No alternative ${trimmed}. Choose 1-${question.options.length}, or type your answer directly.`;
        refresh();
        return;
      }

      saveAndAdvance(value);
    };
    loadCurrentAnswer();

    const handleInput = (data: string) => {
      if (reviewMode) {
        if (matchesKey(data, Key.enter)) {
          done(buildAnswers());
          return;
        }
        if (matchesKey(data, Key.escape)) {
          done(undefined);
          return;
        }
        if (data.toLowerCase() === "e") {
          reviewMode = false;
          index = questions.length - 1;
          loadCurrentAnswer();
          refresh();
          return;
        }
        return;
      }

      if (matchesKey(data, Key.escape)) {
        done(undefined);
        return;
      }

      editor.handleInput(data);
      refresh();
    };

    const render = (width: number): string[] => {
      if (cachedLines) return cachedLines;

      const lines: string[] = [];
      const add = (text: string) => lines.push(truncateToWidth(text, width));
      add(theme.fg("accent", "─".repeat(width)));

      if (reviewMode) {
        add(theme.fg("accent", theme.bold("Review your answers")));
        addMetadata(lines, width);
        lines.push("");
        const answers = buildAnswers();
        answers.forEach((answer, answerIndex) => {
          add(theme.fg("muted", `${answerIndex + 1}. ${answer.question}`));
          addWrappedLine(
            lines,
            width,
            answer.skipped ? theme.fg("warning", "(No answer provided.)") : theme.fg("text", answer.answer),
            "   ",
          );
          lines.push("");
        });
        add(theme.fg("dim", "Enter accept • e edit last answer • Esc cancel"));
        add(theme.fg("accent", "─".repeat(width)));
        cachedLines = lines;
        return lines;
      }

      const question = questions[index]!;
      add(theme.fg("accent", theme.bold(`Question ${index + 1} of ${questions.length}`)));
      addMetadata(lines, width);
      lines.push("");
      addWrappedLine(lines, width, theme.fg("text", question.question), " ");

      if (question.context) {
        lines.push("");
        add(theme.fg("muted", "Context:"));
        addWrappedLine(lines, width, theme.fg("muted", question.context), " ");
      }

      if (question.options?.length) {
        lines.push("");
        add(theme.fg("muted", "Alternatives/recommendations mentioned by the assistant:"));
        question.options.forEach((option, optionIndex) => {
          const label = `${optionIndex + 1}. ${option.text}${option.recommended ? " (recommended)" : ""}`;
          addWrappedLine(lines, width, option.recommended ? theme.fg("accent", label) : theme.fg("muted", label), " ");
          if (option.recommended && option.recommendationReason) {
            addWrappedLine(lines, width, theme.fg("muted", `Reason: ${option.recommendationReason}`), "    ");
          }
        });
        add(theme.fg("dim", "Type a number and press Enter to copy an item into your answer."));
      }

      if (alternativeMessage) {
        lines.push("");
        addWrappedLine(lines, width, theme.fg("warning", alternativeMessage), " ");
      }

      lines.push("");
      add(theme.fg("muted", "Your answer (leave blank to skip):"));
      for (const line of editor.render(Math.max(10, width - 2))) {
        add(` ${line}`);
      }
      lines.push("");
      add(
        theme.fg(
          "dim",
          question.options?.length
            ? "Enter save/next • number+Enter copy item • Shift+Enter newline • Esc cancel"
            : "Enter save/next • Shift+Enter newline • Esc cancel",
        ),
      );
      add(theme.fg("accent", "─".repeat(width)));

      cachedLines = lines;
      return lines;
    };

    return {
      render,
      invalidate: () => {
        cachedLines = undefined;
      },
      handleInput,
    };
  });
}

async function writeDebugFile(text: string): Promise<void> {
  try {
    const fs = await import("node:fs");
    fs.appendFileSync(
      "/tmp/qh-debug.txt",
      `\n===== ${new Date().toISOString()} =====\n${text}\n`,
    );
  } catch {
    // Best-effort diagnostics only; never let logging break the flow.
  }
}

async function extractQuestions(
  ctx: ExtensionContext,
  context: ContextPair,
  model: Model<any> | undefined,
  thinking: ThinkingLevel,
): Promise<{ questions: DraftQuestion[]; usage?: string; cost?: string }> {
  const run = (strict: boolean) =>
    runWithLoader(ctx, strict ? "Extracting questions (retry)…" : "Extracting questions…", (onSession) =>
      runHelperSession(
        ctx,
        QUESTION_EXTRACTOR_SYSTEM_PROMPT,
        buildQuestionExtractionPrompt(context, strict),
        model,
        thinking,
        onSession,
      ),
    );

  const resolve = (res: LoaderResult<HelperRunResult>): { questions: DraftQuestion[]; usage?: string; cost?: string } => {
    if (res.status === "cancelled") {
      throw new Error("cancelled");
    }
    if (res.status === "error") {
      throw res.error;
    }
    return {
      questions: parseQuestions(res.value.text),
      usage: formatTokenUsage(res.value.tokens),
      cost: formatCost(res.value.cost),
    };
  };

  const tryResolve = async (res: LoaderResult<HelperRunResult>) => {
    try {
      return resolve(res);
    } catch (error) {
      if (res.status === "ok") {
        await writeDebugFile(res.value.text);
      }
      throw error;
    }
  };

  let result = await run(false);
  try {
    return await tryResolve(result);
  } catch (error) {
    if (error instanceof Error && error.message === "cancelled") {
      throw error;
    }
    result = await run(true);
    return await tryResolve(result);
  }
}

function notifyOrWrite(ctx: ExtensionContext, text: string, level: "info" | "warning" | "error" = "info"): void {
  if (ctx.hasUI) {
    ctx.ui.notify(text, level);
    return;
  }

  const stream = level === "error" || level === "warning" ? process.stderr : process.stdout;
  stream.write(`${text}\n`);
}

export default function questionsHelperExtension(pi: ExtensionAPI) {
  let state: QuestionsHelperState = {
    helperModel: undefined,
    helperThinking: DEFAULT_THINKING,
    autoOpen: true,
  };
  let busy = false;
  let currentCtx: ExtensionContext | undefined;

  const saveState = () => persistState(pi, state);

  pi.on("session_start", async (_event, ctx) => {
    currentCtx = ctx;
    completionCtx = ctx;
    state = readState(ctx);
    busy = false;
    updateStatus(ctx, state.helperModel, busy);
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    completionCtx = undefined;
    currentCtx = undefined;
    busy = false;
    if (ctx.hasUI) ctx.ui.setStatus(STATUS_KEY, undefined);
  });

  pi.on("agent_settled", async (_event, ctx) => {
    if (!state.autoOpen) return;
    if (busy) return;
    if (!ctx.hasUI) return;

    const context = findLastUserAndAssistant(ctx);
    if (!context) return;

    if (!shouldAutoOpen(context.lastAssistantReply)) return;

    await runDraftFlow(ctx);
  });

  const runDraftFlow = async (ctx: ExtensionContext) => {
    if (!ctx.hasUI) {
      notifyOrWrite(ctx, "/questions-helper requires interactive mode.", "error");
      return;
    }

    if (busy) {
      notifyOrWrite(ctx, "Questions helper is already running.", "warning");
      return;
    }

    const context = findLastUserAndAssistant(ctx);
    if (!context) {
      notifyOrWrite(ctx, "Could not find a previous user prompt followed by an assistant reply.", "error");
      return;
    }

    const resolvedModel = await resolveHelperModel(ctx, state.helperModel);
    const effectiveThinking = normalizeThinking(state.helperThinking, resolvedModel);
    const helperModelMeta =
      (resolvedModel?.info as { name?: string; provider?: string; id?: string } | undefined) ??
      (resolvedModel?.model as { name?: string; provider?: string; id?: string } | undefined) ??
      ctx.model;
    const helperModelLabel = formatModelLabel(helperModelMeta);

    busy = true;
    updateStatus(ctx, state.helperModel, busy);

    try {
      const extraction = await extractQuestions(
        ctx,
        context,
        resolvedModel?.model as Model<any> | undefined,
        effectiveThinking,
      );

      if (extraction.questions.length === 0) {
        notifyOrWrite(ctx, "No questions requiring an answer were found in the last assistant reply.", "info");
        return;
      }

      notifyOrWrite(
        ctx,
        `Extracted ${extraction.questions.length} question${extraction.questions.length === 1 ? "" : "s"} with ${helperModelLabel}${extraction.usage ? ` (${extraction.usage}${extraction.cost ? `, ${extraction.cost}` : ""})` : ""}.`,
        "info",
      );

      const answers = await collectAnswers(ctx, extraction.questions, {
        model: helperModelLabel,
        thinking: effectiveThinking,
        usage: extraction.usage,
        cost: extraction.cost,
      });
      if (!answers) {
        notifyOrWrite(ctx, "Questions helper cancelled.", "info");
        return;
      }

      const draft = formatQaDraft(extraction.questions, answers);
      ctx.ui.setEditorText(draft);
      notifyOrWrite(
        ctx,
        "Prepared reply loaded in the editor. Edit it if needed, then submit.",
        "info",
      );
    } catch (error) {
      if (error instanceof Error && error.message === "cancelled") {
        notifyOrWrite(ctx, "Questions helper cancelled.", "info");
      } else {
        notifyOrWrite(
          ctx,
          `Questions helper failed: ${error instanceof Error ? error.message : String(error)}`,
          "error",
        );
      }
    } finally {
      busy = false;
      updateStatus(ctx, state.helperModel, busy);
    }
  };

  pi.registerCommand(COMMAND, {
    description: "Extract questions from the last assistant reply and draft a response",
    getArgumentCompletions: (prefix) => getCommandCompletions(prefix),
    handler: async (args, ctx) => {
      currentCtx = ctx;
      completionCtx = ctx;

      const tokens = splitArgs(args);
      const [actionRaw, valueRaw, ...rest] = tokens;
      const action = actionRaw ? normalizeCommand(actionRaw) : undefined;
      const value = valueRaw ? normalizeCommand(valueRaw) : undefined;

      if (!action) {
        await ctx.waitForIdle();
        await runDraftFlow(ctx);
        return;
      }

      if (action === "status") {
        if (valueRaw || rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} status`, "error");
          return;
        }
        notifyOrWrite(ctx, formatStatusText(state), "info");
        return;
      }

      if (action === "help") {
        if (valueRaw || rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} help`, "error");
          return;
        }
        const help = buildHelpText(state);
        if (ctx.hasUI) {
          await ctx.ui.confirm("Questions helper help", help);
        } else {
          process.stdout.write(`${help}\n`);
        }
        return;
      }

      if (action === "model") {
        if (rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} model <model-pattern> or /${COMMAND} model auto`, "error");
          return;
        }
        if (!valueRaw) {
          notifyOrWrite(ctx, `questions-helper model: ${state.helperModel ?? "auto"}`, "info");
          return;
        }
        if (value === "auto") {
          state = { ...state, helperModel: undefined };
          saveState();
          updateStatus(ctx, state.helperModel, busy);
          notifyOrWrite(ctx, "questions-helper model: auto", "info");
          return;
        }

        const resolved = await resolveModelPattern(ctx, valueRaw);
        if (!resolved?.info) {
          notifyOrWrite(ctx, `Model not available: ${valueRaw}. Try /${COMMAND} model auto.`, "error");
          return;
        }

        const effectiveThinking = normalizeThinking(state.helperThinking, resolved);
        try {
          await runConfigurationTest(ctx, resolved.model as Model<any> | undefined, effectiveThinking);
        } catch (error) {
          notifyOrWrite(
            ctx,
            `Questions helper model test failed for ${toCanonicalModelId(resolved.info)} (thinking: ${effectiveThinking}): ${error instanceof Error ? error.message : String(error)}. Keeping current model: ${state.helperModel ?? "auto"}.`,
            "warning",
          );
          return;
        }

        state = { ...state, helperModel: toCanonicalModelId(resolved.info) };
        saveState();
        updateStatus(ctx, state.helperModel, busy);
        notifyOrWrite(ctx, `questions-helper model: ${state.helperModel}`, "info");
        return;
      }

      if (action === "thinking") {
        if (rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} thinking off|minimal|low|medium|high|xhigh`, "error");
          return;
        }
        if (!value) {
          notifyOrWrite(ctx, `questions-helper thinking: ${state.helperThinking}`, "info");
          return;
        }
        if (!isThinkingLevel(value)) {
          notifyOrWrite(ctx, `Unknown thinking level: ${valueRaw}.`, "error");
          return;
        }

        const resolved = await resolveHelperModel(ctx, state.helperModel);
        const effectiveThinking = normalizeThinking(value, resolved);
        try {
          await runConfigurationTest(ctx, resolved?.model as Model<any> | undefined, effectiveThinking);
        } catch (error) {
          const modelLabel = formatModelLabel(
            (resolved?.info as { name?: string; provider?: string; id?: string } | undefined) ??
            (resolved?.model as { name?: string; provider?: string; id?: string } | undefined) ??
            ctx.model,
          );
          notifyOrWrite(
            ctx,
            `Questions helper thinking test failed for ${modelLabel} (thinking: ${effectiveThinking}): ${error instanceof Error ? error.message : String(error)}. Keeping current thinking: ${state.helperThinking}.`,
            "warning",
          );
          return;
        }

        state = { ...state, helperThinking: value };
        saveState();
        notifyOrWrite(ctx, `questions-helper thinking: ${state.helperThinking}`, "info");
        return;
      }

      if (action === "auto") {
        if (rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} auto on|off`, "error");
          return;
        }
        if (!value) {
          notifyOrWrite(ctx, `questions-helper auto: ${state.autoOpen ? "on" : "off"}`, "info");
          return;
        }
        if (value !== "on" && value !== "off") {
          notifyOrWrite(ctx, `Unknown auto option: ${valueRaw}. Use on or off.`, "error");
          return;
        }

        state = { ...state, autoOpen: value === "on" };
        saveState();
        notifyOrWrite(ctx, `questions-helper auto: ${state.autoOpen ? "on" : "off"}`, "info");
        return;
      }

      notifyOrWrite(ctx, `Unknown /${COMMAND} option: ${args}. Use /${COMMAND} help.`, "error");
    },
  });

  pi.registerShortcut("alt+q", {
    description: "Open questions helper",
    handler: async (ctx) => {
      currentCtx = ctx;
      completionCtx = ctx;
      await runDraftFlow(ctx);
    },
  });
}
