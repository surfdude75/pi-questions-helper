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
type ReplyDraftMode = "qa" | "compose";
type PromptReviewBypass = "auto" | "on" | "off";

type QuestionsHelperState = {
  mode: ReplyDraftMode;
  helperModel?: string;
  helperThinking: ThinkingLevel;
  promptReviewBypass: PromptReviewBypass;
};

type ContextPair = {
  lastUserPrompt: string;
  lastAssistantReply: string;
};

type DraftQuestion = {
  id: string;
  question: string;
  context?: string;
  options?: string[];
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
const DEFAULT_MODE: ReplyDraftMode = "qa";
const DEFAULT_THINKING: ThinkingLevel = "off";
const DEFAULT_PROMPT_REVIEW_BYPASS: PromptReviewBypass = "auto";
const CONFIG_TEST_PROMPT = "Reply with exactly OK and nothing else.";
const ROOT_COMMAND_OPTIONS = [
  "status",
  "help",
  "mode",
  "model",
  "thinking",
  "prompt-review-bypass",
] as const;
const MODE_OPTIONS = ["qa", "compose"] as const;
const THINKING_LEVEL_OPTIONS = ["off", "minimal", "low", "medium", "high", "xhigh"] as const;
const PROMPT_REVIEW_BYPASS_OPTIONS = ["auto", "on", "off"] as const;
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
  "- If there are no questions requiring user input, return an empty array.",
  "- Return only the required marker-delimited JSON.",
].join("\n");

const REPLY_COMPOSER_SYSTEM_PROMPT = [
  "# Questions Helper: Reply Composer",
  "",
  "You draft concise user replies to assistant responses.",
  "",
  "Rules:",
  "- Include every user answer.",
  "- Do not add facts not present in the answers.",
  "- Do not remove qualifications, uncertainty, constraints, names, numbers, paths, or identifiers.",
  "- Prefer copying answer content verbatim.",
  "- Keep the reply concise but never at the cost of dropping information.",
  "- Do not mention this drafting process or internal helper sessions.",
  "- Output only the final reply text.",
].join("\n");

let completionCtx: ExtensionContext | undefined;

function splitArgs(input: string): string[] {
  return input.trim().split(/\s+/).filter(Boolean);
}

function normalizeCommand(value: string): string {
  return value.trim().toLowerCase();
}

function isMode(value: string): value is ReplyDraftMode {
  return MODE_OPTIONS.includes(value as ReplyDraftMode);
}

function isThinkingLevel(value: string): value is ThinkingLevel {
  return THINKING_LEVEL_OPTIONS.includes(value as ThinkingLevel);
}

function isPromptReviewBypass(value: string): value is PromptReviewBypass {
  return PROMPT_REVIEW_BYPASS_OPTIONS.includes(value as PromptReviewBypass);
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

function readState(ctx: ExtensionContext): QuestionsHelperState {
  let state: QuestionsHelperState = {
    mode: DEFAULT_MODE,
    helperModel: undefined,
    helperThinking: DEFAULT_THINKING,
    promptReviewBypass: DEFAULT_PROMPT_REVIEW_BYPASS,
  };

  const branch = ctx.sessionManager.getBranch() as Array<{
    type?: string;
    customType?: string;
    data?: unknown;
  }>;

  for (const entry of branch) {
    if (entry.type !== "custom" || entry.customType !== STATE_ENTRY) continue;
    const data = entry.data as Partial<QuestionsHelperState> | undefined;

    if (typeof data?.mode === "string" && isMode(data.mode)) {
      state = { ...state, mode: data.mode };
    }
    if (typeof data?.helperModel === "string" && data.helperModel.trim()) {
      state = {
        ...state,
        helperModel: data.helperModel.trim() === "auto" ? undefined : data.helperModel.trim(),
      };
    }
    if (typeof data?.helperThinking === "string" && isThinkingLevel(data.helperThinking)) {
      state = { ...state, helperThinking: data.helperThinking };
    }
    if (typeof data?.promptReviewBypass === "string" && isPromptReviewBypass(data.promptReviewBypass)) {
      state = { ...state, promptReviewBypass: data.promptReviewBypass };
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
  mode: ReplyDraftMode,
  helperModel: string | undefined,
  busy: boolean,
): void {
  if (!ctx?.hasUI) return;

  if (busy) {
    ctx.ui.setStatus(STATUS_KEY, ctx.ui.theme.fg("warning", `QH:working/${mode}`));
    return;
  }

  ctx.ui.setStatus(
    STATUS_KEY,
    ctx.ui.theme.fg("accent", `QH:${mode}/${helperModel ? "custom" : "auto"}`),
  );
}

function formatStatusText(state: QuestionsHelperState): string {
  return `questions-helper: mode=${state.mode}, model=${state.helperModel ?? "auto"}, thinking=${state.helperThinking}, prompt-review-bypass=${state.promptReviewBypass}`;
}

function buildHelpText(state: QuestionsHelperState): string {
  return [
    "Usage:",
    `  /${COMMAND}`,
    `  /${COMMAND} status`,
    `  /${COMMAND} help`,
    `  /${COMMAND} mode qa|compose`,
    `  /${COMMAND} model`,
    `  /${COMMAND} model auto`,
    `  /${COMMAND} model <model-pattern>`,
    `  /${COMMAND} thinking off|minimal|low|medium|high|xhigh`,
    `  /${COMMAND} prompt-review-bypass auto|on|off`,
    "",
    `Current mode: ${state.mode}`,
    `Current helper model: ${state.helperModel ?? "auto"}`,
    `Current helper thinking: ${state.helperThinking}`,
    `Current prompt-review bypass: ${state.promptReviewBypass}`,
    "",
    "Modes:",
    "- qa: insert exact questions and your answers into the prompt editor.",
    "- compose: draft a concise reply using all answers; if any answer is dropped, fall back to qa output.",
    "",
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

  if (tokens[0] === "mode") {
    const modePrefix = hasTrailingSpace ? "" : (tokens[1] ?? "");
    const values = MODE_OPTIONS
      .filter((value) => value.startsWith(modePrefix))
      .map((value) => ({ value: `mode ${value}`, label: `mode ${value}` }));
    return values.length > 0 ? values : null;
  }

  if (tokens[0] === "thinking") {
    const levelPrefix = hasTrailingSpace ? "" : (tokens[1] ?? "");
    const values = THINKING_LEVEL_OPTIONS
      .filter((value) => value.startsWith(levelPrefix))
      .map((value) => ({ value: `thinking ${value}`, label: `thinking ${value}` }));
    return values.length > 0 ? values : null;
  }

  if (tokens[0] === "prompt-review-bypass") {
    const modePrefix = hasTrailingSpace ? "" : (tokens[1] ?? "");
    const values = PROMPT_REVIEW_BYPASS_OPTIONS
      .filter((value) => value.startsWith(modePrefix))
      .map((value) => ({ value: `prompt-review-bypass ${value}`, label: `prompt-review-bypass ${value}` }));
    return values.length > 0 ? values : null;
  }

  if (tokens[0] === "model") {
    return await getModelCommandCompletions(hasTrailingSpace ? "" : (tokens[1] ?? ""));
  }

  return null;
}

function buildQuestionExtractionPrompt(context: ContextPair): string {
  return [
    "Extract questions the user should answer from the assistant reply.",
    "Use the previous user prompt only as context for understanding references.",
    "",
    "Return exactly this format:",
    "QUESTIONS_JSON_START",
    "[",
    "  {",
    "    \"id\": \"q1\",",
    "    \"question\": \"exact question text\",",
    "    \"context\": \"short exact surrounding context if useful\",",
    "    \"options\": [\"exact option text if present\"]",
    "  }",
    "]",
    "QUESTIONS_JSON_END",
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

function parseQuestions(text: string): DraftQuestion[] {
  const jsonText = extractMarkerBlock(text, "QUESTIONS_JSON_START", "QUESTIONS_JSON_END") ?? text.trim();
  const cleaned = jsonText.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/i, "").trim();
  const parsed = JSON.parse(cleaned) as unknown;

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
      };
      if (typeof candidate.question !== "string" || !candidate.question.trim()) return undefined;

      const options = Array.isArray(candidate.options)
        ? candidate.options.filter((option): option is string => typeof option === "string" && option.trim().length > 0)
        : undefined;

      return {
        id: typeof candidate.id === "string" && candidate.id.trim() ? candidate.id.trim() : `q${index + 1}`,
        question: candidate.question.trim(),
        context: typeof candidate.context === "string" && candidate.context.trim() ? candidate.context.trim() : undefined,
        options: options && options.length > 0 ? options : undefined,
      };
    })
    .filter((question): question is DraftQuestion => question !== undefined);
}

function buildComposePrompt(context: ContextPair, questions: DraftQuestion[], answers: DraftAnswer[]): string {
  const qa = answers
    .map((answer, index) => {
      const skipped = answer.skipped ? " (skipped/no answer provided)" : "";
      return [
        `${index + 1}. Question${skipped}:`,
        answer.question,
        "Answer:",
        answer.answer,
      ].join("\n");
    })
    .join("\n\n");

  const extractedQuestions = questions
    .map((question, index) => `${index + 1}. ${question.question}`)
    .join("\n");

  return [
    "Draft a concise user reply to the assistant using the collected answers.",
    "Do not drop or rewrite answer information. Prefer verbatim answer text.",
    "",
    "LAST_USER_PROMPT_START",
    context.lastUserPrompt,
    "LAST_USER_PROMPT_END",
    "",
    "ASSISTANT_REPLY_START",
    context.lastAssistantReply,
    "ASSISTANT_REPLY_END",
    "",
    "EXTRACTED_QUESTIONS_START",
    extractedQuestions,
    "EXTRACTED_QUESTIONS_END",
    "",
    "USER_ANSWERS_START",
    qa,
    "USER_ANSWERS_END",
  ].join("\n");
}

function normalizeForCompleteness(value: string): string {
  return value.toLowerCase().replace(/\s+/g, " ").trim();
}

function findMissingAnswers(reply: string, answers: DraftAnswer[]): DraftAnswer[] {
  const normalizedReply = normalizeForCompleteness(reply);

  return answers.filter((answer) => {
    const value = answer.answer.trim();
    if (!value || answer.skipped) return false;
    if (reply.includes(value)) return false;

    const normalizedAnswer = normalizeForCompleteness(value);
    if (!normalizedAnswer) return false;

    return !normalizedReply.includes(normalizedAnswer);
  });
}

function shouldBypassPromptReview(pi: ExtensionAPI, mode: PromptReviewBypass): boolean {
  if (mode === "on") return true;
  if (mode === "off") return false;

  return pi
    .getCommands()
    .some((command) => command.name === "prompt-review" || command.name.startsWith("prompt-review:"));
}

function applyPromptReviewBypass(text: string, bypass: boolean): string {
  if (!bypass) return text;
  if (text.startsWith("\\")) return text;
  return `\\${text}`;
}

function formatQaDraft(questions: DraftQuestion[], answers: DraftAnswer[]): string {
  const lines = ["Here are my answers to your questions:", ""];

  answers.forEach((answer, index) => {
    lines.push(`${index + 1}. ${answer.question}`);
    lines.push("Answer:");
    lines.push(answer.skipped ? "(No answer provided.)" : answer.answer);
    if (index < answers.length - 1) lines.push("");
  });

  lines.push("", "Additional instructions:", "");
  return lines.join("\n");
}

function formatComposeDraft(reply: string): string {
  return [reply.trim(), "", "Additional instructions:", ""].join("\n");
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
      return { status: "ok", value: await work(() => {}) };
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
  const result = await runHelperSession(ctx, REPLY_COMPOSER_SYSTEM_PROMPT, CONFIG_TEST_PROMPT, model, thinking);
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

async function collectAnswers(ctx: ExtensionContext, questions: DraftQuestion[]): Promise<DraftAnswer[] | undefined> {
  if (!ctx.hasUI) return undefined;

  return await ctx.ui.custom<DraftAnswer[] | undefined>((tui, theme, _kb, done) => {
    let index = 0;
    let reviewMode = false;
    let cachedLines: string[] | undefined;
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

    const loadCurrentAnswer = () => {
      editor.setText(answerTexts.get(questions[index]!.id) ?? "");
    };

    const saveAndAdvance = (value: string) => {
      answerTexts.set(questions[index]!.id, value);
      if (index < questions.length - 1) {
        index += 1;
        loadCurrentAnswer();
      } else {
        reviewMode = true;
      }
      refresh();
    };

    editor.onSubmit = (value) => saveAndAdvance(value);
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
      lines.push("");
      addWrappedLine(lines, width, theme.fg("text", question.question), " ");

      if (question.context) {
        lines.push("");
        add(theme.fg("muted", "Context:"));
        addWrappedLine(lines, width, theme.fg("muted", question.context), " ");
      }

      if (question.options?.length) {
        lines.push("");
        add(theme.fg("muted", "Options mentioned by the assistant:"));
        question.options.forEach((option) => addWrappedLine(lines, width, theme.fg("muted", `- ${option}`), " "));
      }

      lines.push("");
      add(theme.fg("muted", "Your answer (leave blank to skip):"));
      for (const line of editor.render(Math.max(10, width - 2))) {
        add(` ${line}`);
      }
      lines.push("");
      add(theme.fg("dim", "Enter save/next • Shift+Enter newline • Esc cancel"));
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

async function extractQuestions(
  ctx: ExtensionContext,
  context: ContextPair,
  model: Model<any> | undefined,
  thinking: ThinkingLevel,
): Promise<{ questions: DraftQuestion[]; usage?: string; cost?: string }> {
  const result = await runWithLoader(ctx, "Extracting questions…", (onSession) =>
    runHelperSession(
      ctx,
      QUESTION_EXTRACTOR_SYSTEM_PROMPT,
      buildQuestionExtractionPrompt(context),
      model,
      thinking,
      onSession,
    ),
  );

  if (result.status === "cancelled") {
    throw new Error("cancelled");
  }
  if (result.status === "error") {
    throw result.error;
  }

  const questions = parseQuestions(result.value.text);
  return {
    questions,
    usage: formatTokenUsage(result.value.tokens),
    cost: formatCost(result.value.cost),
  };
}

async function composeReply(
  ctx: ExtensionContext,
  context: ContextPair,
  questions: DraftQuestion[],
  answers: DraftAnswer[],
  model: Model<any> | undefined,
  thinking: ThinkingLevel,
): Promise<{ reply: string; missing: DraftAnswer[]; usage?: string; cost?: string }> {
  const runCompose = async (strict: boolean) => {
    const prompt = strict
      ? [
          "Previous attempt dropped one or more answers.",
          "Draft again. Copy every non-empty answer verbatim somewhere in the reply.",
          "",
          buildComposePrompt(context, questions, answers),
        ].join("\n")
      : buildComposePrompt(context, questions, answers);

    return await runWithLoader(ctx, strict ? "Retrying reply composition…" : "Composing reply…", (onSession) =>
      runHelperSession(ctx, REPLY_COMPOSER_SYSTEM_PROMPT, prompt, model, thinking, onSession),
    );
  };

  const first = await runCompose(false);
  if (first.status === "cancelled") throw new Error("cancelled");
  if (first.status === "error") throw first.error;

  let reply = first.value.text.trim();
  let missing = findMissingAnswers(reply, answers);
  let usage = formatTokenUsage(first.value.tokens);
  let cost = formatCost(first.value.cost);

  if (reply && missing.length === 0) {
    return { reply, missing, usage, cost };
  }

  const second = await runCompose(true);
  if (second.status === "cancelled") throw new Error("cancelled");
  if (second.status === "error") throw second.error;

  reply = second.value.text.trim();
  missing = findMissingAnswers(reply, answers);
  usage = formatTokenUsage(second.value.tokens);
  cost = formatCost(second.value.cost);

  return { reply, missing, usage, cost };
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
    mode: DEFAULT_MODE,
    helperModel: undefined,
    helperThinking: DEFAULT_THINKING,
    promptReviewBypass: DEFAULT_PROMPT_REVIEW_BYPASS,
  };
  let busy = false;
  let currentCtx: ExtensionContext | undefined;

  const saveState = () => persistState(pi, state);

  pi.on("session_start", async (_event, ctx) => {
    currentCtx = ctx;
    completionCtx = ctx;
    state = readState(ctx);
    busy = false;
    updateStatus(ctx, state.mode, state.helperModel, busy);
  });

  pi.on("session_shutdown", async (_event, ctx) => {
    completionCtx = undefined;
    currentCtx = undefined;
    busy = false;
    if (ctx.hasUI) ctx.ui.setStatus(STATUS_KEY, undefined);
  });

  const runDraftFlow = async (ctx: ExtensionCommandContext) => {
    if (!ctx.hasUI) {
      notifyOrWrite(ctx, "/questions-helper requires interactive mode.", "error");
      return;
    }

    if (busy) {
      notifyOrWrite(ctx, "Questions helper is already running.", "warning");
      return;
    }

    await ctx.waitForIdle();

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
    updateStatus(ctx, state.mode, state.helperModel, busy);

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

      const answers = await collectAnswers(ctx, extraction.questions);
      if (!answers) {
        notifyOrWrite(ctx, "Questions helper cancelled.", "info");
        return;
      }

      let draft: string;
      if (state.mode === "compose") {
        const composed = await composeReply(
          ctx,
          context,
          extraction.questions,
          answers,
          resolvedModel?.model as Model<any> | undefined,
          effectiveThinking,
        );

        if (!composed.reply || composed.missing.length > 0) {
          draft = formatQaDraft(extraction.questions, answers);
          notifyOrWrite(
            ctx,
            "Composed reply did not preserve every answer. Inserted exact Q&A instead.",
            "warning",
          );
        } else {
          draft = formatComposeDraft(composed.reply);
          notifyOrWrite(
            ctx,
            `Composed reply loaded${composed.usage ? ` (${composed.usage}${composed.cost ? `, ${composed.cost}` : ""})` : ""}.`,
            "info",
          );
        }
      } else {
        draft = formatQaDraft(extraction.questions, answers);
      }

      const bypass = shouldBypassPromptReview(pi, state.promptReviewBypass);
      ctx.ui.setEditorText(applyPromptReviewBypass(draft, bypass));
      notifyOrWrite(
        ctx,
        bypass
          ? "Prepared reply loaded in the editor with prompt-review bypass. Add instructions if needed, then submit."
          : "Prepared reply loaded in the editor. Add instructions if needed, then submit.",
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
      updateStatus(ctx, state.mode, state.helperModel, busy);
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

      if (action === "mode") {
        if (rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} mode qa|compose`, "error");
          return;
        }
        if (!value) {
          notifyOrWrite(ctx, `questions-helper mode: ${state.mode}`, "info");
          return;
        }
        if (!isMode(value)) {
          notifyOrWrite(ctx, `Unknown mode: ${valueRaw}. Use qa or compose.`, "error");
          return;
        }
        state = { ...state, mode: value };
        saveState();
        updateStatus(ctx, state.mode, state.helperModel, busy);
        notifyOrWrite(ctx, `questions-helper mode: ${state.mode}`, "info");
        return;
      }

      if (action === "prompt-review-bypass") {
        if (rest.length > 0) {
          notifyOrWrite(ctx, `Usage: /${COMMAND} prompt-review-bypass auto|on|off`, "error");
          return;
        }
        if (!value) {
          notifyOrWrite(ctx, `questions-helper prompt-review-bypass: ${state.promptReviewBypass}`, "info");
          return;
        }
        if (!isPromptReviewBypass(value)) {
          notifyOrWrite(ctx, `Unknown prompt-review-bypass mode: ${valueRaw}. Use auto, on, or off.`, "error");
          return;
        }
        state = { ...state, promptReviewBypass: value };
        saveState();
        notifyOrWrite(ctx, `questions-helper prompt-review-bypass: ${state.promptReviewBypass}`, "info");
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
          updateStatus(ctx, state.mode, state.helperModel, busy);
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
        updateStatus(ctx, state.mode, state.helperModel, busy);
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

      notifyOrWrite(ctx, `Unknown /${COMMAND} option: ${args}. Use /${COMMAND} help.`, "error");
    },
  });
}
