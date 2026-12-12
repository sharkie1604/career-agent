export type LlmProvider =
  | "gemini"
  | "openai"
  | "anthropic"
  | "groq"
  | "openrouter"
  | "ollama";

export interface ByokConfig {
  provider: LlmProvider;
  apiKey: string;
  model: string;
  baseUrl?: string;
}

export const BYOK_STORAGE_KEY = "careeragent.byok.v1";

const DEPRECATED_GROQ_MODELS = new Set([
  "llama-3.3-70b-versatile",
  "llama-3.1-8b-instant",
  "meta-llama/llama-4-scout-17b-16e-instruct",
]);

export const PROVIDER_OPTIONS: ReadonlyArray<{
  id: LlmProvider;
  label: string;
  defaultModel: string;
  presetModels: readonly string[];
  requiresKey: boolean;
}> = [
  {
    id: "gemini",
    label: "Google Gemini",
    defaultModel: "gemini-2.5-flash",
    presetModels: ["gemini-2.5-flash", "gemini-4-hydrogen", "gemini-4-carbon"],
    requiresKey: true,
  },
  {
    id: "groq",
    label: "Groq",
    defaultModel: "openai/gpt-oss-120b",
    presetModels: ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
    requiresKey: true,
  },
  {
    id: "openai",
    label: "OpenAI",
    defaultModel: "gpt-4o-mini",
    presetModels: ["gpt-4o-mini", "gpt-5-mini", "o4-mini", "gpt-4o"],
    requiresKey: true,
  },
  {
    id: "anthropic",
    label: "Anthropic",
    defaultModel: "claude-haiku-5-5",
    presetModels: ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
    requiresKey: true,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    defaultModel: "openai/gpt-4o-mini",
    presetModels: [
      "openai/gpt-4o-mini",
      "openrouter/free",
      "anthropic/claude-haiku-5-5",
    ],
    requiresKey: true,
  },
  {
    id: "ollama",
    label: "Ollama (Local)",
    defaultModel: "qwen2.5-coder:7b",
    presetModels: ["qwen2.5-coder:7b", "qwen3:8b", "llama3.1:8b"],
    requiresKey: false,
  },
];

export const DEFAULT_MODELS_BY_PROVIDER: Record<LlmProvider, string> = {
  gemini: "gemini-2.5-flash",
  groq: "openai/gpt-oss-120b",
  openai: "gpt-4o-mini",
  anthropic: "claude-haiku-5-5",
  openrouter: "openai/gpt-4o-mini",
  ollama: "qwen2.5-coder:7b",
};

function isLlmProvider(value: unknown): value is LlmProvider {
  return (
    typeof value === "string" &&
    value in DEFAULT_MODELS_BY_PROVIDER
  );
}

function normalizeModelForProvider(provider: LlmProvider, model: string): string {
  const trimmed = model.trim();
  if (!trimmed) {
    return DEFAULT_MODELS_BY_PROVIDER[provider];
  }
  if (provider === "groq" && DEPRECATED_GROQ_MODELS.has(trimmed)) {
    return DEFAULT_MODELS_BY_PROVIDER.groq;
  }
  return trimmed;
}

export function loadByokConfig(): ByokConfig | null {
  try {
    const raw = window.localStorage.getItem(BYOK_STORAGE_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const record = parsed as Record<string, unknown>;
    if (!isLlmProvider(record.provider)) return null;
    const apiKey = typeof record.apiKey === "string" ? record.apiKey : "";
    const rawModel = typeof record.model === "string" ? record.model : "";
    const model = normalizeModelForProvider(record.provider, rawModel);
    // Never carry over an Ollama baseUrl onto cloud providers.
    const baseUrl =
      record.provider === "ollama" &&
      typeof record.baseUrl === "string" &&
      record.baseUrl.trim()
        ? record.baseUrl.trim()
        : undefined;
    return {
      provider: record.provider,
      apiKey,
      model,
      baseUrl,
    };
  } catch {
    return null;
  }
}

export function saveByokConfig(config: ByokConfig): ByokConfig {
  const normalized: ByokConfig = {
    provider: config.provider,
    apiKey: config.apiKey.trim(),
    model: normalizeModelForProvider(config.provider, config.model),
    ...(config.provider === "ollama" && config.baseUrl?.trim()
      ? { baseUrl: config.baseUrl.trim() }
      : {}),
  };
  try {
    window.localStorage.setItem(BYOK_STORAGE_KEY, JSON.stringify(normalized));
  } catch {
    // Ignore storage quota errors in restricted browser contexts.
  }
  return normalized;
}

export function clearByokConfig(): void {
  try {
    window.localStorage.removeItem(BYOK_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

export function hasUsableByokConfig(config: ByokConfig | null): boolean {
  if (!config) return false;
  if (config.provider === "ollama") return true;
  return config.apiKey.trim().length > 0;
}

export function getByokHeaders(
  override?: ByokConfig | null,
): Record<string, string> {
  const config = override === undefined ? loadByokConfig() : override;
  if (!hasUsableByokConfig(config) || !config) {
    return {};
  }
  const headers: Record<string, string> = {
    "X-LLM-Provider": config.provider,
    "X-LLM-Model": normalizeModelForProvider(config.provider, config.model),
  };
  if (config.apiKey.trim()) {
    headers["X-LLM-API-Key"] = config.apiKey.trim();
  }
  if (config.provider === "ollama" && config.baseUrl?.trim()) {
    headers["X-LLM-Base-Url"] = config.baseUrl.trim();
  }
  return headers;
}
