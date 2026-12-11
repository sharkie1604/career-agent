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

export const PROVIDER_OPTIONS: ReadonlyArray<{
  id: LlmProvider;
  label: string;
  defaultModel: string;
  requiresKey: boolean;
}> = [
  {
    id: "gemini",
    label: "Google Gemini",
    defaultModel: "gemini-2.5-flash",
    requiresKey: true,
  },
  {
    id: "groq",
    label: "Groq",
    defaultModel: "llama-3.3-70b-versatile",
    requiresKey: true,
  },
  {
    id: "openai",
    label: "OpenAI",
    defaultModel: "gpt-4o-mini",
    requiresKey: true,
  },
  {
    id: "anthropic",
    label: "Anthropic",
    defaultModel: "claude-3-5-haiku-latest",
    requiresKey: true,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    defaultModel: "openai/gpt-4o-mini",
    requiresKey: true,
  },
  {
    id: "ollama",
    label: "Ollama (Local)",
    defaultModel: "qwen2.5-coder:7b",
    requiresKey: false,
  },
];

export const DEFAULT_MODELS_BY_PROVIDER: Record<LlmProvider, string> = {
  gemini: "gemini-2.5-flash",
  groq: "llama-3.3-70b-versatile",
  openai: "gpt-4o-mini",
  anthropic: "claude-3-5-haiku-latest",
  openrouter: "openai/gpt-4o-mini",
  ollama: "qwen2.5-coder:7b",
};

function isLlmProvider(value: unknown): value is LlmProvider {
  return (
    typeof value === "string" &&
    value in DEFAULT_MODELS_BY_PROVIDER
  );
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
    const model =
      typeof record.model === "string" && record.model.trim()
        ? record.model.trim()
        : DEFAULT_MODELS_BY_PROVIDER[record.provider];
    const baseUrl =
      typeof record.baseUrl === "string" && record.baseUrl.trim()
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
    model: config.model.trim() || DEFAULT_MODELS_BY_PROVIDER[config.provider],
    ...(config.baseUrl?.trim() ? { baseUrl: config.baseUrl.trim() } : {}),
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
    "X-LLM-Model":
      config.model.trim() || DEFAULT_MODELS_BY_PROVIDER[config.provider],
  };
  if (config.apiKey.trim()) {
    headers["X-LLM-API-Key"] = config.apiKey.trim();
  }
  if (config.baseUrl?.trim()) {
    headers["X-LLM-Base-Url"] = config.baseUrl.trim();
  }
  return headers;
}
