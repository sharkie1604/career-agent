import { clearByokConfig, getByokHeaders, type ByokConfig } from "./byok";

export const SESSION_STORAGE_KEY = "careeragent.session.v1";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

export interface SessionState {
  userId: string;
  accessToken: string;
  isAnonymous: boolean;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  db: "connected" | "unreachable";
  env: string;
}

export interface ValidateKeyResponse {
  valid: boolean;
  provider: string;
  model: string;
  latency_ms?: number | null;
  error_code?: string | null;
  detail?: string | null;
}

export function loadSession(): SessionState | null {
  try {
    const raw = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object") return null;
    const record = parsed as Record<string, unknown>;
    if (
      typeof record.userId !== "string" ||
      typeof record.accessToken !== "string" ||
      !record.accessToken
    ) {
      return null;
    }
    return {
      userId: record.userId,
      accessToken: record.accessToken,
      isAnonymous: Boolean(record.isAnonymous),
    };
  } catch {
    return null;
  }
}

export function saveSession(session: SessionState): void {
  try {
    window.localStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(session));
  } catch {
    // Ignore storage errors in restricted contexts.
  }
}

export function clearSession(): void {
  try {
    window.localStorage.removeItem(SESSION_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
}

let pendingBoot: Promise<SessionState> | null = null;

async function createAnonymousSession(): Promise<SessionState> {
  const res = await fetch(apiUrl("/auth/anonymous"), {
    method: "POST",
  });
  if (!res.ok) {
    throw new Error(`Failed to initialize anonymous session (${res.status})`);
  }
  const data = (await res.json()) as {
    user_id: string;
    access_token: string;
    is_anonymous: boolean;
  };
  const session: SessionState = {
    userId: data.user_id,
    accessToken: data.access_token,
    isAnonymous: data.is_anonymous,
  };
  saveSession(session);
  return session;
}

export async function bootAnonymousSession(): Promise<SessionState> {
  if (pendingBoot) {
    return pendingBoot;
  }

  pendingBoot = (async () => {
    const existing = loadSession();
    if (existing) {
      try {
        const meRes = await fetch(apiUrl("/me"), {
          headers: {
            Authorization: `Bearer ${existing.accessToken}`,
          },
        });
        if (meRes.ok) {
          return existing;
        }
      } catch {
        // Network error or expired token falls through to re-boot if 401.
      }
      clearSession();
    }
    return createAnonymousSession();
  })();

  try {
    return await pendingBoot;
  } finally {
    pendingBoot = null;
  }
}

export async function deleteAccount(): Promise<SessionState> {
  const existing = loadSession();
  if (existing) {
    const res = await fetch(apiUrl("/me"), {
      method: "DELETE",
      headers: {
        Authorization: `Bearer ${existing.accessToken}`,
      },
    });
    if (!res.ok && res.status !== 401 && res.status !== 404) {
      throw new Error(`Failed to delete session (${res.status})`);
    }
  }
  clearSession();
  clearByokConfig();
  return bootAnonymousSession();
}

export async function validateByokKey(
  config: ByokConfig,
): Promise<ValidateKeyResponse> {
  const headers = getByokHeaders(config);
  const res = await fetch(apiUrl("/llm/validate-key"), {
    method: "POST",
    headers,
  });

  let payload: Partial<ValidateKeyResponse> = {};
  try {
    payload = (await res.json()) as Partial<ValidateKeyResponse>;
  } catch {
    // Fallback if non-JSON error body returned.
  }

  if (typeof payload.valid === "boolean") {
    return {
      valid: payload.valid,
      provider: payload.provider ?? config.provider,
      model: payload.model ?? config.model,
      latency_ms: payload.latency_ms ?? null,
      error_code: payload.error_code ?? null,
      detail: payload.detail ?? null,
    };
  }

  return {
    valid: res.ok,
    provider: config.provider,
    model: config.model,
    detail:
      typeof payload.detail === "string"
        ? payload.detail
        : `Validation failed with HTTP ${res.status}`,
  };
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl("/health"));
  if (!res.ok && res.status !== 503) {
    throw new Error(`Health probe failed (${res.status})`);
  }
  return (await res.json()) as HealthResponse;
}
