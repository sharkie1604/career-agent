import { clearByokConfig, getByokHeaders, type ByokConfig } from "./byok";
import type { FinalAnswerData } from "./sse";

export const SESSION_STORAGE_KEY = "careeragent.session.v1";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

export interface SessionState {
  userId: string;
  accessToken: string;
  isAnonymous: boolean;
}

export interface HealthResponse {
  status: "ok" | "degraded" | "unhealthy";
  db: "connected" | "unreachable";
  env: string;
  index_stale?: boolean;
  last_successful_ingestion_at?: string | null;
  index_age_hours?: number | null;
  active_jobs?: number;
  embedded_jobs?: number;
}

export interface ValidateKeyResponse {
  valid: boolean;
  provider: string;
  model: string;
  latency_ms?: number | null;
  error_code?: string | null;
  detail?: string | null;
}

export interface ConversationSummary {
  id: string;
  title: string | null;
  summary: string | null;
  created_at: string;
  updated_at: string;
}

export interface MessageItem {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | "tool" | "system";
  content: string | null;
  structured: Partial<FinalAnswerData> | null;
  model: string | null;
  prompt_version: string | null;
  created_at: string;
}

export interface JobDetailResponse {
  id: string;
  source: string;
  company_name: string;
  title: string;
  description_text: string;
  location_raw: string | null;
  city: string | null;
  country: string | null;
  remote_type: string;
  employment_type: string;
  seniority: string;
  department: string | null;
  skills: string[];
  salary_min: number | null;
  salary_max: number | null;
  salary_currency: string | null;
  apply_url: string | null;
  posted_at: string | null;
  status: string;
}

export interface SavedJobItem {
  id: string;
  source: string;
  company_name: string;
  title: string;
  location_raw: string | null;
  city: string | null;
  country: string | null;
  remote_type: string;
  employment_type: string;
  seniority: string;
  skills: string[];
  salary_min: number | null;
  salary_max: number | null;
  salary_currency: string | null;
  apply_url: string | null;
  posted_at: string | null;
  status: string;
  saved_at: string;
}

export type InteractionEvent =
  | "shown"
  | "clicked"
  | "saved"
  | "dismissed"
  | "applied"
  | "thumb_up"
  | "thumb_down";

export type RemotePreference =
  | "remote_only"
  | "hybrid_ok"
  | "onsite_ok"
  | "any";

export interface ProfileResponse {
  user_id: string;
  headline: string | null;
  summary: string | null;
  skills: string[];
  years_experience: number | null;
  education: Array<Record<string, unknown>>;
  experience: Array<Record<string, unknown>>;
  target_roles: string[];
  preferred_locations: string[];
  remote_preference: RemotePreference | null;
  employment_types: string[];
  seniority: string | null;
  resume_text: string | null;
  has_profile_embedding: boolean;
  version: number;
  updated_at: string;
}

export interface ProfileUpdatePayload {
  headline?: string | null;
  summary?: string | null;
  skills?: string[];
  years_experience?: number | null;
  target_roles?: string[];
  preferred_locations?: string[];
  remote_preference?: RemotePreference | null;
  employment_types?: string[];
  seniority?: string | null;
}

export interface MessageFeedbackResponse {
  message_id: string;
  rating: -1 | 1;
  comment: string | null;
  created_at: string;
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
        // Network error or expired token falls through to re-boot if invalid.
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

async function getAuthHeaders(): Promise<Record<string, string>> {
  let session = loadSession();
  if (!session) {
    session = await bootAnonymousSession();
  }
  return {
    Authorization: `Bearer ${session.accessToken}`,
  };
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

export async function createConversation(
  title?: string,
): Promise<ConversationSummary> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl("/conversations"), {
    method: "POST",
    headers: {
      ...auth,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(title ? { title } : {}),
  });
  if (!res.ok) {
    throw new Error(`Failed to create conversation (${res.status})`);
  }
  return (await res.json()) as ConversationSummary;
}

export async function listConversations(): Promise<ConversationSummary[]> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl("/conversations"), {
    headers: auth,
  });
  if (!res.ok) {
    throw new Error(`Failed to list conversations (${res.status})`);
  }
  const data = (await res.json()) as { conversations: ConversationSummary[] };
  return data.conversations;
}

export async function getConversationMessages(
  conversationId: string,
): Promise<MessageItem[]> {
  const auth = await getAuthHeaders();
  const res = await fetch(
    apiUrl(`/conversations/${conversationId}/messages`),
    {
      headers: auth,
    },
  );
  if (!res.ok) {
    throw new Error(`Failed to load conversation messages (${res.status})`);
  }
  const data = (await res.json()) as { messages: MessageItem[] };
  return data.messages;
}

export async function submitMessageFeedback(
  messageId: string,
  rating: -1 | 1,
  comment?: string,
): Promise<MessageFeedbackResponse> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl(`/messages/${messageId}/feedback`), {
    method: "POST",
    headers: {
      ...auth,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ rating, comment: comment ?? null }),
  });
  if (!res.ok) {
    throw new Error(`Failed to submit feedback (${res.status})`);
  }
  return (await res.json()) as MessageFeedbackResponse;
}

export async function getJobDetail(jobId: string): Promise<JobDetailResponse> {
  const res = await fetch(apiUrl(`/jobs/${jobId}`));
  if (!res.ok) {
    throw new Error(`Failed to load job details (${res.status})`);
  }
  return (await res.json()) as JobDetailResponse;
}

export async function listSavedJobs(): Promise<SavedJobItem[]> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl("/jobs/saved"), {
    headers: auth,
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch saved jobs (${res.status})`);
  }
  const data = (await res.json()) as { items: SavedJobItem[] };
  return data.items;
}

export async function logJobInteraction(
  jobId: string,
  event: InteractionEvent,
  options?: { keepalive?: boolean; rankPosition?: number },
): Promise<void> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl(`/jobs/${jobId}/interactions`), {
    method: "POST",
    headers: {
      ...auth,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      event,
      rank_position: options?.rankPosition ?? null,
    }),
    keepalive: options?.keepalive,
  });
  if (!res.ok) {
    throw new Error(`Failed to record job ${event} (${res.status})`);
  }
}

export async function getProfile(): Promise<ProfileResponse> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl("/profile"), {
    headers: auth,
  });
  if (!res.ok) {
    throw new Error(`Failed to load profile (${res.status})`);
  }
  return (await res.json()) as ProfileResponse;
}

export async function updateProfile(
  payload: ProfileUpdatePayload,
): Promise<ProfileResponse> {
  const auth = await getAuthHeaders();
  const res = await fetch(apiUrl("/profile"), {
    method: "PUT",
    headers: {
      ...auth,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Failed to update profile (${res.status})`);
  }
  return (await res.json()) as ProfileResponse;
}
