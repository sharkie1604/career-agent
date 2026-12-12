import { getByokHeaders, type ByokConfig } from "./byok";
import { apiUrl, loadSession } from "./api";

export interface JobCardData {
  job_id: string;
  why_match: string;
  gaps?: string | null;
  match_score: number;
  title?: string | null;
  company_name?: string | null;
  location_raw?: string | null;
  remote_type?: string | null;
  employment_type?: string | null;
  seniority?: string | null;
  skills?: string[];
  apply_url?: string | null;
}

export interface FinalAnswerData {
  message: string;
  jobs: JobCardData[];
  follow_up_question?: string | null;
  memory_updates: string[];
  message_id: string;
  conversation_id: string;
}

export interface StatusEventData {
  stage: string;
  detail: string;
  tool?: string;
}

export interface ErrorEventData {
  error_code?: string;
  provider?: string;
  detail: string;
  http_status?: number;
}

export interface StreamTurnHandlers {
  onStatus: (status: StatusEventData) => void;
  onFinal: (finalAnswer: FinalAnswerData) => void;
  onError: (error: ErrorEventData) => void;
}

function parseSseFrame(
  rawFrame: string,
): { event: string; data: string } | null {
  const lines = rawFrame.split("\n");
  let eventName = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(":")) continue;
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  if (dataLines.length === 0) return null;
  return { event: eventName, data: dataLines.join("\n") };
}

export async function streamConversationTurn(
  conversationId: string,
  message: string,
  byokConfig: ByokConfig | null,
  handlers: StreamTurnHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const session = loadSession();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
    ...getByokHeaders(byokConfig),
  };
  if (session?.accessToken) {
    headers.Authorization = `Bearer ${session.accessToken}`;
  }

  const response = await fetch(
    apiUrl(`/conversations/${conversationId}/messages`),
    {
      method: "POST",
      headers,
      body: JSON.stringify({ message }),
      signal,
    },
  );

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    let errorCode =
      response.status === 401
        ? "auth_error"
        : response.status === 429
          ? "rate_limited"
          : response.status === 413
            ? "payload_too_large"
            : "http_error";
    try {
      const errBody = (await response.json()) as {
        detail?: string;
        error_code?: string;
      };
      if (typeof errBody.detail === "string" && errBody.detail) {
        detail = errBody.detail;
      }
      if (typeof errBody.error_code === "string" && errBody.error_code) {
        errorCode = errBody.error_code;
      }
    } catch {
      // Keep status fallback if non-JSON error body returned.
    }
    handlers.onError({
      error_code: errorCode,
      detail,
      http_status: response.status,
    });
    return;
  }

  if (!response.body) {
    handlers.onError({
      error_code: "stream_unavailable",
      detail: "Streaming response body was empty.",
    });
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedTerminal = false;

  const dispatchFrame = (frameText: string) => {
    const parsed = parseSseFrame(frameText);
    if (!parsed) return;

    let payload: unknown;
    try {
      payload = JSON.parse(parsed.data);
    } catch {
      return;
    }

    if (parsed.event === "status") {
      const statusPayload = payload as Partial<StatusEventData>;
      handlers.onStatus({
        stage: statusPayload.stage ?? "thinking",
        detail: statusPayload.detail ?? "Working…",
        tool: statusPayload.tool,
      });
    } else if (parsed.event === "final") {
      receivedTerminal = true;
      handlers.onFinal(payload as FinalAnswerData);
    } else if (parsed.event === "error") {
      receivedTerminal = true;
      const errPayload = payload as Partial<ErrorEventData>;
      handlers.onError({
        error_code: errPayload.error_code ?? "agent_error",
        provider: errPayload.provider,
        detail:
          errPayload.detail ??
          "The assistant encountered an error generating a response.",
      });
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let boundaryIdx = buffer.indexOf("\n\n");
    while (boundaryIdx !== -1) {
      const frame = buffer.slice(0, boundaryIdx);
      buffer = buffer.slice(boundaryIdx + 2);
      if (frame.trim()) {
        dispatchFrame(frame);
      }
      boundaryIdx = buffer.indexOf("\n\n");
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, "\n");
  if (buffer.trim()) {
    dispatchFrame(buffer);
  }

  if (!receivedTerminal && !signal?.aborted) {
    handlers.onError({
      error_code: "stream_closed",
      detail: "Connection closed before a final answer was received.",
    });
  }
}
