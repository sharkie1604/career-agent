import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Loader2,
  SlidersHorizontal,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import {
  FrogMascot,
  type FrogMascotState,
} from "@/components/ui/ai-agent-mascot";
import type { ConversationSummary, JobDetailResponse } from "../lib/api";
import { hasUsableByokConfig, type ByokConfig } from "../lib/byok";
import type {
  ErrorEventData,
  FinalAnswerData,
  StatusEventData,
} from "../lib/sse";
import { JobCardItem } from "./JobCardItem";

export interface ChatTurnEntry {
  id: string;
  role: "user" | "assistant";
  content: string;
  structured?: FinalAnswerData;
  model?: string | null;
  feedback?: -1 | 1 | null;
}

interface ChatWorkspaceProps {
  byokConfig: ByokConfig | null;
  conversations: ConversationSummary[];
  activeConversationId: string | null;
  turns: ChatTurnEntry[];
  savedJobIds: Set<string>;
  dismissedJobIds: Set<string>;
  jobDetailsCache: Record<string, JobDetailResponse>;
  isStreaming: boolean;
  streamStatus: StatusEventData | null;
  streamError: ErrorEventData | null;
  onSendMessage: (text: string) => void;
  onSelectConversation: (conversationId: string) => void;
  onOpenByok: () => void;
  onFeedback: (messageId: string, rating: -1 | 1) => void;
  onSaveJob: (jobId: string, rankPosition: number) => void;
  onDismissJob: (jobId: string, rankPosition: number) => void;
  onApplyJobClick: (jobId: string, rankPosition: number) => void;
}

function getStageProgress(stage?: string): number {
  switch (stage) {
    case "thinking":
      return 28;
    case "searching":
      return 54;
    case "profile":
      return 64;
    case "tool":
      return 74;
    case "ranking":
      return 80;
    case "synthesizing":
      return 88;
    case "validating":
    case "verifying":
      return 94;
    default:
      return 42;
  }
}

function mapStageToFrogState(
  hasKey: boolean,
  isStreaming: boolean,
  streamStatus: StatusEventData | null,
  streamError: ErrorEventData | null,
  hasAssistantReply: boolean,
  isTyping: boolean,
): FrogMascotState {
  if (!hasKey || streamError) return "limit";
  if (isStreaming) {
    const stage = (streamStatus?.stage ?? "thinking").toLowerCase();
    if (stage === "thinking") return "thinking";
    return "working";
  }
  if (isTyping) return "idle";
  if (hasAssistantReply) return "done";
  return "idle";
}

export function ChatWorkspace({
  byokConfig,
  conversations,
  activeConversationId,
  turns,
  savedJobIds,
  dismissedJobIds,
  jobDetailsCache,
  isStreaming,
  streamStatus,
  streamError,
  onSendMessage,
  onSelectConversation,
  onOpenByok,
  onFeedback,
  onSaveJob,
  onDismissJob,
  onApplyJobClick,
}: ChatWorkspaceProps) {
  const [followUpInput, setFollowUpInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);

  const hasKey = hasUsableByokConfig(byokConfig);
  const isTyping = followUpInput.trim().length > 0;
  const hasAssistantReply = turns.some((t) => t.role === "assistant");

  useEffect(() => {
    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    endRef.current?.scrollIntoView({
      behavior: reducedMotion ? "auto" : "smooth",
      block: "end",
    });
  }, [turns.length, isStreaming, streamStatus?.detail, streamError?.detail]);

  function submitFollowUp() {
    const trimmed = followUpInput.trim();
    if (!trimmed || isStreaming) return;
    if (!hasKey) {
      onOpenByok();
      return;
    }
    setFollowUpInput("");
    onSendMessage(trimmed);
  }

  function handleFormSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    submitFollowUp();
  }

  function handleTextareaKeyDown(
    event: React.KeyboardEvent<HTMLTextAreaElement>,
  ) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitFollowUp();
    }
  }

  const totalGroundedJobs = useMemo(() => {
    const uniqueIds = new Set<string>();
    for (const turn of turns) {
      for (const card of turn.structured?.jobs ?? []) {
        if (!dismissedJobIds.has(card.job_id)) {
          uniqueIds.add(card.job_id);
        }
      }
    }
    return uniqueIds.size;
  }, [turns, dismissedJobIds]);

  const frogState = mapStageToFrogState(
    hasKey,
    isStreaming,
    streamStatus,
    streamError,
    hasAssistantReply,
    isTyping,
  );

  const stageReadout = isStreaming
    ? `${(streamStatus?.stage ?? "thinking").toUpperCase()} · ${streamStatus?.detail ?? "Streaming…"}`
    : streamError
      ? `ERROR · ${streamError.detail}`
      : hasAssistantReply
        ? "DONE · GROUNDED ROLES READY"
        : "IDLE · READY FOR QUERY";

  const progressPct = isStreaming
    ? getStageProgress(streamStatus?.stage)
    : streamError
      ? 100
      : hasAssistantReply
        ? 100
        : isTyping
          ? 24
          : 0;

  return (
    <div className="chat-layout">
      <div className="chat-main-col">
        {conversations.length > 0 && (
          <div className="chat-topbar">
            <div className="chat-thread-select-wrap">
              <span className="chat-thread-kicker mono" translate="no">
                THREAD
              </span>
              <label htmlFor="thread-switcher" className="skip-link">
                Switch conversation thread
              </label>
              <select
                id="thread-switcher"
                className="chat-thread-select"
                value={activeConversationId ?? ""}
                onChange={(e) => {
                  if (e.target.value) onSelectConversation(e.target.value);
                }}
              >
                {conversations.map((conv) => (
                  <option key={conv.id} value={conv.id}>
                    {conv.title || `Search ${conv.id.slice(0, 8)}`}
                  </option>
                ))}
              </select>
            </div>

            <span className="composer-top-meta" translate="no">
              {totalGroundedJobs}{" "}
              {totalGroundedJobs === 1 ? "ACTIVE MATCH" : "ACTIVE MATCHES"}
            </span>
          </div>
        )}

        <div
          className="chat-scroll-canvas"
          aria-label="Conversation messages"
        >
          {turns.map((turn) => {
            if (turn.role === "user") {
              return (
                <div key={turn.id} className="msg-row msg-row--user">
                  <div className="msg-user-pill">{turn.content}</div>
                </div>
              );
            }

            const structured = turn.structured;
            const jobCards = structured?.jobs ?? [];
            const memoryUpdates = structured?.memory_updates ?? [];
            const followUpQuestion = structured?.follow_up_question;

            return (
              <article key={turn.id} className="msg-assistant-row">
                <div className="msg-assistant-top">
                  <div className="msg-assistant-identity">
                    <span className="msg-assistant-badge" aria-hidden="true">
                      CA
                    </span>
                    <span className="msg-assistant-meta mono" translate="no">
                      {turn.model
                        ? `CareerAgent · ${turn.model}`
                        : "CareerAgent"}
                    </span>
                    {jobCards.length > 0 && (
                      <span className="meta-tag mono">
                        {jobCards.length} grounded{" "}
                        {jobCards.length === 1 ? "role" : "roles"}
                      </span>
                    )}
                  </div>

                  <div className="feedback-actions">
                    <button
                      type="button"
                      className={
                        turn.feedback === 1
                          ? "feedback-icon-btn feedback-icon-btn--up"
                          : "feedback-icon-btn"
                      }
                      onClick={() => onFeedback(turn.id, 1)}
                      aria-label="Thumbs up"
                      aria-pressed={turn.feedback === 1}
                      title="Helpful response"
                    >
                      <ThumbsUp size={13} strokeWidth={1.5} aria-hidden="true" />
                    </button>

                    <button
                      type="button"
                      className={
                        turn.feedback === -1
                          ? "feedback-icon-btn feedback-icon-btn--down"
                          : "feedback-icon-btn"
                      }
                      onClick={() => onFeedback(turn.id, -1)}
                      aria-label="Thumbs down"
                      aria-pressed={turn.feedback === -1}
                      title="Needs improvement"
                    >
                      <ThumbsDown
                        size={13}
                        strokeWidth={1.5}
                        aria-hidden="true"
                      />
                    </button>
                  </div>
                </div>

                <div className="msg-assistant-body">{turn.content}</div>

                {memoryUpdates.length > 0 && (
                  <div className="memory-updates-bar" role="status">
                    <CheckCircle2
                      size={14}
                      strokeWidth={1.5}
                      aria-hidden="true"
                    />
                    <span>
                      Profile updated: {memoryUpdates.join(" · ")}
                    </span>
                  </div>
                )}

                {jobCards.length > 0 && (
                  <div className="job-cards-grid">
                    {jobCards.map((card, idx) => (
                      <JobCardItem
                        key={card.job_id}
                        card={card}
                        detail={jobDetailsCache[card.job_id]}
                        isSaved={savedJobIds.has(card.job_id)}
                        isDismissed={dismissedJobIds.has(card.job_id)}
                        rankPosition={idx + 1}
                        onSave={onSaveJob}
                        onDismiss={onDismissJob}
                        onApplyClick={onApplyJobClick}
                      />
                    ))}
                  </div>
                )}

                {followUpQuestion && (
                  <button
                    type="button"
                    className="follow-up-note"
                    onClick={() => inputRef.current?.focus()}
                    title="Click to focus the reply composer"
                  >
                    {followUpQuestion}
                  </button>
                )}
              </article>
            );
          })}

          {isStreaming && (
            <div className="stream-status-box" role="status" aria-live="polite">
              <div className="stream-status-left">
                <Loader2
                  size={15}
                  strokeWidth={1.75}
                  className="spin"
                  style={{ color: "var(--accent-primary)", flexShrink: 0 }}
                  aria-hidden="true"
                />
                <span className="stream-status-stage mono" translate="no">
                  {(streamStatus?.stage ?? "thinking").toUpperCase()}
                </span>
                <span className="stream-status-detail">
                  {streamStatus?.detail ?? "Connecting to agent stream…"}
                </span>
              </div>
              <span className="meta-tag mono">
                {getStageProgress(streamStatus?.stage)}%
              </span>
            </div>
          )}

          {streamError && (
            <div
              className="status-feedback status-feedback--error"
              role="alert"
              style={{
                marginTop: "14px",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "12px",
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                <AlertCircle
                  size={16}
                  strokeWidth={1.5}
                  aria-hidden="true"
                  style={{ flexShrink: 0 }}
                />
                <span>{streamError.detail}</span>
              </div>

              {(streamError.http_status === 401 ||
                streamError.error_code === "auth_error" ||
                !hasKey) && (
                <button
                  type="button"
                  className="btn btn-sm btn-secondary"
                  onClick={onOpenByok}
                >
                  <SlidersHorizontal
                    size={12}
                    strokeWidth={1.5}
                    aria-hidden="true"
                  />
                  <span>Open API Settings</span>
                </button>
              )}
            </div>
          )}

          <div ref={endRef} />
        </div>

        <form className="chat-composer-dock" onSubmit={handleFormSubmit}>
          <div className="chat-dock-inner">
            <label htmlFor="chat-followup-input" className="skip-link">
              Follow-up message
            </label>
            <textarea
              ref={inputRef}
              id="chat-followup-input"
              name="followup"
              className="chat-dock-textarea"
              value={followUpInput}
              onChange={(e) => setFollowUpInput(e.target.value)}
              onKeyDown={handleTextareaKeyDown}
              placeholder="Refine stack, location, exclude companies, or ask to compare roles…"
              rows={2}
              disabled={isStreaming}
            />

            <div className="chat-dock-actions">
              <span className="composer-top-meta" translate="no">
                ENTER TO SEND · SHIFT+ENTER FOR NEW LINE
              </span>
              <button
                type="submit"
                className="btn btn-primary btn-sm"
                disabled={isStreaming || !followUpInput.trim()}
              >
                <span>{isStreaming ? "Searching…" : "Send"}</span>
                <ArrowRight size={13} strokeWidth={1.75} aria-hidden="true" />
              </button>
            </div>
          </div>
        </form>
      </div>

      <aside
        className="chat-side-rail"
        aria-label="Companion studio and retrieval telemetry"
      >
        <div className="rail-mascot-stage">
          <span
            className="composer-top-meta"
            style={{ alignSelf: "flex-start" }}
            translate="no"
          >
            01 / AGENT COMPANION
          </span>

          <FrogMascot
            state={frogState}
            size={216}
            name="CareerAgent"
            followPointer
            statusLabels={{
              idle: "Standing by",
              thinking: "Thinking…",
              working:
                streamStatus?.stage === "searching"
                  ? "Searching jobs…"
                  : streamStatus?.stage === "synthesizing"
                    ? "Synthesizing…"
                    : streamStatus?.stage === "verifying"
                      ? "Verifying…"
                      : "Searching index…",
              done: "Grounded & ready",
              limit: !hasKey ? "API key needed" : "Check API settings",
            }}
          />
        </div>

        <div className="rail-context-card">
          <span className="composer-top-meta" translate="no">
            02 / LIVE TELEMETRY
          </span>

          <div className="rail-stage-readout" aria-live="polite">
            {stageReadout}
          </div>

          <div className="rail-progress-track" aria-hidden="true">
            <div
              className="rail-progress-fill"
              style={{ width: `${progressPct}%` }}
            />
          </div>

          <div className="rail-stats">
            <div className="rail-stat-row">
              <span className="rail-stat-key">MODEL</span>
              <span className="rail-stat-val mono" translate="no">
                {byokConfig
                  ? `${byokConfig.provider} · ${byokConfig.model}`
                  : "Not configured"}
              </span>
            </div>
            <div className="rail-stat-row">
              <span className="rail-stat-key">GROUNDED</span>
              <span className="rail-stat-val mono">
                {totalGroundedJobs}{" "}
                {totalGroundedJobs === 1 ? "role" : "roles"}
              </span>
            </div>
          </div>

          <div className="rail-tip-box">
            Refine naturally: “remote only”, “include fintech”, or “location
            doesn’t matter”.
          </div>
        </div>
      </aside>
    </div>
  );
}
