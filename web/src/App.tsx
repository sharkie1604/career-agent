import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ByokModal } from "./components/ByokModal";
import { ChatWorkspace, type ChatTurnEntry } from "./components/ChatWorkspace";
import { ConfirmResetModal } from "./components/ConfirmResetModal";
import { HeaderBar, type WorkspaceTab } from "./components/HeaderBar";
import { ProfileView } from "./components/ProfileView";
import { SavedJobsView } from "./components/SavedJobsView";
import { StarterWorkspace } from "./components/StarterWorkspace";
import {
  bootAnonymousSession,
  createConversation,
  deleteAccount,
  fetchHealth,
  getConversationMessages,
  getJobDetail,
  listConversations,
  listSavedJobs,
  logJobInteraction,
  submitMessageFeedback,
  type ConversationSummary,
  type HealthResponse,
  type JobDetailResponse,
  type SavedJobItem,
  type SessionState,
} from "./lib/api";
import { loadByokConfig, type ByokConfig } from "./lib/byok";
import {
  streamConversationTurn,
  type ErrorEventData,
  type FinalAnswerData,
  type StatusEventData,
} from "./lib/sse";

export function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("search");
  const [session, setSession] = useState<SessionState | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [byokConfig, setByokConfig] = useState<ByokConfig | null>(() =>
    loadByokConfig(),
  );
  const [isByokOpen, setIsByokOpen] = useState(false);
  const [isResetOpen, setIsResetOpen] = useState(false);
  const [isResetting, setIsResetting] = useState(false);
  const [resetError, setResetError] = useState<string | null>(null);

  // Conversation & SSE state
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<
    string | null
  >(null);
  const [turns, setTurns] = useState<ChatTurnEntry[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamStatus, setStreamStatus] = useState<StatusEventData | null>(
    null,
  );
  const [streamError, setStreamError] = useState<ErrorEventData | null>(null);
  const streamAbortRef = useRef<AbortController | null>(null);

  // Saved jobs & job details cache
  const [savedJobs, setSavedJobs] = useState<SavedJobItem[]>([]);
  const [isSavedLoading, setIsSavedLoading] = useState(false);
  const [savedError, setSavedError] = useState<string | null>(null);
  const [dismissedJobIds, setDismissedJobIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [jobDetailsCache, setJobDetailsCache] = useState<
    Record<string, JobDetailResponse>
  >({});
  const jobDetailsCacheRef = useRef<Record<string, JobDetailResponse>>({});
  const inFlightJobsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    jobDetailsCacheRef.current = jobDetailsCache;
  }, [jobDetailsCache]);

  const savedJobIds = useMemo(
    () => new Set(savedJobs.map((item) => item.id)),
    [savedJobs],
  );

  const hydrateJobDetails = useCallback((jobIds: string[]) => {
    for (const jobId of jobIds) {
      if (!jobId) continue;
      if (
        jobDetailsCacheRef.current[jobId] ||
        inFlightJobsRef.current.has(jobId)
      ) {
        continue;
      }
      inFlightJobsRef.current.add(jobId);
      getJobDetail(jobId)
        .then((detail) => {
          setJobDetailsCache((prev) => {
            const next = { ...prev, [jobId]: detail };
            jobDetailsCacheRef.current = next;
            return next;
          });
        })
        .catch(() => {
          // Keep graceful fallback on transient detail errors.
        })
        .finally(() => {
          inFlightJobsRef.current.delete(jobId);
        });
    }
  }, []);

  const refreshSavedJobs = useCallback(async () => {
    setIsSavedLoading(true);
    setSavedError(null);
    try {
      const items = await listSavedJobs();
      setSavedJobs(items);
    } catch (err) {
      setSavedError(
        err instanceof Error ? err.message : "Failed to fetch saved roles.",
      );
    } finally {
      setIsSavedLoading(false);
    }
  }, []);

  const refreshConversations = useCallback(async () => {
    try {
      const list = await listConversations();
      setConversations(list);
    } catch {
      // Non-fatal if offline.
    }
  }, []);

  useEffect(() => {
    let active = true;

    bootAnonymousSession()
      .then((nextSession) => {
        if (!active) return;
        setSession(nextSession);
        void refreshConversations();
        void refreshSavedJobs();
      })
      .catch(() => {
        // Backend may be offline during isolated static preview.
      });

    fetchHealth()
      .then((nextHealth) => {
        if (active) {
          setHealth(nextHealth);
          setHealthError(false);
        }
      })
      .catch(() => {
        if (active) setHealthError(true);
      });

    return () => {
      active = false;
      streamAbortRef.current?.abort();
    };
  }, [refreshConversations, refreshSavedJobs]);

  useEffect(() => {
    if (activeTab === "saved" && session) {
      void refreshSavedJobs();
    }
  }, [activeTab, session, refreshSavedJobs]);

  const handleSelectConversation = useCallback(
    async (conversationId: string) => {
      streamAbortRef.current?.abort();
      setIsStreaming(false);
      setStreamStatus(null);
      setStreamError(null);
      setActiveConversationId(conversationId);

      try {
        const items = await getConversationMessages(conversationId);
        const mapped: ChatTurnEntry[] = [];
        const jobIdsToHydrate: string[] = [];

        for (const msg of items) {
          if (msg.role === "user") {
            mapped.push({
              id: msg.id,
              role: "user",
              content: msg.content ?? "",
            });
          } else if (msg.role === "assistant") {
            const structured = msg.structured
              ? ({
                  message: msg.structured.message ?? msg.content ?? "",
                  jobs: msg.structured.jobs ?? [],
                  follow_up_question: msg.structured.follow_up_question ?? null,
                  memory_updates: msg.structured.memory_updates ?? [],
                  message_id: msg.id,
                  conversation_id: msg.conversation_id,
                } satisfies FinalAnswerData)
              : undefined;
            if (structured) {
              for (const card of structured.jobs) {
                if (!card.title || !card.company_name) {
                  jobIdsToHydrate.push(card.job_id);
                }
              }
            }
            mapped.push({
              id: msg.id,
              role: "assistant",
              content: structured?.message ?? msg.content ?? "",
              structured,
              model: msg.model,
            });
          }
        }

        setTurns(mapped);
        hydrateJobDetails(jobIdsToHydrate);
      } catch (err) {
        setStreamError({
          detail:
            err instanceof Error
              ? err.message
              : "Failed to load conversation messages.",
        });
      }
    },
    [hydrateJobDetails],
  );

  const handleSendMessage = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || isStreaming) return;

      setActiveTab("search");
      setStreamError(null);
      setStreamStatus({
        stage: "thinking",
        detail: "Initializing grounded search…",
      });
      setIsStreaming(true);

      const optimisticUserTurn: ChatTurnEntry = {
        id: `local-user-${Date.now()}`,
        role: "user",
        content: trimmed,
      };
      setTurns((prev) => [...prev, optimisticUserTurn]);

      let targetConversationId = activeConversationId;
      try {
        if (!targetConversationId) {
          const created = await createConversation(trimmed.slice(0, 80));
          targetConversationId = created.id;
          setActiveConversationId(created.id);
          setConversations((prev) => [created, ...prev]);
        }
      } catch (err) {
        setIsStreaming(false);
        setStreamStatus(null);
        setStreamError({
          detail:
            err instanceof Error
              ? err.message
              : "Unable to create conversation thread.",
        });
        return;
      }

      const controller = new AbortController();
      streamAbortRef.current = controller;

      try {
        await streamConversationTurn(
          targetConversationId,
          trimmed,
          byokConfig,
          {
            onStatus: (status) => {
              setStreamStatus(status);
            },
            onFinal: (finalAnswer) => {
              const jobIds = finalAnswer.jobs
                .filter((j) => !j.title || !j.company_name)
                .map((j) => j.job_id);
              if (jobIds.length > 0) {
                hydrateJobDetails(jobIds);
              }

              setTurns((prev) => [
                ...prev,
                {
                  id: finalAnswer.message_id,
                  role: "assistant",
                  content: finalAnswer.message,
                  structured: finalAnswer,
                  model: byokConfig?.model ?? null,
                },
              ]);

              if (finalAnswer.memory_updates.length > 0) {
                // Keep saved list/profile fresh if the agent updated state via tools.
                void refreshSavedJobs();
              }
              void refreshConversations();
            },
            onError: (err) => {
              setStreamError(err);
            },
          },
          controller.signal,
        );
      } catch (err) {
        if (!controller.signal.aborted) {
          setStreamError({
            detail:
              err instanceof Error
                ? err.message
                : "Network error while streaming response.",
          });
        }
      } finally {
        if (streamAbortRef.current === controller) {
          streamAbortRef.current = null;
        }
        setIsStreaming(false);
        setStreamStatus(null);
      }
    },
    [
      activeConversationId,
      byokConfig,
      hydrateJobDetails,
      isStreaming,
      refreshConversations,
      refreshSavedJobs,
    ],
  );

  function handleNewSearch() {
    streamAbortRef.current?.abort();
    setIsStreaming(false);
    setStreamStatus(null);
    setStreamError(null);
    setActiveConversationId(null);
    setTurns([]);
    setActiveTab("search");
  }

  async function handleFeedback(messageId: string, rating: -1 | 1) {
    setTurns((prev) =>
      prev.map((turn) =>
        turn.id === messageId ? { ...turn, feedback: rating } : turn,
      ),
    );
    try {
      await submitMessageFeedback(messageId, rating);
    } catch {
      // Revert only if persistence fails.
      setTurns((prev) =>
        prev.map((turn) =>
          turn.id === messageId ? { ...turn, feedback: null } : turn,
        ),
      );
    }
  }

  async function handleSaveJob(jobId: string, rankPosition: number) {
    const detail = jobDetailsCache[jobId];
    if (!savedJobIds.has(jobId) && detail) {
      setSavedJobs((prev) => [
        {
          id: detail.id,
          source: detail.source,
          company_name: detail.company_name,
          title: detail.title,
          location_raw: detail.location_raw,
          city: detail.city,
          country: detail.country,
          remote_type: detail.remote_type,
          employment_type: detail.employment_type,
          seniority: detail.seniority,
          skills: detail.skills,
          salary_min: detail.salary_min,
          salary_max: detail.salary_max,
          salary_currency: detail.salary_currency,
          apply_url: detail.apply_url,
          posted_at: detail.posted_at,
          status: detail.status,
          saved_at: new Date().toISOString(),
        },
        ...prev,
      ]);
    }
    try {
      await logJobInteraction(jobId, "saved", { rankPosition });
      if (!detail) {
        void refreshSavedJobs();
      }
    } catch {
      void refreshSavedJobs();
    }
  }

  async function handleDismissJob(jobId: string, rankPosition?: number) {
    setDismissedJobIds((prev) => {
      const next = new Set(prev);
      next.add(jobId);
      return next;
    });
    setSavedJobs((prev) => prev.filter((item) => item.id !== jobId));

    try {
      await logJobInteraction(jobId, "dismissed", { rankPosition });
    } catch {
      void refreshSavedJobs();
    }
  }

  function handleApplyJobClick(jobId: string, rankPosition?: number) {
    void logJobInteraction(jobId, "clicked", {
      keepalive: true,
      rankPosition,
    }).catch(() => {
      // Non-blocking external apply click tracking.
    });
  }

  async function handleConfirmReset() {
    setIsResetting(true);
    setResetError(null);
    streamAbortRef.current?.abort();

    try {
      const freshSession = await deleteAccount();
      setSession(freshSession);
      setByokConfig(null);
      setConversations([]);
      setActiveConversationId(null);
      setTurns([]);
      setSavedJobs([]);
      setDismissedJobIds(new Set());
      setJobDetailsCache({});
      jobDetailsCacheRef.current = {};
      setIsStreaming(false);
      setStreamStatus(null);
      setStreamError(null);
      setIsResetOpen(false);
      setActiveTab("search");
    } catch (err) {
      setResetError(
        err instanceof Error
          ? err.message
          : "Unable to reset session right now.",
      );
    } finally {
      setIsResetting(false);
    }
  }

  const isStarterView =
    activeTab === "search" && turns.length === 0 && !isStreaming;
  const isChatView = activeTab === "search" && !isStarterView;

  useEffect(() => {
    document.documentElement.classList.toggle("chat-locked", isChatView);
    return () => {
      document.documentElement.classList.remove("chat-locked");
    };
  }, [isChatView]);

  return (
    <div className={isChatView ? "app-shell app-shell--chat" : "app-shell"}>
      <a href="#workspace-main" className="skip-link">
        Skip to workspace
      </a>

      <HeaderBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        healthError={healthError}
        byokConfig={byokConfig}
        showNewSearch={turns.length > 0 || activeConversationId !== null}
        savedCount={savedJobs.length}
        onNewSearch={handleNewSearch}
        onOpenByok={() => setIsByokOpen(true)}
        onRequestReset={() => {
          setResetError(null);
          setIsResetOpen(true);
        }}
      />

      <main
        id="workspace-main"
        className={
          isStarterView
            ? "workspace-main workspace-main--starter"
            : isChatView
              ? "workspace-main workspace-main--chat"
              : "workspace-main"
        }
        data-session-id={session?.userId ?? ""}
      >
        {activeTab === "search" &&
          (isStarterView ? (
            <StarterWorkspace
              byokConfig={byokConfig}
              onOpenByok={() => setIsByokOpen(true)}
              onSubmitQuery={handleSendMessage}
            />
          ) : (
            <ChatWorkspace
              byokConfig={byokConfig}
              conversations={conversations}
              activeConversationId={activeConversationId}
              turns={turns}
              savedJobIds={savedJobIds}
              dismissedJobIds={dismissedJobIds}
              jobDetailsCache={jobDetailsCache}
              isStreaming={isStreaming}
              streamStatus={streamStatus}
              streamError={streamError}
              onSendMessage={handleSendMessage}
              onSelectConversation={handleSelectConversation}
              onOpenByok={() => setIsByokOpen(true)}
              onFeedback={handleFeedback}
              onSaveJob={handleSaveJob}
              onDismissJob={handleDismissJob}
              onApplyJobClick={handleApplyJobClick}
            />
          ))}

        {activeTab === "saved" && (
          <SavedJobsView
            items={savedJobs}
            isLoading={isSavedLoading}
            error={savedError}
            onRefresh={() => void refreshSavedJobs()}
            onRemove={(jobId) => void handleDismissJob(jobId)}
            onApplyClick={(jobId) => handleApplyJobClick(jobId)}
            onGoToSearch={() => setActiveTab("search")}
          />
        )}

        {activeTab === "profile" && <ProfileView />}
      </main>

      <ByokModal
        isOpen={isByokOpen}
        initialConfig={byokConfig}
        onClose={() => setIsByokOpen(false)}
        onSaved={(next) => setByokConfig(next)}
      />

      <ConfirmResetModal
        isOpen={isResetOpen}
        isResetting={isResetting}
        error={resetError}
        onCancel={() => setIsResetOpen(false)}
        onConfirm={handleConfirmReset}
      />
    </div>
  );
}

export default App;
