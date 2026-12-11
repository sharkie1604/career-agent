import { useEffect, useState } from "react";
import { ByokModal } from "./components/ByokModal";
import { ConfirmResetModal } from "./components/ConfirmResetModal";
import { HeaderBar, type WorkspaceTab } from "./components/HeaderBar";
import { StarterWorkspace } from "./components/StarterWorkspace";
import {
  bootAnonymousSession,
  deleteAccount,
  fetchHealth,
  type HealthResponse,
  type SessionState,
} from "./lib/api";
import { loadByokConfig, type ByokConfig } from "./lib/byok";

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

  useEffect(() => {
    let active = true;

    bootAnonymousSession()
      .then((nextSession) => {
        if (active) setSession(nextSession);
      })
      .catch(() => {
        // Backend may be offline during isolated frontend preview.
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
    };
  }, []);

  async function handleConfirmReset() {
    setIsResetting(true);
    setResetError(null);
    try {
      const freshSession = await deleteAccount();
      setSession(freshSession);
      setByokConfig(null);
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

  return (
    <div className="app-shell">
      <a href="#workspace-main" className="skip-link">
        Skip to workspace
      </a>

      <HeaderBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        healthError={healthError}
        byokConfig={byokConfig}
        onOpenByok={() => setIsByokOpen(true)}
        onRequestReset={() => {
          setResetError(null);
          setIsResetOpen(true);
        }}
      />

      <main
        id="workspace-main"
        className="workspace-main"
        data-session-id={session?.userId ?? ""}
      >
        {activeTab === "search" && (
          <StarterWorkspace
            byokConfig={byokConfig}
            onOpenByok={() => setIsByokOpen(true)}
          />
        )}

        {activeTab === "saved" && (
          <section className="placeholder-panel" aria-label="Saved jobs">
            <span className="kicker-pill" translate="no">
              <span className="kicker-dot" aria-hidden="true" />
              <span>03 / SAVED ROLES</span>
            </span>
            <h2>Saved Jobs</h2>
            <p>
              Bookmarked and dismissed roles will appear here in Task 11.2.
            </p>
          </section>
        )}

        {activeTab === "profile" && (
          <section className="placeholder-panel" aria-label="Candidate profile">
            <span className="kicker-pill" translate="no">
              <span className="kicker-dot" aria-hidden="true" />
              <span>04 / CANDIDATE PROFILE</span>
            </span>
            <h2>Candidate Profile</h2>
            <p>
              Editable skills, target roles, and location preferences will
              appear here in Task 11.2.
            </p>
          </section>
        )}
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
