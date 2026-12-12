import { KeyRound, Plus, RotateCcw, SlidersHorizontal } from "lucide-react";
import { hasUsableByokConfig, type ByokConfig } from "../lib/byok";
import type { HealthResponse } from "../lib/api";

export type WorkspaceTab = "search" | "saved" | "profile";

interface HeaderBarProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  health: HealthResponse | null;
  healthError: boolean;
  byokConfig: ByokConfig | null;
  showNewSearch: boolean;
  savedCount?: number;
  onNewSearch: () => void;
  onOpenByok: () => void;
  onRequestReset: () => void;
}

const TABS: ReadonlyArray<{ id: WorkspaceTab; label: string }> = [
  { id: "search", label: "Search" },
  { id: "saved", label: "Saved" },
  { id: "profile", label: "Profile" },
];

export function HeaderBar({
  activeTab,
  onSelectTab,
  health,
  healthError,
  byokConfig,
  showNewSearch,
  savedCount,
  onNewSearch,
  onOpenByok,
  onRequestReset,
}: HeaderBarProps) {
  const isHealthy = health?.status === "ok" && health?.db === "connected";
  const isStale = health?.status === "degraded" && health?.db === "connected";
  const isChecking = !health && !healthError;
  const hasKey = hasUsableByokConfig(byokConfig);

  const healthDotClass = isChecking
    ? "health-dot health-dot--checking"
    : isHealthy
      ? "health-dot health-dot--ok"
      : isStale
        ? "health-dot health-dot--stale"
        : "health-dot health-dot--degraded";

  const healthLabel = isChecking
    ? "CHECKING"
    : isHealthy
      ? "INDEX LIVE"
      : isStale
        ? "INDEX STALE"
        : "INDEX OFFLINE";

  return (
    <header className="header-bar">
      <div className="header-inner">
        <div className="header-brand">
          <span className="brand-lockup">
            <span className="brand-mark" aria-hidden="true">
              <svg width="13" height="13" viewBox="0 0 14 14" fill="none">
                <rect
                  x="1.5"
                  y="1.5"
                  width="4.5"
                  height="4.5"
                  rx="1"
                  fill="#F4F4F5"
                />
                <rect
                  x="8"
                  y="1.5"
                  width="4.5"
                  height="4.5"
                  rx="1"
                  stroke="#71717A"
                  strokeWidth="1.2"
                />
                <rect
                  x="1.5"
                  y="8"
                  width="4.5"
                  height="4.5"
                  rx="1"
                  stroke="#71717A"
                  strokeWidth="1.2"
                />
                <rect
                  x="8"
                  y="8"
                  width="4.5"
                  height="4.5"
                  rx="1"
                  fill="#D9825B"
                />
              </svg>
            </span>
            <span className="brand-wordmark" translate="no">
              CareerAgent
            </span>
          </span>

          <span
            className="health-pill"
            title={
              health
                ? `API ${health.status} · DB ${health.db} (${health.env})${
                    typeof health.active_jobs === "number"
                      ? ` · ${health.active_jobs} active jobs`
                      : ""
                  }${
                    typeof health.index_age_hours === "number"
                      ? ` · index age ${health.index_age_hours}h`
                      : ""
                  }`
                : "Checking backend index status"
            }
          >
            <span className={healthDotClass} aria-hidden="true" />
            <span>{healthLabel}</span>
          </span>
        </div>

        <nav className="header-nav" aria-label="Workspace views" role="tablist">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              className="nav-tab"
              onClick={() => onSelectTab(tab.id)}
            >
              <span>{tab.label}</span>
              {tab.id === "saved" &&
                typeof savedCount === "number" &&
                savedCount > 0 && (
                  <span className="tab-count">{savedCount}</span>
                )}
            </button>
          ))}
        </nav>

        <div className="header-actions">
          {showNewSearch && (
            <button
              type="button"
              className="new-search-btn"
              onClick={onNewSearch}
            >
              <Plus size={13} strokeWidth={1.75} aria-hidden="true" />
              <span>New Search</span>
            </button>
          )}

          <button
            type="button"
            className={hasKey ? "byok-pill" : "byok-pill byok-pill--unset"}
            onClick={onOpenByok}
            aria-label="Active BYOK model configuration"
          >
            <KeyRound size={13} strokeWidth={1.5} aria-hidden="true" />
            <span className="byok-pill-label mono" translate="no">
              {hasKey && byokConfig
                ? `${byokConfig.provider} · ${byokConfig.model}`
                : "NO KEY SET"}
            </span>
          </button>

          <button
            type="button"
            className="btn-header-cta"
            onClick={onOpenByok}
          >
            <SlidersHorizontal size={13} strokeWidth={1.5} aria-hidden="true" />
            <span>API Settings</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={onRequestReset}
            aria-label="Reset session and delete data"
            title="Reset session and delete data"
          >
            <RotateCcw size={14} strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>
      </div>
    </header>
  );
}
