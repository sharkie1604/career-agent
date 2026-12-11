import { useMemo } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  Bookmark,
  Briefcase,
  Loader2,
  MapPin,
  Search,
  Trash2,
} from "lucide-react";
import type { SavedJobItem } from "../lib/api";

interface SavedJobsViewProps {
  items: SavedJobItem[];
  isLoading: boolean;
  error: string | null;
  onRefresh: () => void;
  onRemove: (jobId: string) => void;
  onApplyClick: (jobId: string) => void;
  onGoToSearch: () => void;
}

function getSafeExternalUrl(raw: string | null | undefined): string | null {
  if (!raw) return null;
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "http:" || parsed.protocol === "https:") {
      return parsed.toString();
    }
  } catch {
    // Ignore invalid URLs.
  }
  return null;
}

function formatLocation(item: SavedJobItem): string | null {
  const parts = [item.city, item.country].filter(Boolean);
  if (parts.length > 0) return parts.join(", ");
  return item.location_raw || null;
}

export function SavedJobsView({
  items,
  isLoading,
  error,
  onRefresh,
  onRemove,
  onApplyClick,
  onGoToSearch,
}: SavedJobsViewProps) {
  const dateFormatter = useMemo(
    () =>
      new Intl.DateTimeFormat(undefined, {
        month: "short",
        day: "numeric",
        year: "numeric",
      }),
    [],
  );

  return (
    <section className="section-page" aria-label="Saved jobs">
      <div className="section-header">
        <div>
          <span className="kicker-pill" style={{ marginBottom: 0 }} translate="no">
            <span className="kicker-dot" aria-hidden="true" />
            <span>03 / SAVED ROLES</span>
          </span>
          <h1 className="section-title">Saved Jobs</h1>
          <p className="section-desc">
            Active postings bookmarked during your search sessions.
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span className="meta-tag mono">
            {items.length} {items.length === 1 ? "role" : "roles"}
          </span>
          <button
            type="button"
            className="btn btn-sm btn-secondary"
            onClick={onRefresh}
            disabled={isLoading}
          >
            {isLoading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
      </div>

      {error && (
        <div className="status-feedback status-feedback--error" role="alert">
          <AlertCircle size={16} strokeWidth={1.5} aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {isLoading && items.length === 0 ? (
        <div className="empty-state-panel" role="status" aria-live="polite">
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <Loader2
              size={16}
              strokeWidth={1.5}
              className="spin"
              aria-hidden="true"
            />
            <span>Loading saved roles…</span>
          </div>
        </div>
      ) : items.length === 0 ? (
        <div className="empty-state-panel">
          <Bookmark
            size={20}
            strokeWidth={1.5}
            style={{ color: "var(--accent-primary)" }}
            aria-hidden="true"
          />
          <h2>No saved roles yet</h2>
          <p>
            Save matching roles directly from search results to review and apply
            later.
          </p>
          <button
            type="button"
            className="btn btn-primary"
            style={{ marginTop: "6px" }}
            onClick={onGoToSearch}
          >
            <Search size={14} strokeWidth={1.5} aria-hidden="true" />
            <span>Start a job search</span>
          </button>
        </div>
      ) : (
        <div className="job-cards-grid">
          {items.map((item) => {
            const locationLabel = formatLocation(item);
            const safeApplyUrl = getSafeExternalUrl(item.apply_url);
            const savedDate = item.saved_at
              ? dateFormatter.format(new Date(item.saved_at))
              : null;

            return (
              <article key={item.id} className="job-card">
                <div>
                  <div className="job-card-head">
                    <div style={{ minWidth: 0 }}>
                      <h2 className="job-card-title">{item.title}</h2>
                      <p className="job-card-company">{item.company_name}</p>
                    </div>
                    {savedDate && (
                      <span className="meta-tag mono">Saved {savedDate}</span>
                    )}
                  </div>

                  <div className="job-meta-row" style={{ marginTop: "10px" }}>
                    {locationLabel && (
                      <span className="meta-tag">
                        <MapPin size={11} strokeWidth={1.5} aria-hidden="true" />
                        <span>{locationLabel}</span>
                      </span>
                    )}
                    <span className="meta-tag">{item.remote_type}</span>
                    <span className="meta-tag">
                      <Briefcase
                        size={11}
                        strokeWidth={1.5}
                        aria-hidden="true"
                      />
                      <span>
                        {item.seniority} · {item.employment_type}
                      </span>
                    </span>
                  </div>

                  {item.skills.length > 0 && (
                    <div className="chip-list" style={{ marginTop: "12px" }}>
                      {item.skills.slice(0, 8).map((skill) => (
                        <span key={skill} className="tag-chip" translate="no">
                          {skill}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <div className="job-card-actions">
                  <button
                    type="button"
                    className="btn btn-sm btn-ghost"
                    onClick={() => onRemove(item.id)}
                  >
                    <Trash2 size={13} strokeWidth={1.5} aria-hidden="true" />
                    <span>Remove</span>
                  </button>

                  {safeApplyUrl ? (
                    <a
                      href={safeApplyUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="apply-link"
                      onClick={() => onApplyClick(item.id)}
                    >
                      <span>Apply</span>
                      <ArrowUpRight
                        size={13}
                        strokeWidth={1.75}
                        aria-hidden="true"
                      />
                    </a>
                  ) : (
                    <span className="meta-tag">No apply link</span>
                  )}
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
