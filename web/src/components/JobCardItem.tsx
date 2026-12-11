import {
  ArrowUpRight,
  Bookmark,
  BookmarkCheck,
  Briefcase,
  MapPin,
  X,
} from "lucide-react";
import type { JobDetailResponse } from "../lib/api";
import type { JobCardData } from "../lib/sse";

interface JobCardItemProps {
  card: JobCardData;
  detail?: JobDetailResponse;
  isSaved: boolean;
  isDismissed: boolean;
  rankPosition: number;
  onSave: (jobId: string, rankPosition: number) => void;
  onDismiss: (jobId: string, rankPosition: number) => void;
  onApplyClick: (jobId: string, rankPosition: number) => void;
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

function formatLocation(
  card: JobCardData,
  detail?: JobDetailResponse,
): string | null {
  if (detail) {
    const parts = [detail.city, detail.country].filter(Boolean);
    if (parts.length > 0) return parts.join(", ");
    if (detail.location_raw) return detail.location_raw;
  }
  return card.location_raw || null;
}

export function JobCardItem({
  card,
  detail,
  isSaved,
  isDismissed,
  rankPosition,
  onSave,
  onDismiss,
  onApplyClick,
}: JobCardItemProps) {
  const title = detail?.title ?? card.title;
  const companyName = detail?.company_name ?? card.company_name;
  const remoteType = detail?.remote_type ?? card.remote_type;
  const seniority = detail?.seniority ?? card.seniority;
  const employmentType = detail?.employment_type ?? card.employment_type;
  const skills =
    detail && detail.skills.length > 0 ? detail.skills : card.skills ?? [];
  const safeApplyUrl = getSafeExternalUrl(detail?.apply_url ?? card.apply_url);
  const locationLabel = formatLocation(card, detail);
  const isHighMatch = card.match_score >= 80;

  return (
    <article
      className={isDismissed ? "job-card job-card--dismissed" : "job-card"}
      aria-label={
        title && companyName ? `${title} at ${companyName}` : "Recommended job"
      }
    >
      <div>
        <div className="job-card-head">
          <div style={{ minWidth: 0 }}>
            <h3 className="job-card-title">
              {title ?? "Loading role details…"}
            </h3>
            <p className="job-card-company">
              {companyName ?? card.job_id.slice(0, 8)}
            </p>
          </div>

          <span
            className={
              isHighMatch
                ? "match-badge match-badge--high"
                : "match-badge match-badge--mid"
            }
          >
            {card.match_score}% MATCH
          </span>
        </div>

        {(locationLabel || remoteType || seniority || skills.length > 0) && (
          <div className="job-meta-row" style={{ marginTop: "10px" }}>
            {locationLabel && (
              <span className="meta-tag">
                <MapPin size={11} strokeWidth={1.5} aria-hidden="true" />
                <span>{locationLabel}</span>
              </span>
            )}
            {remoteType && <span className="meta-tag">{remoteType}</span>}
            {(seniority || employmentType) && (
              <span className="meta-tag">
                <Briefcase size={11} strokeWidth={1.5} aria-hidden="true" />
                <span>
                  {[seniority, employmentType].filter(Boolean).join(" · ")}
                </span>
              </span>
            )}
            {skills.slice(0, 4).map((skill) => (
              <span key={skill} className="meta-tag" translate="no">
                {skill}
              </span>
            ))}
          </div>
        )}

        <div className="job-explanation" style={{ marginTop: "12px" }}>
          <div>
            <span className="job-explanation-label">Why it matches</span>
            <p className="job-explanation-text">{card.why_match}</p>
          </div>

          {card.gaps && (
            <div>
              <span className="job-explanation-label">Gaps to note</span>
              <p className="job-explanation-text job-explanation-text--gap">
                {card.gaps}
              </p>
            </div>
          )}
        </div>
      </div>

      <div className="job-card-actions">
        <div className="job-card-actions-left">
          <button
            type="button"
            className={
              isSaved
                ? "btn btn-sm btn-ghost btn-saved-active"
                : "btn btn-sm btn-ghost"
            }
            onClick={() => onSave(card.job_id, rankPosition)}
            disabled={isDismissed}
            aria-pressed={isSaved}
          >
            {isSaved ? (
              <BookmarkCheck size={13} strokeWidth={1.5} aria-hidden="true" />
            ) : (
              <Bookmark size={13} strokeWidth={1.5} aria-hidden="true" />
            )}
            <span>{isSaved ? "Saved" : "Save"}</span>
          </button>

          <button
            type="button"
            className="btn btn-sm btn-ghost"
            onClick={() => onDismiss(card.job_id, rankPosition)}
            disabled={isDismissed}
          >
            <X size={13} strokeWidth={1.5} aria-hidden="true" />
            <span>{isDismissed ? "Dismissed" : "Dismiss"}</span>
          </button>
        </div>

        {safeApplyUrl ? (
          <a
            href={safeApplyUrl}
            target="_blank"
            rel="noreferrer"
            className="apply-link"
            onClick={() => onApplyClick(card.job_id, rankPosition)}
          >
            <span>Apply</span>
            <ArrowUpRight size={13} strokeWidth={1.75} aria-hidden="true" />
          </a>
        ) : (
          <span className="meta-tag">No apply link</span>
        )}
      </div>
    </article>
  );
}
