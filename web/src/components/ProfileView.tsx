import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, Save } from "lucide-react";
import {
  getProfile,
  updateProfile,
  type ProfileResponse,
  type RemotePreference,
} from "../lib/api";

const SENIORITY_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "", label: "Not specified" },
  { value: "intern", label: "Intern" },
  { value: "junior", label: "Junior" },
  { value: "mid", label: "Mid-level" },
  { value: "senior", label: "Senior" },
  { value: "lead", label: "Lead / Staff" },
];

const REMOTE_OPTIONS: ReadonlyArray<{
  value: "" | RemotePreference;
  label: string;
}> = [
  { value: "", label: "Not specified" },
  { value: "remote_only", label: "Remote only" },
  { value: "hybrid_ok", label: "Hybrid OK" },
  { value: "onsite_ok", label: "Onsite OK" },
  { value: "any", label: "Any arrangement" },
];

const EMPLOYMENT_OPTIONS: ReadonlyArray<{ value: string; label: string }> = [
  { value: "full_time", label: "Full-time" },
  { value: "internship", label: "Internship" },
  { value: "contract", label: "Contract" },
  { value: "part_time", label: "Part-time" },
];

function parseCommaList(raw: string): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const key = trimmed.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(trimmed);
  }
  return out;
}

export function ProfileView() {
  const [profile, setProfile] = useState<ProfileResponse | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{
    kind: "success" | "error";
    message: string;
  } | null>(null);

  const [headline, setHeadline] = useState("");
  const [summary, setSummary] = useState("");
  const [skillsText, setSkillsText] = useState("");
  const [yearsExperience, setYearsExperience] = useState("");
  const [targetRolesText, setTargetRolesText] = useState("");
  const [locationsText, setLocationsText] = useState("");
  const [remotePreference, setRemotePreference] = useState<"" | RemotePreference>(
    "",
  );
  const [seniority, setSeniority] = useState("");
  const [employmentTypes, setEmploymentTypes] = useState<string[]>([]);

  useEffect(() => {
    let active = true;
    setIsLoading(true);
    setLoadError(null);

    getProfile()
      .then((data) => {
        if (!active) return;
        setProfile(data);
        setHeadline(data.headline ?? "");
        setSummary(data.summary ?? "");
        setSkillsText(data.skills.join(", "));
        setYearsExperience(
          data.years_experience !== null && data.years_experience !== undefined
            ? String(data.years_experience)
            : "",
        );
        setTargetRolesText(data.target_roles.join(", "));
        setLocationsText(data.preferred_locations.join(", "));
        setRemotePreference(data.remote_preference ?? "");
        setSeniority(data.seniority ?? "");
        setEmploymentTypes(data.employment_types);
      })
      .catch((err) => {
        if (!active) return;
        setLoadError(
          err instanceof Error
            ? err.message
            : "Unable to load candidate profile.",
        );
      })
      .finally(() => {
        if (active) setIsLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  function toggleEmploymentType(value: string) {
    setEmploymentTypes((prev) =>
      prev.includes(value) ? prev.filter((v) => v !== value) : [...prev, value],
    );
  }

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setIsSaving(true);
    setFeedback(null);

    const trimmedYears = yearsExperience.trim();
    let parsedYears: number | null = null;
    if (trimmedYears !== "") {
      const numeric = Number(trimmedYears);
      if (Number.isNaN(numeric) || numeric < 0 || numeric > 70) {
        setFeedback({
          kind: "error",
          message: "Years of experience must be between 0 and 70.",
        });
        setIsSaving(false);
        return;
      }
      parsedYears = numeric;
    }

    try {
      const updated = await updateProfile({
        headline: headline.trim() || null,
        summary: summary.trim() || null,
        skills: parseCommaList(skillsText),
        years_experience: parsedYears,
        target_roles: parseCommaList(targetRolesText),
        preferred_locations: parseCommaList(locationsText),
        remote_preference: remotePreference || null,
        employment_types: employmentTypes,
        seniority: seniority || null,
      });
      setProfile(updated);
      setFeedback({
        kind: "success",
        message: "Profile saved & embedding updated",
      });
    } catch (err) {
      setFeedback({
        kind: "error",
        message:
          err instanceof Error
            ? err.message
            : "Failed to save profile changes.",
      });
    } finally {
      setIsSaving(false);
    }
  }

  const parsedSkills = parseCommaList(skillsText);
  const parsedRoles = parseCommaList(targetRolesText);
  const parsedLocations = parseCommaList(locationsText);

  return (
    <section className="section-page" aria-label="Candidate profile">
      <div className="section-header">
        <div>
          <span className="kicker-pill" style={{ marginBottom: 0 }} translate="no">
            <span className="kicker-dot" aria-hidden="true" />
            <span>04 / CANDIDATE PROFILE</span>
          </span>
          <h1 className="section-title">Candidate Profile</h1>
          <p className="section-desc">
            Soft-boosts search ranking and recomputes your 768-dim profile
            embedding on save.
          </p>
        </div>

        {profile && (
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <span className="meta-tag mono">v{profile.version}</span>
            <span className="meta-tag mono">
              {profile.has_profile_embedding
                ? "Embedding active"
                : "Embedding empty"}
            </span>
          </div>
        )}
      </div>

      {isLoading ? (
        <div className="empty-state-panel" role="status" aria-live="polite">
          <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
            <Loader2
              size={16}
              strokeWidth={1.5}
              className="spin"
              aria-hidden="true"
            />
            <span>Loading profile…</span>
          </div>
        </div>
      ) : loadError ? (
        <div className="status-feedback status-feedback--error" role="alert">
          <AlertCircle size={16} strokeWidth={1.5} aria-hidden="true" />
          <span>{loadError}</span>
        </div>
      ) : (
        <form className="profile-form" onSubmit={handleSubmit}>
          <div className="profile-grid">
            <div className="field-group field-group--full">
              <label htmlFor="profile-headline" className="field-label">
                Headline
              </label>
              <input
                id="profile-headline"
                name="headline"
                type="text"
                className="field-control"
                value={headline}
                onChange={(e) => setHeadline(e.target.value)}
                placeholder="Backend Engineer · Python, PostgreSQL & Distributed Systems…"
                autoComplete="off"
              />
            </div>

            <div className="field-group">
              <label htmlFor="profile-seniority" className="field-label">
                Seniority
              </label>
              <select
                id="profile-seniority"
                name="seniority"
                className="field-control"
                value={seniority}
                onChange={(e) => setSeniority(e.target.value)}
              >
                {SENIORITY_OPTIONS.map((opt) => (
                  <option key={opt.value || "unset"} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label htmlFor="profile-remote" className="field-label">
                Remote Preference
              </label>
              <select
                id="profile-remote"
                name="remote_preference"
                className="field-control"
                value={remotePreference}
                onChange={(e) =>
                  setRemotePreference(e.target.value as "" | RemotePreference)
                }
              >
                {REMOTE_OPTIONS.map((opt) => (
                  <option key={opt.value || "unset"} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label htmlFor="profile-years" className="field-label">
                Years of Experience
              </label>
              <input
                id="profile-years"
                name="years_experience"
                type="number"
                inputMode="decimal"
                min={0}
                max={70}
                step={0.5}
                className="field-control field-control--mono"
                value={yearsExperience}
                onChange={(e) => setYearsExperience(e.target.value)}
                placeholder="0.5…"
              />
            </div>

            <div className="field-group">
              <span className="field-label">Employment Types</span>
              <div className="toggle-pills-row">
                {EMPLOYMENT_OPTIONS.map((opt) => {
                  const active = employmentTypes.includes(opt.value);
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      className={
                        active
                          ? "toggle-pill toggle-pill--active"
                          : "toggle-pill"
                      }
                      aria-pressed={active}
                      onClick={() => toggleEmploymentType(opt.value)}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="field-group field-group--full">
              <label htmlFor="profile-skills" className="field-label">
                Skills (comma-separated)
              </label>
              <input
                id="profile-skills"
                name="skills"
                type="text"
                className="field-control field-control--mono"
                value={skillsText}
                onChange={(e) => setSkillsText(e.target.value)}
                placeholder="Python, PostgreSQL, FastAPI, TypeScript, React…"
                autoComplete="off"
                spellCheck={false}
              />
              {parsedSkills.length > 0 && (
                <div className="chip-list">
                  {parsedSkills.map((skill) => (
                    <span key={skill} className="tag-chip" translate="no">
                      {skill}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="field-group">
              <label htmlFor="profile-roles" className="field-label">
                Target Roles (comma-separated)
              </label>
              <input
                id="profile-roles"
                name="target_roles"
                type="text"
                className="field-control"
                value={targetRolesText}
                onChange={(e) => setTargetRolesText(e.target.value)}
                placeholder="Backend Engineer, Platform Intern…"
                autoComplete="off"
              />
              {parsedRoles.length > 0 && (
                <div className="chip-list">
                  {parsedRoles.map((role) => (
                    <span key={role} className="tag-chip">
                      {role}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="field-group">
              <label htmlFor="profile-locations" className="field-label">
                Preferred Locations (comma-separated)
              </label>
              <input
                id="profile-locations"
                name="preferred_locations"
                type="text"
                className="field-control"
                value={locationsText}
                onChange={(e) => setLocationsText(e.target.value)}
                placeholder="Bengaluru, Remote, Hyderabad…"
                autoComplete="off"
              />
              {parsedLocations.length > 0 && (
                <div className="chip-list">
                  {parsedLocations.map((loc) => (
                    <span key={loc} className="tag-chip">
                      {loc}
                    </span>
                  ))}
                </div>
              )}
            </div>

            <div className="field-group field-group--full">
              <label htmlFor="profile-summary" className="field-label">
                Summary
              </label>
              <textarea
                id="profile-summary"
                name="summary"
                className="textarea-control"
                value={summary}
                onChange={(e) => setSummary(e.target.value)}
                placeholder="Summarize your core experience, preferred domain, and hard constraints…"
              />
            </div>
          </div>

          <div className="profile-footer">
            <div style={{ flex: 1, minWidth: "200px" }}>
              {feedback && (
                <div
                  className={
                    feedback.kind === "success"
                      ? "status-feedback status-feedback--success"
                      : "status-feedback status-feedback--error"
                  }
                  role="status"
                  aria-live="polite"
                >
                  {feedback.kind === "success" ? (
                    <CheckCircle2
                      size={15}
                      strokeWidth={1.5}
                      aria-hidden="true"
                    />
                  ) : (
                    <AlertCircle
                      size={15}
                      strokeWidth={1.5}
                      aria-hidden="true"
                    />
                  )}
                  <span>{feedback.message}</span>
                </div>
              )}
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={isSaving}
            >
              {isSaving ? (
                <>
                  <Loader2
                    size={14}
                    strokeWidth={1.5}
                    className="spin"
                    aria-hidden="true"
                  />
                  <span>Saving…</span>
                </>
              ) : (
                <>
                  <Save size={14} strokeWidth={1.5} aria-hidden="true" />
                  <span>Save Profile</span>
                </>
              )}
            </button>
          </div>
        </form>
      )}
    </section>
  );
}
