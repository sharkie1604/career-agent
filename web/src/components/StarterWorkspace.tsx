import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Code2,
  Database,
  Layers,
  SlidersHorizontal,
} from "lucide-react";
import { hasUsableByokConfig, type ByokConfig } from "../lib/byok";
import { AgentMascot, type MascotState } from "./AgentMascot";
import { ThinkingOrb, type OrbMode } from "./ThinkingOrb";

interface StarterWorkspaceProps {
  byokConfig: ByokConfig | null;
  onOpenByok: () => void;
}

const EXAMPLE_CHIPS: ReadonlyArray<{
  label: string;
  query: string;
  icon: "code" | "layers" | "db";
}> = [
  {
    label: "Backend internship · Bengaluru or remote",
    query:
      "Backend internship in Bengaluru or remote, Python and Postgres, excluding fintech",
    icon: "code",
  },
  {
    label: "Remote junior full-stack · React & Node",
    query: "Remote junior full-stack roles with React and Node.js",
    icon: "layers",
  },
  {
    label: "Data engineering · SQL & Python",
    query: "Data engineering internships with SQL and Python",
    icon: "db",
  },
];

export function StarterWorkspace({
  byokConfig,
  onOpenByok,
}: StarterWorkspaceProps) {
  const [prompt, setPrompt] = useState("");
  const [submitNotice, setSubmitNotice] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const hasKey = hasUsableByokConfig(byokConfig);
  const isTyping = prompt.trim().length > 0;
  const isQueued = Boolean(submitNotice);

  const orbMode: OrbMode = isQueued
    ? "thinking"
    : isTyping
      ? "typing"
      : "idle";

  const orbIntensity = isQueued
    ? 1
    : Math.min(1, prompt.trim().length / 72);

  const mascotState: MascotState = !hasKey
    ? "needs-key"
    : isQueued
      ? "thinking"
      : isTyping
        ? "typing"
        : "ready";

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        textareaRef.current?.focus();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  function handleSelectExample(query: string) {
    setPrompt(query);
    setSubmitNotice(null);
    textareaRef.current?.focus();
  }

  function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!prompt.trim()) return;
    if (!hasKey) {
      onOpenByok();
      return;
    }
    setSubmitNotice(
      "Query structured and queued. Live SSE streaming lands in Task 11.2.",
    );
  }

  return (
    <section className="studio-hero" aria-label="Job search studio">
      <div className="hero-left">
        <span className="kicker-pill" translate="no">
          <span className="kicker-dot" aria-hidden="true" />
          <span>01 / GROUNDED CAREER SEARCH</span>
        </span>

        <h1 className="hero-headline">
          <span className="hero-headline-primary">Search verified roles</span>
          <span className="hero-headline-muted">by stack &amp; constraints.</span>
        </h1>

        <p className="hero-subtitle">
          Hybrid semantic and full-text retrieval over live Greenhouse and Lever
          boards, grounded directly in verified postings.
        </p>

        <form className="composer-box" onSubmit={handleSubmit}>
          <label htmlFor="job-search-prompt" className="skip-link">
            Job search prompt
          </label>
          <textarea
            ref={textareaRef}
            id="job-search-prompt"
            name="prompt"
            className="composer-textarea"
            value={prompt}
            onChange={(e) => {
              setPrompt(e.target.value);
              if (submitNotice) setSubmitNotice(null);
            }}
            placeholder="Describe your target role, stack, location, or exclusions…"
            rows={3}
          />

          <div className="composer-toolbar">
            <div className="composer-toolbar-left">
              <AgentMascot
                state={mascotState}
                byokConfig={byokConfig}
                onClick={onOpenByok}
              />
              <span className="shortcut-kbd" aria-hidden="true">
                ⌘K
              </span>
            </div>

            <button
              type="submit"
              className="btn btn-primary"
              disabled={!prompt.trim()}
            >
              <span>{hasKey ? "Search roles" : "Set key to search"}</span>
              <ArrowRight size={14} strokeWidth={1.75} aria-hidden="true" />
            </button>
          </div>
        </form>

        {submitNotice && (
          <p
            className="status-feedback status-feedback--success"
            role="status"
            aria-live="polite"
            style={{ width: "100%", marginTop: "12px", marginBottom: 0 }}
          >
            {submitNotice}
          </p>
        )}

        <div className="examples-grid" aria-label="Example job search queries">
          {EXAMPLE_CHIPS.map((chip) => (
            <button
              key={chip.label}
              type="button"
              className="example-pill"
              onClick={() => handleSelectExample(chip.query)}
            >
              {chip.icon === "code" && (
                <Code2
                  size={13}
                  strokeWidth={1.5}
                  className="example-pill-icon"
                  aria-hidden="true"
                />
              )}
              {chip.icon === "layers" && (
                <Layers
                  size={13}
                  strokeWidth={1.5}
                  className="example-pill-icon"
                  aria-hidden="true"
                />
              )}
              {chip.icon === "db" && (
                <Database
                  size={13}
                  strokeWidth={1.5}
                  className="example-pill-icon"
                  aria-hidden="true"
                />
              )}
              <span>{chip.label}</span>
            </button>
          ))}
        </div>

        {!hasKey && (
          <div className="byok-strip" role="region" aria-label="BYOK setup notice">
            <div className="byok-strip-content">
              <span className="byok-strip-kicker" translate="no">
                02 / ACTIVE BYOK ENGINE
              </span>
              <p className="byok-strip-text">
                API keys stay in this browser’s{" "}
                <code className="mono">localStorage</code> and travel only via
                request headers.
              </p>
              <div className="byok-strip-links">
                <a
                  className="inline-link"
                  href="https://aistudio.google.com/app/apikey"
                  target="_blank"
                  rel="noreferrer"
                >
                  <span>Google AI Studio</span>
                  <ArrowUpRight size={12} strokeWidth={1.5} aria-hidden="true" />
                </a>
                <a
                  className="inline-link"
                  href="https://console.groq.com/keys"
                  target="_blank"
                  rel="noreferrer"
                >
                  <span>Groq Console</span>
                  <ArrowUpRight size={12} strokeWidth={1.5} aria-hidden="true" />
                </a>
              </div>
            </div>

            <button
              type="button"
              className="btn btn-secondary"
              onClick={onOpenByok}
            >
              <SlidersHorizontal size={13} strokeWidth={1.5} aria-hidden="true" />
              <span>Configure key</span>
            </button>
          </div>
        )}
      </div>

      <ThinkingOrb mode={orbMode} intensity={orbIntensity} hasKey={hasKey} />
    </section>
  );
}
