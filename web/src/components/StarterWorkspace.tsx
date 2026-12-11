import { useEffect, useRef, useState } from "react";
import { ArrowRight, Code2, Database, Layers } from "lucide-react";
import {
  FrogMascot,
  type FrogMascotState,
} from "@/components/ui/ai-agent-mascot";
import { hasUsableByokConfig, type ByokConfig } from "../lib/byok";

interface StarterWorkspaceProps {
  byokConfig: ByokConfig | null;
  onOpenByok: () => void;
  onSubmitQuery: (query: string) => void;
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
  onSubmitQuery,
}: StarterWorkspaceProps) {
  const [prompt, setPrompt] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const hasKey = hasUsableByokConfig(byokConfig);
  const isTyping = prompt.trim().length > 0;

  const frogState: FrogMascotState = !hasKey
    ? "limit"
    : isTyping
      ? "thinking"
      : "idle";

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
    textareaRef.current?.focus();
  }

  function submitCurrentPrompt() {
    const trimmed = prompt.trim();
    if (!trimmed) return;
    if (!hasKey) {
      onOpenByok();
      return;
    }
    onSubmitQuery(trimmed);
  }

  function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    submitCurrentPrompt();
  }

  function handleTextareaKeyDown(
    event: React.KeyboardEvent<HTMLTextAreaElement>,
  ) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitCurrentPrompt();
    }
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
          <span className="hero-headline-muted">
            by stack &amp; constraints.
          </span>
        </h1>

        <p className="hero-subtitle">
          Hybrid semantic and full-text retrieval over live Greenhouse and Lever
          boards, grounded directly in verified postings.
        </p>

        <form className="composer-box" onSubmit={handleSubmit}>
          <div className="composer-top">
            <span className="composer-top-meta" translate="no">
              {byokConfig
                ? `${byokConfig.provider} · ${byokConfig.model}`
                : "CAREERAGENT"}
            </span>
            <button
              type="button"
              className="composer-model-trigger mono"
              onClick={onOpenByok}
            >
              {hasKey ? "BYOK READY" : "SET KEY IN SETTINGS"}
            </button>
          </div>

          <label htmlFor="job-search-prompt" className="skip-link">
            Job search prompt
          </label>
          <textarea
            ref={textareaRef}
            id="job-search-prompt"
            name="prompt"
            className="composer-textarea"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={handleTextareaKeyDown}
            placeholder="Describe your target role, stack, location, or exclusions…"
            rows={3}
          />

          <div className="composer-toolbar">
            <div className="composer-toolbar-left">
              <span className="shortcut-kbd" aria-hidden="true">
                ⌘K
              </span>
              <span className="composer-top-meta" translate="no">
                ENTER TO SEARCH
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
      </div>

      <div className="hero-mascot-col">
        <FrogMascot
          state={frogState}
          size={240}
          name="CareerAgent"
          followPointer
          statusLabels={{
            idle: "Ready to search",
            thinking: "Reading prompt…",
            limit: "Configure API key",
          }}
        />

        <div className="hero-mascot-telemetry">
          <span className="composer-top-meta" translate="no">
            {hasKey
              ? "HYBRID RRF + PGVECTOR READY"
              : "SET BYOK KEY TO START"}
          </span>
          {!hasKey && (
            <button
              type="button"
              className="btn btn-sm btn-secondary"
              onClick={onOpenByok}
            >
              Configure Key
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
