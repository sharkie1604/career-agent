import type { ByokConfig } from "../lib/byok";

export type MascotState =
  | "idle"
  | "typing"
  | "thinking"
  | "ready"
  | "needs-key";

interface AgentMascotProps {
  state: MascotState;
  byokConfig: ByokConfig | null;
  onClick: () => void;
}

export function AgentMascot({ state, byokConfig, onClick }: AgentMascotProps) {
  const statusLabel =
    state === "needs-key"
      ? "Configure BYOK key"
      : state === "thinking"
        ? "Prompt queued"
        : state === "typing"
          ? "Parsing constraints"
          : byokConfig
            ? `${byokConfig.provider} · ${byokConfig.model}`
            : "Agent ready";

  const eyeColor =
    state === "needs-key"
      ? "#FBBF24"
      : state === "typing" || state === "thinking"
        ? "#D9825B"
        : "#34D399";

  const avatarClass =
    state === "thinking"
      ? "mascot-avatar mascot-avatar--thinking"
      : state === "typing"
        ? "mascot-avatar mascot-avatar--typing"
        : "mascot-avatar";

  return (
    <button
      type="button"
      className="mascot-badge"
      onClick={onClick}
      aria-label={`Agent status: ${statusLabel}. Click to configure API model.`}
      title="Open BYOK Model & API Settings"
    >
      <span className={avatarClass} aria-hidden="true">
        <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
          <rect
            x="2"
            y="3.5"
            width="12"
            height="9"
            rx="3"
            stroke="#A1A1AA"
            strokeWidth="1.25"
          />
          <rect
            className="mascot-visor"
            x="4"
            y="5.75"
            width="8"
            height="4.5"
            rx="1.5"
            fill="#17171A"
          />
          <circle
            className="mascot-eye"
            cx="6.2"
            cy="8"
            r="1.05"
            fill={eyeColor}
          />
          <circle
            className="mascot-eye"
            cx="9.8"
            cy="8"
            r="1.05"
            fill={eyeColor}
          />
        </svg>
      </span>
      <span className="mascot-text mono" translate="no">
        {statusLabel}
      </span>
    </button>
  );
}
