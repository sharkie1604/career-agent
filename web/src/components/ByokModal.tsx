import { useEffect, useState } from "react";
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Eye,
  EyeOff,
  Loader2,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import {
  clearByokConfig,
  DEFAULT_MODELS_BY_PROVIDER,
  PROVIDER_OPTIONS,
  saveByokConfig,
  type ByokConfig,
  type LlmProvider,
} from "../lib/byok";
import { validateByokKey } from "../lib/api";

interface ByokModalProps {
  isOpen: boolean;
  initialConfig: ByokConfig | null;
  onClose: () => void;
  onSaved: (config: ByokConfig | null) => void;
}

export function ByokModal({
  isOpen,
  initialConfig,
  onClose,
  onSaved,
}: ByokModalProps) {
  const [provider, setProvider] = useState<LlmProvider>(
    initialConfig?.provider ?? "gemini",
  );
  const [model, setModel] = useState<string>(
    initialConfig?.model ?? DEFAULT_MODELS_BY_PROVIDER.gemini,
  );
  const [apiKey, setApiKey] = useState<string>(initialConfig?.apiKey ?? "");
  const [showKey, setShowKey] = useState(false);
  const [isValidating, setIsValidating] = useState(false);
  const [feedback, setFeedback] = useState<{
    kind: "success" | "error";
    message: string;
  } | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setProvider(initialConfig?.provider ?? "gemini");
    setModel(
      initialConfig?.model ??
        DEFAULT_MODELS_BY_PROVIDER[initialConfig?.provider ?? "gemini"],
    );
    setApiKey(initialConfig?.apiKey ?? "");
    setShowKey(false);
    setFeedback(null);
  }, [isOpen, initialConfig]);

  useEffect(() => {
    if (!isOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const selectedMeta = PROVIDER_OPTIONS.find((p) => p.id === provider);
  const requiresKey = selectedMeta?.requiresKey ?? true;
  const presetModels = selectedMeta?.presetModels ?? [
    DEFAULT_MODELS_BY_PROVIDER[provider],
  ];

  function handleProviderChange(nextProvider: LlmProvider) {
    setProvider(nextProvider);
    setModel(DEFAULT_MODELS_BY_PROVIDER[nextProvider]);
    if (
      initialConfig &&
      nextProvider !== initialConfig.provider &&
      apiKey === initialConfig.apiKey
    ) {
      setApiKey("");
    }
    setFeedback(null);
  }

  async function handleValidateAndSave(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (requiresKey && !apiKey.trim()) {
      setFeedback({
        kind: "error",
        message: "Enter an API key for the selected provider before testing.",
      });
      return;
    }

    setIsValidating(true);
    setFeedback(null);

    const candidate: ByokConfig = {
      provider,
      apiKey: apiKey.trim(),
      model: model.trim() || DEFAULT_MODELS_BY_PROVIDER[provider],
    };

    try {
      const result = await validateByokKey(candidate);
      if (result.valid) {
        const saved = saveByokConfig({
          ...candidate,
          model: result.model || candidate.model,
        });
        onSaved(saved);
        const latencyPart =
          typeof result.latency_ms === "number"
            ? ` (${result.latency_ms} ms)`
            : "";
        setFeedback({
          kind: "success",
          message: `Verified · ${result.provider}/${result.model}${latencyPart}`,
        });
      } else {
        setFeedback({
          kind: "error",
          message:
            result.detail ||
            "Key validation failed. Check your API key and model name.",
        });
      }
    } catch (err) {
      setFeedback({
        kind: "error",
        message:
          err instanceof Error
            ? err.message
            : "Network error while validating key. Confirm the backend is running.",
      });
    } finally {
      setIsValidating(false);
    }
  }

  function handleClear() {
    clearByokConfig();
    setApiKey("");
    setFeedback(null);
    onSaved(null);
  }

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="modal-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="byok-modal-title"
      >
        <div className="modal-header">
          <div className="modal-title-group">
            <span className="modal-kicker" translate="no">
              02 / ACTIVE BYOK ENGINE
            </span>
            <h2 id="byok-modal-title" className="modal-title">
              API Settings &amp; Model Selection
            </h2>
          </div>
          <button
            type="button"
            className="modal-close"
            onClick={onClose}
            aria-label="Close modal"
          >
            <X size={16} strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>

        <form onSubmit={handleValidateAndSave}>
          <div className="modal-body">
            <div className="field-group">
              <label htmlFor="byok-provider" className="field-label">
                Provider
              </label>
              <select
                id="byok-provider"
                name="provider"
                className="field-control"
                value={provider}
                onChange={(e) =>
                  handleProviderChange(e.target.value as LlmProvider)
                }
              >
                {PROVIDER_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label htmlFor="byok-model" className="field-label">
                Model
              </label>
              <input
                id="byok-model"
                name="model"
                type="text"
                className="field-control field-control--mono"
                value={model}
                onChange={(e) => setModel(e.target.value)}
                placeholder={`${DEFAULT_MODELS_BY_PROVIDER[provider]}…`}
                autoComplete="off"
                spellCheck={false}
              />
              <div className="model-presets" role="group" aria-label="Model presets">
                {presetModels.map((preset) => {
                  const isSelected = model.trim() === preset;
                  return (
                    <button
                      key={preset}
                      type="button"
                      className={
                        isSelected
                          ? "model-preset-chip model-preset-chip--active mono"
                          : "model-preset-chip mono"
                      }
                      onClick={() => {
                        setModel(preset);
                        setFeedback(null);
                      }}
                    >
                      {preset}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="field-group">
              <label htmlFor="byok-api-key" className="field-label">
                API Key {requiresKey ? "" : "(Optional for Ollama)"}
              </label>
              <div className="input-with-action">
                <input
                  id="byok-api-key"
                  name="apiKey"
                  type={showKey ? "text" : "password"}
                  className="field-control field-control--mono"
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={
                    requiresKey ? "Paste your provider API key…" : "Not required…"
                  }
                  autoComplete="off"
                  spellCheck={false}
                />
                <button
                  type="button"
                  className="input-action-btn"
                  onClick={() => setShowKey((prev) => !prev)}
                  aria-label={showKey ? "Hide API key" : "Show API key"}
                >
                  {showKey ? (
                    <EyeOff size={15} strokeWidth={1.5} aria-hidden="true" />
                  ) : (
                    <Eye size={15} strokeWidth={1.5} aria-hidden="true" />
                  )}
                </button>
              </div>
              <p className="field-hint">
                <span>Free tier keys:</span>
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
              </p>
            </div>

            <div className="privacy-callout">
              <ShieldCheck
                size={16}
                strokeWidth={1.5}
                className="privacy-callout-icon"
                aria-hidden="true"
              />
              <span>
                Your API key is stored only in this browser’s{" "}
                <code className="mono">localStorage</code> and sent per request
                via HTTPS headers. CareerAgent never logs or stores keys in its
                database.
              </span>
            </div>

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
                    size={16}
                    strokeWidth={1.5}
                    aria-hidden="true"
                    style={{ flexShrink: 0, marginTop: "1px" }}
                  />
                ) : (
                  <AlertCircle
                    size={16}
                    strokeWidth={1.5}
                    aria-hidden="true"
                    style={{ flexShrink: 0, marginTop: "1px" }}
                  />
                )}
                <span className="mono">{feedback.message}</span>
              </div>
            )}
          </div>

          <div className="modal-footer">
            <button
              type="button"
              className="btn btn-ghost"
              onClick={handleClear}
              disabled={isValidating}
            >
              <Trash2 size={14} strokeWidth={1.5} aria-hidden="true" />
              <span>Clear key</span>
            </button>

            <div className="modal-footer-right">
              <button
                type="button"
                className="btn btn-secondary"
                onClick={onClose}
              >
                Close
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={isValidating}
              >
                {isValidating ? (
                  <>
                    <Loader2
                      size={14}
                      strokeWidth={1.5}
                      className="spin"
                      aria-hidden="true"
                    />
                    <span>Testing…</span>
                  </>
                ) : (
                  <span>Test &amp; Save Key</span>
                )}
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
