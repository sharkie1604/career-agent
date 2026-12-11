import { useEffect } from "react";
import { Loader2, X } from "lucide-react";

interface ConfirmResetModalProps {
  isOpen: boolean;
  isResetting: boolean;
  error: string | null;
  onCancel: () => void;
  onConfirm: () => void;
}

export function ConfirmResetModal({
  isOpen,
  isResetting,
  error,
  onCancel,
  onConfirm,
}: ConfirmResetModalProps) {
  useEffect(() => {
    if (!isOpen) return;
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape" && !isResetting) {
        onCancel();
      }
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, isResetting, onCancel]);

  if (!isOpen) return null;

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget && !isResetting) onCancel();
      }}
    >
      <div
        className="modal-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="reset-modal-title"
      >
        <div className="modal-header">
          <div className="modal-title-group">
            <span className="modal-kicker" translate="no">
              SESSION CONTROL
            </span>
            <h2 id="reset-modal-title" className="modal-title">
              Reset Session &amp; Delete Data
            </h2>
          </div>
          <button
            type="button"
            className="modal-close"
            onClick={onCancel}
            disabled={isResetting}
            aria-label="Close confirmation"
          >
            <X size={16} strokeWidth={1.5} aria-hidden="true" />
          </button>
        </div>

        <div className="modal-body">
          <p
            style={{
              margin: 0,
              fontSize: "13.5px",
              color: "var(--ink-secondary)",
            }}
          >
            This will permanently erase your current anonymous user profile,
            saved jobs, and conversation history from the server, clear your
            stored BYOK API key from this browser, and start a fresh session.
          </p>

          {error && (
            <div
              className="status-feedback status-feedback--error"
              role="status"
              aria-live="polite"
            >
              {error}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <span />
          <div className="modal-footer-right">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={onCancel}
              disabled={isResetting}
            >
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-danger"
              onClick={onConfirm}
              disabled={isResetting}
            >
              {isResetting ? (
                <>
                  <Loader2
                    size={14}
                    strokeWidth={1.5}
                    className="spin"
                    aria-hidden="true"
                  />
                  <span>Deleting…</span>
                </>
              ) : (
                <span>Delete Data &amp; Reset</span>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
