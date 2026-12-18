import { useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type { ModelStatus } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  models: ModelStatus[];
  loadedModelId: string | null;
  depthModelId: string | null;
  offlineMode: boolean;
  onRefresh: () => Promise<void>;
}

export function ModelDialog({
  open,
  onClose,
  models,
  loadedModelId,
  depthModelId,
  offlineMode,
  onRefresh,
}: Props) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [errMsg, setErrMsg] = useState<string>("");

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  // Fallback light-dismiss for Safari (which lacks closedby="any")
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg || "closedBy" in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) dlg.close();
    };
    dlg.addEventListener("pointerdown", onDown);
    dlg.addEventListener("pointerup", onUp);
    return () => {
      dlg.removeEventListener("pointerdown", onDown);
      dlg.removeEventListener("pointerup", onUp);
    };
  }, []);

  const runAction = async (modelId: string, label: string, fn: () => Promise<void>) => {
    setBusyId(modelId);
    setErrMsg("");
    setStatusMsg(label);
    try {
      await fn();
      await onRefresh();
      setStatusMsg("Done.");
    } catch (e) {
      setErrMsg(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="models-dialog-title"
      onClose={() => {
        if (dialogRef.current) dialogRef.current.returnValue = "";
        onClose();
      }}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="dialog-header">
        <h1 id="models-dialog-title">Model Provisioning &amp; Checksums</h1>
        <form method="dialog">
          <button type="submit" autoFocus>
            Close
          </button>
        </form>
      </div>

      {busyId && <progress aria-label="Model operation in progress" />}
      <div role="status" aria-live="polite" style={{ fontSize: "0.85rem", color: "var(--muted)" }}>
        {statusMsg}
      </div>
      {errMsg && <div className="error-banner">{errMsg}</div>}

      {models.map((m) => {
        const isLoaded = loadedModelId === m.id || depthModelId === m.id;
        return (
          <div className="model-card" key={m.id}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
              <strong>{m.display_name}</strong>
              <span className={`pill ${m.downloaded ? "ok" : "warn"}`}>
                {isLoaded ? "Loaded in memory" : m.downloaded ? "Cached locally" : "Not downloaded"}
              </span>
            </div>
            <div style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
              Repo: <code>{m.repo_id}</code> · {m.quantization} · ~{m.approx_size_gb} GB (Disk: {m.disk_usage_mb} MB)
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--muted)" }}>
              Path: <code>{m.local_dir}</code> · SHA-256:{" "}
              {m.checksums_verified === true
                ? "Verified"
                : m.checksums_verified === false
                  ? "Mismatch"
                  : m.checksums_present
                    ? "Present (unverified)"
                    : "None"}
            </div>
            <div className="model-actions">
              <button
                type="button"
                disabled={busyId !== null || offlineMode}
                onClick={() =>
                  runAction(m.id, `Downloading ${m.repo_id}...`, async () => {
                    await api.provisionModel(m.id);
                  })
                }
              >
                {m.downloaded ? "Re-sync from HF" : "Download from HF"}
              </button>
              <button
                type="button"
                disabled={busyId !== null || !m.downloaded}
                onClick={() =>
                  runAction(m.id, `Verifying SHA-256 checksums for ${m.id}...`, async () => {
                    const res = await api.verifyModel(m.id);
                    if (!res.verified) {
                      throw new Error(`Checksum check returned: ${res.status}`);
                    }
                  })
                }
              >
                Verify SHA-256
              </button>
              {isLoaded ? (
                <button
                  type="button"
                  disabled={busyId !== null}
                  onClick={() =>
                    runAction(m.id, "Unloading model...", async () => {
                      await api.unloadModel(m.id);
                    })
                  }
                >
                  Unload
                </button>
              ) : (
                <button
                  type="button"
                  className="primary"
                  disabled={busyId !== null || !m.downloaded}
                  onClick={() =>
                    runAction(m.id, `Loading ${m.id}...`, async () => {
                      await api.loadModel(m.id);
                    })
                  }
                >
                  Load Model
                </button>
              )}
            </div>
          </div>
        );
      })}
    </dialog>
  );
}
