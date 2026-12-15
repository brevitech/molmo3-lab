import type { CapabilityMatrix, CapabilityMode, HardwareInfo, InferResult, ModelStatus } from "../types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) msg = body.detail;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    jsonFetch<{
      status: string;
      offline_mode: boolean;
      active_backend: string | null;
      loaded_model_id: string | null;
      capabilities: CapabilityMatrix | null;
    }>("/api/health"),

  system: () =>
    jsonFetch<{
      hardware: HardwareInfo;
      offline_mode: boolean;
      active_backend: string | null;
    }>("/api/system"),

  models: () =>
    jsonFetch<{
      models: ModelStatus[];
      loaded_model_id: string | null;
      active_backend: string | null;
    }>("/api/models"),

  provisionModel: (modelId: string) =>
    jsonFetch<{ status: string; model: ModelStatus }>(`/api/models/${modelId}/provision`, {
      method: "POST",
    }),

  verifyModel: (modelId: string) =>
    jsonFetch<{ model_id: string; status: string; verified: boolean; details: unknown[] }>(
      `/api/models/${modelId}/verify`,
      { method: "POST" },
    ),

  loadModel: (modelId: string) =>
    jsonFetch<{ status: string; info: Record<string, unknown>; capabilities: CapabilityMatrix }>(
      "/api/models/load",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_id: modelId }),
      },
    ),

  unloadModel: () => jsonFetch<{ status: string }>("/api/models/unload", { method: "POST" }),

  setOffline: (offline: boolean) =>
    jsonFetch<{ offline_mode: boolean }>("/api/settings/offline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ offline }),
    }),

  inferImage: async (params: {
    prompt: string;
    mode: CapabilityMode;
    files: File[];
    maxTokens?: number;
    temperature?: number;
  }): Promise<InferResult> => {
    const fd = new FormData();
    fd.append("prompt", params.prompt);
    fd.append("mode", params.mode);
    fd.append("max_tokens", String(params.maxTokens ?? 384));
    fd.append("temperature", String(params.temperature ?? 0.0));
    for (const file of params.files) {
      fd.append("images", file);
    }
    return jsonFetch<InferResult>("/api/infer", { method: "POST", body: fd });
  },

  inferVideo: async (params: {
    prompt: string;
    file: File;
    maxFrames?: number;
    maxFps?: number;
    maxTokens?: number;
  }): Promise<InferResult> => {
    const fd = new FormData();
    fd.append("prompt", params.prompt);
    fd.append("max_frames", String(params.maxFrames ?? 6));
    fd.append("max_fps", String(params.maxFps ?? 1.0));
    fd.append("max_tokens", String(params.maxTokens ?? 384));
    fd.append("video", params.file);
    return jsonFetch<InferResult>("/api/infer/video", { method: "POST", body: fd });
  },
};
