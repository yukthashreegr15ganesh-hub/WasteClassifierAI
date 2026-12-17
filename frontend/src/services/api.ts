import type {
  ClassesResponse,
  HealthResponse,
  HistoryResponse,
  ModelInfoResponse,
  PredictionResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function handleJsonResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const payload = await res.json();
      if (payload?.detail) {
        message = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
      }
    } catch {
      // Ignore parse failure and fall back to status message
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJsonResponse<HealthResponse>(res);
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const res = await fetch(`${API_BASE}/api/v1/model-info`);
  return handleJsonResponse<ModelInfoResponse>(res);
}

export async function fetchClasses(): Promise<ClassesResponse> {
  const res = await fetch(`${API_BASE}/api/v1/classes`);
  return handleJsonResponse<ClassesResponse>(res);
}

export async function classifyWasteImage(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`${API_BASE}/api/v1/predict`, {
    method: "POST",
    body: formData,
  });
  return handleJsonResponse<PredictionResponse>(res);
}

export async function fetchHistory(limit = 100): Promise<HistoryResponse> {
  const res = await fetch(`${API_BASE}/api/v1/history?limit=${limit}`);
  return handleJsonResponse<HistoryResponse>(res);
}

export async function deleteHistoryRecord(id: number): Promise<{ deleted: boolean; id: number; message: string }> {
  const res = await fetch(`${API_BASE}/api/v1/history/${id}`, {
    method: "DELETE",
  });
  return handleJsonResponse<{ deleted: boolean; id: number; message: string }>(res);
}
