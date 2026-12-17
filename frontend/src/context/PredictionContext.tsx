import React, { createContext, useContext, useState } from "react";
import type { PredictionResponse } from "../types/api";

interface LatestPredictionState {
  prediction: PredictionResponse | null;
  previewDataUrl: string | null;
}

interface PredictionContextValue {
  latest: LatestPredictionState;
  setLatestPrediction: (prediction: PredictionResponse, previewDataUrl: string | null) => void;
  clearLatestPrediction: () => void;
}

const PredictionContext = createContext<PredictionContextValue | undefined>(undefined);

export function PredictionProvider({ children }: { children: React.ReactNode }) {
  const [latest, setLatest] = useState<LatestPredictionState>({
    prediction: null,
    previewDataUrl: null,
  });

  const setLatestPrediction = (prediction: PredictionResponse, previewDataUrl: string | null) => {
    setLatest({ prediction, previewDataUrl });
  };

  const clearLatestPrediction = () => {
    setLatest({ prediction: null, previewDataUrl: null });
  };

  return (
    <PredictionContext.Provider value={{ latest, setLatestPrediction, clearLatestPrediction }}>
      {children}
    </PredictionContext.Provider>
  );
}

export function usePredictionContext(): PredictionContextValue {
  const ctx = useContext(PredictionContext);
  if (!ctx) {
    throw new Error("usePredictionContext must be used inside PredictionProvider");
  }
  return ctx;
}
