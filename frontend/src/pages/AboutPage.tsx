import { useEffect, useState } from "react";
import { Cpu, Database, Layers, Sparkles } from "lucide-react";
import { fetchModelInfo } from "../services/api";
import type { ModelInfoResponse } from "../types/api";

export function AboutPage() {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchModelInfo()
      .then((data) => {
        if (active) setModelInfo(data);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load model info.");
      });
    return () => {
      active = false;
    };
  }, []);

  const comparison = modelInfo?.evaluation_summary?.model_comparison ?? {};

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">About WasteClassifierAI</h1>
        <p className="text-sm text-forest-700">
          Project #35 in a 100-project AI/ML engineering portfolio—built end-to-end with PyTorch,
          Grad-CAM explainability, FastAPI, SQLite, and React + TypeScript.
        </p>
      </div>

      <section className="grid grid-cols-1 gap-6 md:grid-cols-3">
        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <Database className="h-6 w-6 text-emerald-600" />
          <h2 className="mt-3 text-base font-bold text-forest-900">Dataset & Deduplication</h2>
          <p className="mt-1.5 text-xs leading-relaxed text-forest-700">
            Trained on the open-source TrashNet dataset (MIT license) across 6 classes: Cardboard,
            Glass, Metal, Paper, Plastic, and Trash. Exact SHA-256 and perceptual dHash duplicates
            are removed prior to stratified 70/15/15 splitting to prevent data leakage.
          </p>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <Cpu className="h-6 w-6 text-emerald-600" />
          <h2 className="mt-3 text-base font-bold text-forest-900">Model Comparison</h2>
          <p className="mt-1.5 text-xs leading-relaxed text-forest-700">
            A custom 4-block BaselineCNN trained from scratch is benchmarked against a transfer-learned
            MobileNetV3-Large model with ImageNet weights, and the winning checkpoint is selected on
            held-out test Macro F1 and Accuracy.
          </p>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <Sparkles className="h-6 w-6 text-emerald-600" />
          <h2 className="mt-3 text-base font-bold text-forest-900">Visual Explainability</h2>
          <p className="mt-1.5 text-xs leading-relaxed text-forest-700">
            Grad-CAM extracts gradients flowing into the final convolutional feature map to overlay a
            spatial attention heatmap directly onto each classified waste image.
          </p>
        </div>
      </section>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {modelInfo && (
        <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm space-y-5">
          <div className="flex items-center gap-2">
            <Layers className="h-5 w-5 text-emerald-700" />
            <h2 className="text-lg font-bold text-forest-900">Live Model & Evaluation Metrics</h2>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 text-xs">
            <div className="rounded-xl bg-mint-50 p-3.5">
              <span className="text-forest-700">Selected Architecture</span>
              <p className="mt-1 text-sm font-bold text-forest-900">
                {modelInfo.selected_architecture}
              </p>
            </div>
            <div className="rounded-xl bg-mint-50 p-3.5">
              <span className="text-forest-700">Pretrained Weights</span>
              <p className="mt-1 text-sm font-bold text-forest-900">
                {modelInfo.used_pretrained_weights ? "ImageNet Pretrained" : "Trained From Scratch"}
              </p>
            </div>
            <div className="rounded-xl bg-mint-50 p-3.5">
              <span className="text-forest-700">Parameters</span>
              <p className="mt-1 text-sm font-bold text-forest-900">
                {modelInfo.total_parameters.toLocaleString()}
              </p>
            </div>
            <div className="rounded-xl bg-mint-50 p-3.5">
              <span className="text-forest-700">Input Resolution</span>
              <p className="mt-1 text-sm font-bold text-forest-900">
                {modelInfo.preprocessing.image_size} × {modelInfo.preprocessing.image_size} RGB
              </p>
            </div>
          </div>

          {Object.keys(comparison).length > 0 && (
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-green-100 text-left text-xs">
                <thead className="bg-mint-50 font-bold uppercase text-forest-800">
                  <tr>
                    <th className="px-4 py-2.5">Model</th>
                    <th className="px-4 py-2.5">Test Accuracy</th>
                    <th className="px-4 py-2.5">Macro Precision</th>
                    <th className="px-4 py-2.5">Macro Recall</th>
                    <th className="px-4 py-2.5">Macro F1</th>
                    <th className="px-4 py-2.5">Best Epoch</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-green-100">
                  {Object.entries(comparison).map(([arch, stats]) => (
                    <tr key={arch}>
                      <td className="px-4 py-2.5 font-semibold text-forest-900">
                        {arch}
                        {arch === modelInfo.selected_architecture && (
                          <span className="ml-2 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-bold text-emerald-800">
                            Selected
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-2.5 font-bold">
                        {(stats.test_accuracy * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5">{(stats.macro_precision * 100).toFixed(2)}%</td>
                      <td className="px-4 py-2.5">{(stats.macro_recall * 100).toFixed(2)}%</td>
                      <td className="px-4 py-2.5 font-semibold">
                        {(stats.macro_f1 * 100).toFixed(2)}%
                      </td>
                      <td className="px-4 py-2.5">
                        {stats.best_epoch} / {stats.epochs}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
