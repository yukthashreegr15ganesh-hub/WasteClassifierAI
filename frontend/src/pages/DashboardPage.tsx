import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Camera,
  CheckCircle2,
  Clock,
  Sparkles,
} from "lucide-react";
import { fetchHistory, fetchModelInfo } from "../services/api";
import type { HistoryResponse, ModelInfoResponse } from "../types/api";
import { formatDateTime, getCategoryStyle } from "../utils/categoryTheme";

const ALL_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"];

export function DashboardPage() {
  const [history, setHistory] = useState<HistoryResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const [histData, infoData] = await Promise.all([fetchHistory(100), fetchModelInfo()]);
        if (active) {
          setHistory(histData);
          setModelInfo(infoData);
        }
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Failed to load dashboard data.");
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const totalPredictions = history?.summary.total_predictions ?? 0;
  const mostFrequent = history?.summary.most_frequent_category;
  const distribution = history?.summary.category_distribution ?? {};
  const recentItems = history?.items.slice(0, 5) ?? [];
  const selectedMetrics = modelInfo?.evaluation_summary?.selected_model_test_metrics;

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <section className="rounded-2xl border border-green-200 bg-gradient-to-br from-emerald-50 via-white to-green-100 p-6 shadow-sm sm:p-8">
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-center">
          <div className="max-w-2xl space-y-3">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-300 bg-white px-3 py-1 text-xs font-semibold text-emerald-800">
              <Sparkles className="h-3.5 w-3.5 text-emerald-600" />
              Project #35 · PyTorch + FastAPI + Grad-CAM
            </span>
            <h1 className="text-2xl font-bold tracking-tight text-forest-900 sm:text-4xl">
              Classify Waste. Enable Smarter Recycling.
            </h1>
            <p className="text-sm leading-relaxed text-forest-700 sm:text-base">
              Upload an image of packaging or waste to identify whether it belongs in Cardboard,
              Glass, Metal, Paper, Plastic, or Trash—complete with confidence scores, Grad-CAM
              visual explanations, and disposal guidance.
            </p>
          </div>
          <div className="flex flex-wrap gap-3">
            <Link
              to="/classify"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-600 px-6 py-3.5 text-base font-semibold text-white shadow-sm transition hover:bg-emerald-700 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:ring-offset-2"
            >
              <Camera className="h-5 w-5" />
              Classify Waste Image
              <ArrowRight className="h-4 w-4" />
            </Link>
            <Link
              to="/guide"
              className="inline-flex items-center justify-center rounded-xl border border-green-300 bg-white px-5 py-3.5 text-sm font-semibold text-forest-900 transition hover:bg-mint-50"
            >
              View Category Guide
            </Link>
          </div>
        </div>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
        >
          Unable to connect to backend API: {error}
        </div>
      )}

      {/* KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-emerald-700">
            <span>Total Predictions</span>
            <Activity className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 text-3xl font-bold text-forest-900">
            {loading ? "..." : totalPredictions}
          </p>
          <p className="mt-1 text-xs text-forest-700">Stored in local SQLite history</p>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-emerald-700">
            <span>Most Detected Category</span>
            <BarChart3 className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 text-3xl font-bold capitalize text-forest-900">
            {loading ? "..." : mostFrequent || "None yet"}
          </p>
          <p className="mt-1 text-xs text-forest-700">
            {mostFrequent
              ? `${distribution[mostFrequent] || 0} recorded classifications`
              : "Classify an image to start tracking"}
          </p>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-emerald-700">
            <span>Active Model</span>
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 truncate text-xl font-bold text-forest-900">
            {loading ? "..." : modelInfo?.selected_architecture || "Unavailable"}
          </p>
          <p className="mt-1 text-xs text-forest-700">
            {modelInfo?.gradcam_supported ? "Grad-CAM explainability active" : "Standard inference"}
          </p>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-wide text-emerald-700">
            <span>Held-Out Test Accuracy</span>
            <Sparkles className="h-4 w-4 text-emerald-600" />
          </div>
          <p className="mt-2 text-3xl font-bold text-forest-900">
            {loading
              ? "..."
              : selectedMetrics?.test_accuracy !== undefined
                ? `${(selectedMetrics.test_accuracy * 100).toFixed(1)}%`
                : "N/A"}
          </p>
          <p className="mt-1 text-xs text-forest-700">
            {selectedMetrics?.test_samples
              ? `Evaluated on ${selectedMetrics.test_samples} unseen TrashNet images`
              : "See About page for full report"}
          </p>
        </div>
      </section>

      {/* Distribution + Recent Predictions */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-lg font-bold text-forest-900">Category Distribution</h2>
              <p className="text-xs text-forest-700">
                Breakdown of all saved predictions across the 6 target classes
              </p>
            </div>
            <BarChart3 className="h-5 w-5 text-emerald-600" />
          </div>

          <div className="space-y-3.5">
            {ALL_CLASSES.map((cat) => {
              const count = distribution[cat] || 0;
              const pct = totalPredictions > 0 ? Math.round((count / totalPredictions) * 100) : 0;
              const style = getCategoryStyle(cat);
              return (
                <div key={cat} className="space-y-1">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium capitalize text-forest-900">{style.label}</span>
                    <span className="text-xs font-semibold text-forest-700">
                      {count} ({pct}%)
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-mint-100">
                    <div
                      className={`h-full rounded-full transition-all ${style.barClass}`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h2 className="text-lg font-bold text-forest-900">Recent Predictions</h2>
              <p className="text-xs text-forest-700">Latest images classified by the model</p>
            </div>
            <Link
              to="/history"
              className="text-xs font-semibold text-emerald-700 hover:underline"
            >
              View All
            </Link>
          </div>

          {recentItems.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-green-200 bg-mint-50 p-8 text-center">
              <Clock className="h-8 w-8 text-emerald-600" />
              <p className="mt-2 text-sm font-semibold text-forest-900">No predictions yet</p>
              <p className="mt-1 text-xs text-forest-700">
                Upload a waste image in the Classifier to see live predictions here.
              </p>
              <Link
                to="/classify"
                className="mt-4 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-700"
              >
                Go to Classifier
              </Link>
            </div>
          ) : (
            <ul className="divide-y divide-green-100">
              {recentItems.map((item) => {
                const style = getCategoryStyle(item.predicted_category);
                return (
                  <li key={item.id} className="flex items-center justify-between gap-3 py-3">
                    <div className="min-w-0">
                      <p className="truncate text-sm font-semibold text-forest-900">
                        {item.image_filename}
                      </p>
                      <p className="text-xs text-forest-700">{formatDateTime(item.created_at)}</p>
                    </div>
                    <div className="flex items-center gap-2.5 shrink-0">
                      <span
                        className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold capitalize ${style.badgeClass}`}
                      >
                        {item.predicted_category}
                      </span>
                      <span className="text-xs font-bold text-forest-900">
                        {item.confidence.toFixed(1)}%
                      </span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </section>
    </div>
  );
}
