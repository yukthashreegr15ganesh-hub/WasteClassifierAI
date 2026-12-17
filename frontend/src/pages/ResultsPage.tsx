import { Link } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Eye,
  Info,
  Recycle,
  Sparkles,
} from "lucide-react";
import { usePredictionContext } from "../context/PredictionContext";
import { formatBytes, formatDateTime, getCategoryStyle } from "../utils/categoryTheme";

export function ResultsPage() {
  const { latest } = usePredictionContext();
  const prediction = latest.prediction;

  if (!prediction) {
    return (
      <div className="mx-auto max-w-2xl rounded-2xl border border-green-200 bg-white p-8 text-center shadow-sm">
        <Sparkles className="mx-auto h-10 w-10 text-emerald-600" />
        <h1 className="mt-3 text-2xl font-bold text-forest-900">No Prediction Result Yet</h1>
        <p className="mt-2 text-sm text-forest-700">
          Upload a waste image in the classifier to inspect the predicted category, top-three
          probabilities, Grad-CAM heatmap, and recycling guidance.
        </p>
        <div className="mt-6 flex justify-center gap-3">
          <Link
            to="/classify"
            className="rounded-xl bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-emerald-700"
          >
            Classify an Image
          </Link>
          <Link
            to="/history"
            className="rounded-xl border border-green-300 bg-mint-50 px-5 py-2.5 text-sm font-semibold text-forest-900 hover:bg-mint-100"
          >
            View History
          </Link>
        </div>
      </div>
    );
  }

  const style = getCategoryStyle(prediction.predicted_category);
  const guidance = prediction.disposal_guidance;

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">Prediction Results</h1>
          <p className="text-xs text-forest-700">
            Prediction #{prediction.prediction_id} · {formatDateTime(prediction.created_at)} ·{" "}
            {prediction.image_metadata.filename} ({prediction.image_metadata.width}×
            {prediction.image_metadata.height}, {formatBytes(prediction.image_metadata.size_bytes)})
          </p>
        </div>
        <Link
          to="/classify"
          className="inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-emerald-700"
        >
          <ArrowLeft className="h-4 w-4" />
          Classify Another Image
        </Link>
      </div>

      {/* Primary Prediction + Top-3 */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm lg:col-span-1">
          <span className="text-xs font-semibold uppercase tracking-wide text-emerald-700">
            Predicted Waste Category
          </span>
          <div className="mt-3 flex items-center gap-3">
            <span
              className={`inline-flex rounded-xl border px-3.5 py-1.5 text-xl font-bold capitalize ${style.badgeClass}`}
            >
              {prediction.predicted_category}
            </span>
          </div>

          <div className="mt-5">
            <div className="flex items-baseline justify-between">
              <span className="text-sm font-medium text-forest-700">Confidence</span>
              <span className="text-3xl font-bold text-forest-900">
                {prediction.confidence.toFixed(2)}%
              </span>
            </div>
            <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-mint-100">
              <div
                className="h-full rounded-full bg-emerald-600"
                style={{ width: `${Math.min(100, Math.max(0, prediction.confidence))}%` }}
              />
            </div>
          </div>

          <div className="mt-6 rounded-xl border border-emerald-200 bg-mint-50 p-4">
            <p className="text-xs font-semibold uppercase tracking-wide text-emerald-800">
              Suggested Bin
            </p>
            <p className="mt-1 text-sm font-bold text-forest-900">{guidance.bin_suggestion}</p>
            <p className="mt-1 text-xs text-forest-700">{guidance.recyclable_status}</p>
          </div>
        </div>

        <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm lg:col-span-2">
          <h2 className="text-lg font-bold text-forest-900">Top-Three Predictions</h2>
          <p className="text-xs text-forest-700">
            Softmax class probabilities returned by the trained PyTorch classifier
          </p>

          <div className="mt-4 space-y-4">
            {prediction.top_three.map((item, idx) => {
              const itemStyle = getCategoryStyle(item.category);
              return (
                <div key={item.category} className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-semibold capitalize text-forest-900">
                      #{idx + 1} {item.category}
                    </span>
                    <span className="font-bold text-forest-900">{item.confidence.toFixed(2)}%</span>
                  </div>
                  <div className="h-3 w-full overflow-hidden rounded-full bg-mint-100">
                    <div
                      className={`h-full rounded-full ${itemStyle.barClass}`}
                      style={{ width: `${Math.min(100, Math.max(0, item.confidence))}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Visual Comparison: Original + Grad-CAM */}
      <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm">
        <div className="flex items-start gap-2.5">
          <Eye className="mt-0.5 h-5 w-5 text-emerald-700" />
          <div>
            <h2 className="text-lg font-bold text-forest-900">Grad-CAM Visual Explanation</h2>
            <p className="text-xs text-forest-700">{prediction.gradcam_explanation}</p>
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 md:grid-cols-2">
          <div className="rounded-xl border border-green-200 bg-mint-50 p-4">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-forest-700">
              Uploaded Image
            </p>
            {latest.previewDataUrl ? (
              <img
                src={latest.previewDataUrl}
                alt="Uploaded waste item"
                className="mx-auto max-h-64 rounded-lg object-contain"
              />
            ) : (
              <div className="flex h-48 items-center justify-center rounded-lg bg-white text-xs text-forest-700">
                Original preview unavailable for reloaded session
              </div>
            )}
          </div>

          <div className="rounded-xl border border-green-200 bg-mint-50 p-4">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-forest-700">
              Grad-CAM Attention Overlay (Red = Highest Influence)
            </p>
            {prediction.gradcam_available && prediction.gradcam_image ? (
              <img
                src={prediction.gradcam_image}
                alt="Grad-CAM visual explanation heatmap"
                className="mx-auto max-h-64 rounded-lg object-contain"
              />
            ) : (
              <div className="flex h-48 items-center justify-center rounded-lg bg-white p-4 text-center text-xs text-forest-700">
                Grad-CAM heatmap was unavailable for this prediction.
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Disposal Guidance */}
      <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm space-y-5">
        <div className="flex items-center gap-2.5">
          <Recycle className="h-5 w-5 text-emerald-700" />
          <h2 className="text-lg font-bold text-forest-900">
            Waste Disposal Guidance — {guidance.display_name}
          </h2>
        </div>

        <p className="text-sm text-forest-800">{guidance.description}</p>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-green-200 bg-mint-50 p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-bold text-forest-900">
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
              General Recycling Guidance
            </h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-xs text-forest-800">
              {guidance.general_recycling_guidance.map((tip) => (
                <li key={tip}>{tip}</li>
              ))}
            </ul>
          </div>

          <div className="rounded-xl border border-green-200 bg-mint-50 p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-bold text-forest-900">
              <Info className="h-4 w-4 text-emerald-600" />
              Preparation Tips & Common Examples
            </h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-xs text-forest-800">
              {guidance.preparation_tips.map((tip) => (
                <li key={tip}>{tip}</li>
              ))}
            </ul>
            <p className="mt-3 text-xs text-forest-700">
              <span className="font-semibold">Examples:</span>{" "}
              {guidance.common_examples.join(", ")}
            </p>
          </div>
        </div>

        <div className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
          <div>
            <span className="font-bold">Location-Specific Recycling Rules: </span>
            {guidance.local_rules_disclaimer}
          </div>
        </div>
      </section>
    </div>
  );
}
