import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Filter, RefreshCw, Trash2 } from "lucide-react";
import { deleteHistoryRecord, fetchHistory } from "../services/api";
import type { HistoryItem } from "../types/api";
import { formatBytes, formatDateTime, getCategoryStyle } from "../utils/categoryTheme";

const FILTER_OPTIONS = ["all", "cardboard", "glass", "metal", "paper", "plastic", "trash"];

export function HistoryPage() {
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [filterCat, setFilterCat] = useState<string>("all");
  const [loading, setLoading] = useState(true);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchHistory(200);
      setItems(data.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to fetch prediction history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleDelete = async (id: number) => {
    setDeletingId(id);
    setError(null);
    try {
      await deleteHistoryRecord(id);
      setItems((prev) => prev.filter((item) => item.id !== id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete prediction record.");
    } finally {
      setDeletingId(null);
    }
  };

  const filteredItems =
    filterCat === "all"
      ? items
      : items.filter((item) => item.predicted_category.toLowerCase() === filterCat);

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">Prediction History</h1>
          <p className="text-sm text-forest-700">
            View, filter, or delete stored waste classification records from SQLite.
          </p>
        </div>
        <button
          type="button"
          onClick={loadHistory}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-green-300 bg-white px-4 py-2 text-sm font-semibold text-forest-900 hover:bg-mint-50"
        >
          <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {/* Category Filter */}
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-green-200 bg-white p-4 shadow-sm">
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide text-forest-700">
          <Filter className="h-3.5 w-3.5" />
          Filter:
        </span>
        {FILTER_OPTIONS.map((cat) => (
          <button
            key={cat}
            type="button"
            onClick={() => setFilterCat(cat)}
            className={`rounded-full px-3 py-1 text-xs font-semibold capitalize transition ${
              filterCat === cat
                ? "bg-emerald-600 text-white"
                : "bg-mint-50 text-forest-800 hover:bg-mint-100"
            }`}
          >
            {cat}
          </button>
        ))}
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {loading ? (
        <div className="rounded-2xl border border-green-200 bg-white p-8 text-center text-sm text-forest-700">
          Loading prediction history...
        </div>
      ) : filteredItems.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-green-300 bg-white p-10 text-center">
          <p className="text-base font-semibold text-forest-900">No prediction records found</p>
          <p className="mt-1 text-xs text-forest-700">
            {filterCat === "all"
              ? "Classify an image to record your first prediction."
              : `No predictions found for category "${filterCat}".`}
          </p>
          <Link
            to="/classify"
            className="mt-4 inline-block rounded-xl bg-emerald-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-emerald-700"
          >
            Classify Waste Image
          </Link>
        </div>
      ) : (
        <div className="overflow-hidden rounded-2xl border border-green-200 bg-white shadow-sm">
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-green-100 text-left text-sm">
              <thead className="bg-mint-50 text-xs font-bold uppercase tracking-wide text-forest-800">
                <tr>
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Image Metadata</th>
                  <th className="px-4 py-3">Predicted Class</th>
                  <th className="px-4 py-3">Confidence</th>
                  <th className="px-4 py-3">Top-3</th>
                  <th className="px-4 py-3">Timestamp</th>
                  <th className="px-4 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-green-100">
                {filteredItems.map((item) => {
                  const style = getCategoryStyle(item.predicted_category);
                  return (
                    <tr key={item.id} className="hover:bg-mint-50/50">
                      <td className="px-4 py-3 font-mono text-xs text-forest-700">#{item.id}</td>
                      <td className="px-4 py-3">
                        <p className="font-semibold text-forest-900">{item.image_filename}</p>
                        <p className="text-xs text-forest-700">
                          {item.image_format} · {item.image_width}×{item.image_height} ·{" "}
                          {formatBytes(item.image_size_bytes)}
                        </p>
                      </td>
                      <td className="px-4 py-3">
                        <span
                          className={`inline-flex rounded-full border px-2.5 py-0.5 text-xs font-semibold capitalize ${style.badgeClass}`}
                        >
                          {item.predicted_category}
                        </span>
                      </td>
                      <td className="px-4 py-3 font-bold text-forest-900">
                        {item.confidence.toFixed(2)}%
                      </td>
                      <td className="px-4 py-3 text-xs text-forest-700">
                        {item.top_three
                          .map((t) => `${t.category} (${t.confidence.toFixed(1)}%)`)
                          .join(", ")}
                      </td>
                      <td className="px-4 py-3 text-xs text-forest-700">
                        {formatDateTime(item.created_at)}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => handleDelete(item.id)}
                          disabled={deletingId === item.id}
                          aria-label={`Delete prediction ${item.id}`}
                          className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100 disabled:opacity-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          {deletingId === item.id ? "Deleting..." : "Delete"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
