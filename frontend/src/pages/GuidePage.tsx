import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Info, Recycle } from "lucide-react";
import { fetchClasses } from "../services/api";
import type { DisposalGuidance } from "../types/api";
import { getCategoryStyle } from "../utils/categoryTheme";

export function GuidePage() {
  const [categories, setCategories] = useState<DisposalGuidance[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchClasses();
        if (active) setCategories(data.classes);
      } catch (err) {
        if (active) setError(err instanceof Error ? err.message : "Failed to load category guide.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="space-y-6">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">Waste Category Guide</h1>
        <p className="text-sm text-forest-700">
          Explore all six waste categories supported by WasteClassifierAI, including common examples,
          general recycling best practices, and municipal rule caveats.
        </p>
      </div>

      <div className="flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
        <div>
          <p className="font-bold">General Guidance vs. Location-Specific Recycling Rules</p>
          <p className="mt-1 text-xs leading-relaxed">
            Each card separates <strong>General Recycling Guidance</strong> (broadly applicable
            material preparation principles) from{" "}
            <strong>Location-Specific Rules</strong> (municipal curbside acceptance, resin code
            policies, and glass drop-off rules that depend on your local city or campus facility).
          </p>
        </div>
      </div>

      {error && (
        <div role="alert" className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
          {error}
        </div>
      )}

      {loading ? (
        <div className="rounded-2xl border border-green-200 bg-white p-8 text-center text-sm text-forest-700">
          Loading waste category guidance...
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
          {categories.map((item) => {
            const style = getCategoryStyle(item.category);
            return (
              <article
                key={item.category}
                className="flex flex-col justify-between rounded-2xl border border-green-200 bg-white p-6 shadow-sm"
              >
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-bold ${style.badgeClass}`}
                    >
                      <Recycle className="h-4 w-4" />
                      {item.display_name}
                    </span>
                    <span className="rounded-lg bg-mint-50 px-2.5 py-1 text-xs font-semibold text-forest-800">
                      {item.bin_suggestion}
                    </span>
                  </div>

                  <p className="text-xs font-semibold text-emerald-700">{item.recyclable_status}</p>
                  <p className="text-sm text-forest-800">{item.description}</p>

                  <div className="rounded-xl border border-green-100 bg-mint-50 p-3.5">
                    <p className="text-xs font-bold uppercase tracking-wide text-forest-900">
                      Common Examples
                    </p>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-forest-800">
                      {item.common_examples.map((ex) => (
                        <li key={ex}>{ex}</li>
                      ))}
                    </ul>
                  </div>

                  <div>
                    <p className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-emerald-800">
                      <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                      General Recycling Guidance
                    </p>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-forest-800">
                      {item.general_recycling_guidance.map((tip) => (
                        <li key={tip}>{tip}</li>
                      ))}
                    </ul>
                  </div>
                </div>

                <div className="mt-4 rounded-xl border border-amber-200 bg-amber-50/80 p-3 text-xs text-amber-900">
                  <p className="flex items-center gap-1.5 font-bold">
                    <Info className="h-3.5 w-3.5 text-amber-700" />
                    Location-Specific Rules Notice
                  </p>
                  <p className="mt-1">{item.local_rules_disclaimer}</p>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
