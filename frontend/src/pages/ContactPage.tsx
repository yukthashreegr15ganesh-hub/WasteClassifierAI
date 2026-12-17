import { AlertTriangle, BookOpen, GraduationCap, ShieldCheck } from "lucide-react";

export function ContactPage() {
  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">
          Project Information & Contact
        </h1>
        <p className="text-sm text-forest-700">
          Documentation, responsible usage notes, and portfolio details for WasteClassifierAI.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-emerald-700">
            <GraduationCap className="h-5 w-5" />
            <h2 className="text-lg font-bold text-forest-900">Portfolio Context</h2>
          </div>
          <p className="text-sm leading-relaxed text-forest-800">
            Built as <strong>Project #35 (WasteClassifierAI)</strong> in a 100-project applied
            AI/ML engineering portfolio by a 3rd-year B.Tech CSE-AIML student.
          </p>
          <ul className="list-disc space-y-1.5 pl-5 text-xs text-forest-700">
            <li>Machine Learning: PyTorch, Torchvision MobileNetV3, Custom Grad-CAM</li>
            <li>Backend & Persistence: FastAPI, Pydantic, SQLite</li>
            <li>Frontend: React, Vite, TypeScript, Tailwind CSS</li>
          </ul>
        </section>

        <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm space-y-3">
          <div className="flex items-center gap-2 text-emerald-700">
            <ShieldCheck className="h-5 w-5" />
            <h2 className="text-lg font-bold text-forest-900">Privacy & Data Handling</h2>
          </div>
          <p className="text-sm leading-relaxed text-forest-800">
            Uploaded images are validated in memory for classification and Grad-CAM generation.
            Prediction history stores only non-personal image metadata (sanitized filename, format,
            dimensions, byte size, SHA-256 digest), predicted category, confidence, and timestamp.
          </p>
        </section>
      </div>

      <section className="rounded-2xl border border-amber-200 bg-amber-50 p-6 space-y-3 text-amber-950">
        <div className="flex items-center gap-2">
          <AlertTriangle className="h-5 w-5 text-amber-700" />
          <h2 className="text-base font-bold">Known Limitations & Recycling Disclaimer</h2>
        </div>
        <ul className="list-disc space-y-1.5 pl-5 text-xs leading-relaxed">
          <li>
            TrashNet images primarily show isolated single objects on light backgrounds; real-world
            cluttered scenes, multiple objects, or heavy occlusion may reduce confidence.
          </li>
          <li>
            The Trash class is the smallest category in TrashNet (137 raw images), which can affect
            recall on ambiguous non-recyclable items.
          </li>
          <li>
            Always verify local municipal recycling guidelines before disposing of plastics (#3–#7),
            soiled cardboard, or broken glass.
          </li>
        </ul>
      </section>

      <section className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm space-y-2">
        <div className="flex items-center gap-2 text-emerald-700">
          <BookOpen className="h-5 w-5" />
          <h2 className="text-base font-bold text-forest-900">Documentation Included</h2>
        </div>
        <p className="text-xs text-forest-700">
          Full dataset audit, model training logs, evaluation report, and REST API documentation are
          available inside the repository under <code>docs/</code>, <code>reports/</code>, and{" "}
          <code>README.md</code>.
        </p>
      </section>
    </div>
  );
}
