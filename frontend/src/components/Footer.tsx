import { Link } from "react-router-dom";

export function Footer() {
  return (
    <footer className="mt-16 border-t border-green-200 bg-white/90">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-6 text-sm text-forest-700 sm:flex-row sm:items-center sm:justify-between sm:px-6 lg:px-8">
        <div>
          <span className="font-semibold text-forest-900">WasteClassifierAI</span> — Project #35
          (Portfolio of 100 Practical AI/ML Projects)
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <Link to="/classify" className="font-medium text-emerald-700 hover:underline">
            Classify Image
          </Link>
          <Link to="/guide" className="font-medium text-emerald-700 hover:underline">
            Category Guide
          </Link>
          <Link to="/about" className="font-medium text-emerald-700 hover:underline">
            Model & Dataset
          </Link>
        </div>
      </div>
    </footer>
  );
}
