export interface CategoryStyle {
  label: string;
  badgeClass: string;
  barClass: string;
  borderClass: string;
  softBgClass: string;
}

const CATEGORY_STYLES: Record<string, CategoryStyle> = {
  cardboard: {
    label: "Cardboard",
    badgeClass: "bg-amber-100 text-amber-900 border-amber-300",
    barClass: "bg-amber-500",
    borderClass: "border-amber-200",
    softBgClass: "bg-amber-50",
  },
  glass: {
    label: "Glass",
    badgeClass: "bg-emerald-100 text-emerald-900 border-emerald-300",
    barClass: "bg-emerald-500",
    borderClass: "border-emerald-200",
    softBgClass: "bg-emerald-50",
  },
  metal: {
    label: "Metal",
    badgeClass: "bg-slate-100 text-slate-800 border-slate-300",
    barClass: "bg-slate-600",
    borderClass: "border-slate-200",
    softBgClass: "bg-slate-50",
  },
  paper: {
    label: "Paper",
    badgeClass: "bg-sky-100 text-sky-900 border-sky-300",
    barClass: "bg-sky-500",
    borderClass: "border-sky-200",
    softBgClass: "bg-sky-50",
  },
  plastic: {
    label: "Plastic",
    badgeClass: "bg-teal-100 text-teal-900 border-teal-300",
    barClass: "bg-teal-600",
    borderClass: "border-teal-200",
    softBgClass: "bg-teal-50",
  },
  trash: {
    label: "Trash",
    badgeClass: "bg-rose-100 text-rose-900 border-rose-300",
    barClass: "bg-rose-500",
    borderClass: "border-rose-200",
    softBgClass: "bg-rose-50",
  },
};

export function getCategoryStyle(category: string): CategoryStyle {
  return (
    CATEGORY_STYLES[category.toLowerCase()] || {
      label: category,
      badgeClass: "bg-green-100 text-green-900 border-green-300",
      barClass: "bg-green-600",
      borderClass: "border-green-200",
      softBgClass: "bg-green-50",
    }
  );
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDateTime(isoString: string): string {
  try {
    return new Date(isoString).toLocaleString();
  } catch {
    return isoString;
  }
}
