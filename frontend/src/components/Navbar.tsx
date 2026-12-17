import { useState } from "react";
import { NavLink } from "react-router-dom";
import { Leaf, Menu, X } from "lucide-react";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard" },
  { to: "/classify", label: "Classifier" },
  { to: "/results", label: "Results" },
  { to: "/guide", label: "Category Guide" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" },
  { to: "/contact", label: "Contact" },
];

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);

  return (
    <header className="sticky top-0 z-30 border-b border-green-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <NavLink
          to="/"
          className="flex items-center gap-2.5 text-forest-900"
          onClick={() => setMenuOpen(false)}
        >
          <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-green-700 text-white shadow-sm">
            <Leaf className="h-5 w-5" />
          </span>
          <div>
            <span className="block text-lg font-bold tracking-tight text-forest-900">
              WasteClassifierAI
            </span>
            <span className="block text-xs font-medium text-emerald-700">
              Classify Waste. Enable Smarter Recycling.
            </span>
          </div>
        </NavLink>

        <nav className="hidden items-center gap-1 lg:flex" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-emerald-100 text-forest-900"
                    : "text-forest-800 hover:bg-mint-100 hover:text-forest-900"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        <button
          type="button"
          className="inline-flex items-center justify-center rounded-lg border border-green-200 bg-mint-50 p-2 text-forest-900 hover:bg-mint-100 lg:hidden"
          onClick={() => setMenuOpen((prev) => !prev)}
          aria-label="Toggle navigation menu"
          aria-expanded={menuOpen}
        >
          {menuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {menuOpen && (
        <nav
          className="border-t border-green-100 bg-white px-4 py-3 lg:hidden"
          aria-label="Mobile Navigation"
        >
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                onClick={() => setMenuOpen(false)}
                className={({ isActive }) =>
                  `rounded-lg px-3 py-2 text-sm font-medium ${
                    isActive
                      ? "bg-emerald-100 text-forest-900"
                      : "bg-mint-50 text-forest-800 hover:bg-mint-100"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </div>
        </nav>
      )}
    </header>
  );
}
