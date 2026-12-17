/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}", "./tests/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        mint: {
          50: "#f2fbf5",
          100: "#e2f8ea",
          200: "#c6f0d6",
        },
        forest: {
          700: "#166534",
          800: "#14532d",
          900: "#0d3b1e",
        },
      },
    },
  },
  plugins: [],
};
