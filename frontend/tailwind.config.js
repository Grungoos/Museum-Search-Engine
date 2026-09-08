/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Kievit", "Arial", "Helvetica", "sans-serif"],
      },
      boxShadow: {
        panel: "none",
      },
    },
  },
  plugins: [],
};
