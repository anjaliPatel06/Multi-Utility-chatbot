/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        sidebar: {
          dark: '#16151E',
        },
        obsidian: {
          950: '#030215',
          900: '#04031A',
          850: '#06072A',
          800: '#0C083A',
        },
        brand: {
          deep: '#1B0E45',
          violet: '#6338AC',
          400: '#C051CE',
          500: '#6338AC',
          600: '#1B0E45',
          pink: '#E47AC6',
        },
      },
      boxShadow: {
        glow: '0 8px 28px -6px rgba(192, 81, 206, 0.45), 0 0 18px -4px rgba(99, 56, 172, 0.4)',
        glass: '0 10px 36px rgba(3, 2, 21, 0.65)',
      },
    },
  },
  plugins: [],
}
