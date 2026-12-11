# FITCORE AI (v4)

Run in VS Code in 3 steps:

1. Install Node.js 18 or newer from https://nodejs.org (no other installs needed).
2. Open this folder in VS Code (File → Open Folder), open a terminal, and run `npm start`.
3. Open http://localhost:3000 in your browser. Register, then use the app.

## AI features (optional): chat, photo analysis, key check
Open **AI Coach** → the status box shows whether a key was found (only the start and end of the key are shown) and **Test connection** checks it.

Choose one option in `.env` (copy `.env.example` first):
- **Claude (Anthropic)** or **ChatGPT (OpenAI)**: paid API keys. Free trial credit is limited, and no provider offers an unlimited free API.
- **Ollama**: free and unlimited, runs on your own computer, no key needed. Install it from ollama.com, run `ollama pull llama3.2` and `ollama pull llama3.2-vision`, set `AI_PROVIDER=ollama`, then restart the server. Photo analysis needs a vision model (llama3.2-vision), and a computer with at least 8 GB of RAM is recommended.

Restart the server (Ctrl+C, then `npm start`) after every change to `.env`.

## Where your data lives
- Accounts: `data/store/users.json` (passwords are hashed with PBKDF2-SHA256, never stored in plain text).
- Your data: `data/store/user_*.json`.
- Backups: `data/store/backups_*/` (created from Reports → Back up now).
- Download a full copy at any time: Profile → Download my data (JSON).
- Food logs and their Excel downloads are kept for 30 days and then deleted automatically. Training, body and personal-record history is kept.
- Excel: Nutrition → Download this day (.xlsx), or Last 30 days.
The app never erases data by hand; Profile offers Logout only.

## Features
- Login and register with server-side accounts (logout on Profile).
- Goal with a target period in months; the app shows the required weekly pace, warns if it is too fast, and shows goal status.
- Diet plan from selected Indian foods (from the 1,014-dish database) plus recipes.
- Nutrition: date picker for the last 30 days, extra-food quick add-up (saved to your food list), Excel export
- Workout: build your own plan (days, exercises, sets, reps, rest)
- Nutrition tracker (five meals plus snacks), activity (steps, walking, running with graphs), workouts (set-by-set logging, daily push-up/pull-up counters, personal records), meditation with synthesized Om drone and bell, and your own chant audio.
- Alerts: reminders for meals, water, workouts, walks, meditation and sleep, with browser notifications when allowed.
- Quick Read: upload a dish photo and total weight; the AI suggests the name and ingredients; edit, tick and add to a meal.
- Body: target-physique comparison (athletic, bodybuilder, balanced), weak points and next-4-week suggestions.

## Limits
- Sessions are kept in server memory: after you restart the server, log in again (your data is safe).
- Single-server storage (JSON files). For many users, move to PostgreSQL or Supabase.
- Food values are per 100 g from the dataset; the dataset does not state its serving basis, so check important values against the IFCT.
- Target body proportions are approximate aesthetic guides, not health standards. This is not medical advice.
- Reminders fire while the FITCORE tab is open.

## Retrain models (optional)
Requires Python 3.10+ and: `pip install pandas numpy scikit-learn joblib`, then `npm run train`.
