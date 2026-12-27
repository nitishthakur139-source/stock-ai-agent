# StockAI Research System

End-to-end AI stock research system separating **deterministic Python market math** from **isolated multi-persona LLM reasoning** across US and Indian (`NSE`/`BSE`, `.NS` / `.BO`) tickers.

> **Disclaimer:** Strictly human-in-the-loop for research and paper trading — never financial advice or autonomous trade execution.

## Directory Layout

```text
stock_ai_agent/
├── requirements.txt
├── ingest_books.py       # Persistent ChromaDB store + 6 core frameworks + PDF chunker
├── stock_agent.py        # CLI + deterministic math + SQLite memory + Gemini council
├── app.py                # Wide-layout Streamlit dashboard (Plotly 3-row chart + 3 tabs)
├── mobile_server.py      # FastAPI backend (CORS *, PWA + REST API on 0.0.0.0:8000)
├── capacitor.config.json # Capacitor Android wrapper configuration
├── books/                # Drop PDF investing books here
└── static/
    ├── manifest.json     # Standalone portrait PWA manifest (#0b1120)
    └── index.html        # Mobile-first dark-mode Chart.js PWA / WebView UI
```

## 1. Python Setup & Run

```bash
cd stock_ai_agent
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Set your Gemini API key:
```bash
# Windows PowerShell: $env:GEMINI_API_KEY="YOUR_KEY"
# macOS/Linux: export GEMINI_API_KEY="YOUR_KEY"
```

Seed core investing frameworks and index PDFs placed in `./books/`:
```bash
python ingest_books.py
```

Run the CLI research agent (US or Indian ticker):
```bash
python stock_agent.py NVDA --horizon "3-6 months"
python stock_agent.py RELIANCE.NS --horizon "1-2 years"
```

Launch the wide-layout Streamlit dashboard:
```bash
streamlit run app.py
```

Start the FastAPI mobile/PWA server:
```bash
uvicorn mobile_server:app --host 0.0.0.0 --port 8000
```

## 2. Testing Over LAN Wi-Fi

1. Start the server on your computer:
   ```bash
   uvicorn mobile_server:app --host 0.0.0.0 --port 8000
   ```
2. Find your computer's LAN IP (`ipconfig` on Windows, `ifconfig` / `ip a` on macOS/Linux).
3. Ensure firewall allows inbound TCP port `8000`.
4. Open `http://<LAN-IP>:8000` on your phone (connected to the same Wi-Fi network).
5. Install as a PWA (**Add to Home Screen**). Open **Books** tab to save your `gemini_api_key` (leave `backend_url` blank for same-origin PWA).

## 3. Deploying `mobile_server.py` Over HTTPS (4G/5G Outside Home Wi-Fi)

Deploy the `stock_ai_agent/` directory to **Render**, **Railway**, or a **VPS** (with Nginx/Caddy TLS):

- **Start command:**
  ```bash
  uvicorn mobile_server:app --host 0.0.0.0 --port $PORT
  ```
  (Use `--port 8000` on a VPS behind Caddy/Nginx.)
- **Environment variable:** `GEMINI_API_KEY` (optional if users provide their own key in the app).
- In the mobile app's **Books** tab, set `backend_url` to your HTTPS URL (e.g., `https://your-stockai-api.onrender.com`) and tap **Save Settings** -> **Test Connection**.

## 4. Packaging as a Native Android APK (Capacitor)

Prerequisites:
- **Node.js v20+**
- **JDK 17 or 21**
- **Android SDK** with `ANDROID_HOME` set (target Android 8.0+ / API 26+)

Run inside `stock_ai_agent/`:

```bash
npm init -y
npm install @capacitor/core @capacitor/android
npm install -D @capacitor/cli
npx cap add android
npx cap sync android
```

### Build Debug APK

- **macOS / Linux:**
  ```bash
  cd android
  ./gradlew assembleDebug
  ```
- **Windows (PowerShell / CMD):**
  ```powershell
  cd android
  .\gradlew.bat assembleDebug
  ```

APK output: `android/app/build/outputs/apk/debug/app-debug.apk`

Install onto a USB-connected Android device:
```bash
adb install -r android/app/build/outputs/apk/debug/app-debug.apk
```

### Rebuild After Editing `static/index.html`

```bash
npx cap sync android
cd android && ./gradlew assembleDebug   # or .\gradlew.bat assembleDebug on Windows
```

### Generate a Signed Release APK

1. Generate a release keystore:
   ```bash
   keytool -genkey -v -keystore stockai-release.jks -keyalg RSA -keysize 2048 -validity 10000 -alias stockai
   ```
2. Build the signed release APK with Capacitor:
   ```bash
   npx cap build android --keystorepath ./stockai-release.jks --keystorepass YOUR_STORE_PASS --keystorealias stockai --keystorealiaspass YOUR_KEY_PASS --androidreleasetype APK
   ```

Inside the Android app, open the **Books** tab, set `backend_url` to `http://<LAN-IP>:8000` (Wi-Fi) or `https://<your-deployed-domain>` (4G/5G), and save your `gemini_api_key`.
