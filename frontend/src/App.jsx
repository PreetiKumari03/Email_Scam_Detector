import { useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:5000";

const SAMPLES = [
  {
    label: "Sample: prize scam",
    tone: "scam",
    text: "CONGRATULATIONS! You have been selected to receive a $1,000 Walmart gift card. Click the link below within 24 hours to claim your prize before it expires. Verify your account details now to avoid forfeiture.",
  },
  {
    label: "Sample: routine email",
    tone: "safe",
    text: "Hi team, attaching the notes from today's standup. Let's sync tomorrow at 10am to review the sprint backlog before the demo on Friday.",
  },
];

const STATUS = {
  IDLE: "idle",
  LOADING: "loading",
  DONE: "done",
  ERROR: "error",
};

function ConfidenceMeter({ value, isScam }) {
  const pct = Math.round((value ?? 0) * 100);
  return (
    <div className="meter">
      <div className="meter-labels">
        <span>CONFIDENCE</span>
        <span className="meter-pct">{pct}%</span>
      </div>
      <div className="meter-track">
        <div
          className={`meter-fill ${isScam ? "danger" : "safe"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function Stamp({ isScam }) {
  return (
    <div className={`stamp ${isScam ? "danger" : "safe"}`}>
      {isScam ? "SCAM DETECTED" : "LEGITIMATE"}
    </div>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState(STATUS.IDLE);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [caseId] = useState(() =>
    Math.random().toString(36).slice(2, 8).toUpperCase()
  );

  const analyze = async () => {
    if (!text.trim()) {
      setError("Paste an email or message before running analysis.");
      setStatus(STATUS.ERROR);
      return;
    }
    setStatus(STATUS.LOADING);
    setError("");
    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.error || `Request failed (${res.status})`);
      }
      const data = await res.json();
      setResult(data);
      setStatus(STATUS.DONE);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Can't reach the analysis service. Is the Flask backend running on port 5000?"
          : err.message
      );
      setStatus(STATUS.ERROR);
    }
  };

  const loadSample = (sample) => {
    setText(sample.text);
    setResult(null);
    setStatus(STATUS.IDLE);
    setError("");
  };

  const reset = () => {
    setText("");
    setResult(null);
    setStatus(STATUS.IDLE);
    setError("");
  };

  return (
    <div className="page">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">◈</span>
          <div>
            <div className="brand-name">SCAM SCOPE</div>
            <div className="brand-tag">Email Forensics Terminal</div>
          </div>
        </div>
        <div className="case-meta">
          <span>CASE&nbsp;#{caseId}</span>
          <span className="dot">·</span>
          <span>MODEL: LINEAR SVM</span>
        </div>
      </header>

      <main className="grid">
        <section className="panel evidence">
          <div className="panel-head">
            <span className="panel-index">01</span>
            <div>
              <h2>Evidence</h2>
              <p>Paste the email or message body to inspect.</p>
            </div>
          </div>

          <textarea
            className="evidence-input"
            placeholder="Paste the suspicious email content here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={12}
          />

          <div className="sample-row">
            {SAMPLES.map((s) => (
              <button
                key={s.label}
                type="button"
                className={`chip ${s.tone}`}
                onClick={() => loadSample(s)}
              >
                {s.label}
              </button>
            ))}
            {text && (
              <button type="button" className="chip clear" onClick={reset}>
                Clear
              </button>
            )}
          </div>

          <button
            type="button"
            className="analyze-btn"
            onClick={analyze}
            disabled={status === STATUS.LOADING}
          >
            {status === STATUS.LOADING ? "Analyzing…" : "Run Analysis"}
          </button>

          {status === STATUS.ERROR && <div className="error-box">{error}</div>}
        </section>

        <section className="panel verdict">
          <div className="panel-head">
            <span className="panel-index">02</span>
            <div>
              <h2>Verdict</h2>
              <p>Classifier output for the submitted evidence.</p>
            </div>
          </div>

          <div className="verdict-body">
            {status === STATUS.DONE && result ? (
              <>
                <Stamp isScam={result.is_scam} />
                <ConfidenceMeter value={result.confidence} isScam={result.is_scam} />
                <p className="verdict-note">
                  {result.is_scam
                    ? "Flagged for scam indicators — unexpected urgency, reward, or credential-harvesting language. Verify the sender before acting on any links or requests."
                    : "No strong scam indicators found in the text. Always verify sender identity for anything requesting money, credentials, or personal data."}
                </p>
              </>
            ) : (
              <div className="empty-state">
                <div className="empty-icon">＿</div>
                <p>Awaiting evidence.</p>
                <p className="empty-sub">
                  Paste a message on the left and run analysis to see the verdict.
                </p>
              </div>
            )}
          </div>
        </section>
      </main>

      <footer className="footer">
        <span className="footer-tag">PYTHON</span>
        <span className="footer-tag">SCIKIT-LEARN</span>
        <span className="footer-tag">FLASK</span>
        <span className="footer-tag">REACT</span>
        <span className="footer-note">
          Trained on 5,574 labeled messages · TF-IDF + Linear SVM · 98.4% test accuracy
        </span>
      </footer>
    </div>
  );
}
