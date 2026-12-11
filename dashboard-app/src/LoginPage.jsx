import React, { useState } from "react";
import { Settings, User, Lock, Eye, EyeOff, LogIn, ShieldCheck, AlertCircle, Loader2 } from "lucide-react";
import { C, SHADOW_MD, TRANSITION } from "./theme.js";

// ==========================================================================
// LOGIN PAGE - gate shown before the Dashboard. Visual identity matches the
// Dashboard exactly (same C theme tokens: navy/red/blue on white), so the
// hand-off from login -> dashboard feels like one product, not two.
//
// This app has no backend, so authentication is a local, client-side check
// against a fixed demo account. It exists to provide the login flow the
// brief asks for (form -> validate -> redirect to Dashboard), not to secure
// anything - the credentials are shown right on the screen for that reason.
// ==========================================================================
const DEMO_USERNAME = "admin";
const DEMO_PASSWORD = "astra2026";

export default function LoginPage({ onLogin }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [remember, setRemember] = useState(true);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  function handleSubmit(e) {
    e.preventDefault();
    setError("");

    // Browsers block ALL audio autoplay until the page has had at least one
    // real user gesture (click/tap/key) - this is a platform security rule,
    // not something any app code can bypass. Once that gesture happens,
    // though, it's "sticky" for the rest of this tab: every AudioContext
    // created afterward (including the alarm siren's, mounted later inside
    // the dashboard) starts unlocked automatically, with no extra click
    // needed. This login click is the earliest guaranteed gesture in the
    // whole app, so priming it here is what makes the Critical-alarm siren
    // play on its own, on any device, from the very first alarm onward.
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) new AudioCtx().resume().catch(() => {});
    } catch {
      /* no Web Audio support - the siren will simply stay silent, no crash */
    }

    const u = username.trim();
    const p = password.trim();
    if (!u || !p) {
      setError("Enter both a username and a password.");
      return;
    }

    setSubmitting(true);
    // Small deliberate delay so the submit state is visible - there is no
    // real network call to wait on since this demo has no backend.
    setTimeout(() => {
      if (u.toLowerCase() === DEMO_USERNAME && p === DEMO_PASSWORD) {
        onLogin(remember);
      } else {
        setError("Incorrect username or password. Please try again.");
        setSubmitting(false);
      }
    }, 400);
  }

  return (
    <div className="min-h-screen w-full flex" style={{ backgroundColor: C.surface, fontFamily: "Poppins, ui-sans-serif, system-ui" }}>
      {/* Left - brand panel, mirrors the Dashboard sidebar's navy gradient + red/blue accent */}
      <div
        className="hidden lg:flex lg:w-[44%] shrink-0 flex-col justify-between relative overflow-hidden"
        style={{ background: `linear-gradient(160deg, ${C.navy} 0%, ${C.navy800} 100%)`, color: "#fff" }}
      >
        <div className="h-1.5 w-full absolute top-0 left-0" style={{ background: `linear-gradient(90deg, ${C.red} 0%, ${C.red} 50%, ${C.blueLight} 50%, ${C.blueLight} 100%)` }} />

        <div className="px-12 pt-16">
          <div className="flex items-center gap-3">
            <div
              className="w-11 h-11 rounded-lg flex items-center justify-center font-bold shrink-0"
              style={{ background: `linear-gradient(135deg, ${C.blue}, ${C.red})`, boxShadow: "0 2px 10px rgba(24,84,180,0.5)" }}
            >
              <Settings size={20} color="#fff" />
            </div>
            <div>
              <div className="font-semibold text-lg leading-tight">Astra Otoparts</div>
              <div className="text-[12px]" style={{ color: "#B9C7E3" }}>Predictive Maintenance</div>
            </div>
          </div>

          <h1 className="mt-16 text-3xl font-bold leading-snug max-w-sm">
            Induction Motor Fleet, watched around the clock.
          </h1>
          <p className="mt-4 text-sm leading-relaxed max-w-sm" style={{ color: "#B9C7E3" }}>
            Sign in to view live health scores, anomaly alerts, and
            remaining-useful-life forecasts trained on real sensor history
            across every plant and line.
          </p>

          <ul className="mt-10 space-y-4">
            {[
              "Real-time health scoring across the fleet",
              "Early-warning alarms before failures happen",
              "Data-driven maintenance scheduling",
            ].map((line) => (
              <li key={line} className="flex items-start gap-2.5 text-sm" style={{ color: "#DCE4F5" }}>
                <ShieldCheck size={16} className="shrink-0 mt-0.5" style={{ color: C.blueLight }} />
                {line}
              </li>
            ))}
          </ul>
        </div>

        <div className="px-12 pb-10 text-[11px]" style={{ color: "#7C8FB8" }}>
          © {new Date().getFullYear()} Astra Otoparts. Internal use only.
        </div>

        {/* Ambient decoration - quiet, on-brand, doesn't compete with the form */}
        <div
          className="absolute -right-24 -bottom-24 w-80 h-80 rounded-full pointer-events-none"
          style={{ background: `radial-gradient(circle, ${C.red}22 0%, transparent 70%)` }}
        />
        <div
          className="absolute -right-10 top-1/3 w-64 h-64 rounded-full pointer-events-none"
          style={{ background: `radial-gradient(circle, ${C.blueLight}1f 0%, transparent 70%)` }}
        />
      </div>

      {/* Right - login form */}
      <div className="flex-1 flex items-center justify-center px-6 py-12">
        <div className="w-full max-w-sm">
          <div className="lg:hidden flex items-center gap-2.5 mb-8 justify-center">
            <div
              className="w-9 h-9 rounded-lg flex items-center justify-center font-bold shrink-0"
              style={{ background: `linear-gradient(135deg, ${C.blue}, ${C.red})` }}
            >
              <Settings size={17} color="#fff" />
            </div>
            <div className="font-semibold" style={{ color: C.navy }}>Astra Otoparts</div>
          </div>

          <div className="bg-white rounded-xl border p-8" style={{ borderColor: C.border, boxShadow: SHADOW_MD }}>
            <h2 className="text-xl font-bold" style={{ color: C.navy }}>Sign in</h2>
            <p className="text-sm text-slate-400 mt-1 mb-6">
              Enter your credentials to open the maintenance dashboard.
            </p>

            {error && (
              <div
                className="flex items-start gap-2 rounded-lg px-3 py-2.5 mb-5 text-sm"
                style={{ backgroundColor: C.red + "12", color: C.redDark, border: `1px solid ${C.red}33` }}
                role="alert"
              >
                <AlertCircle size={16} className="shrink-0 mt-0.5" />
                {error}
              </div>
            )}

            <form onSubmit={handleSubmit} noValidate>
              <div className="mb-4">
                <label htmlFor="username" className="block text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                  Username
                </label>
                <div className="relative">
                  <User size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                  <input
                    id="username"
                    type="text"
                    autoComplete="username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                    placeholder="admin"
                    className="w-full rounded-lg border pl-9 pr-3 py-2.5 text-sm outline-none"
                    style={{ borderColor: C.border, color: C.navy, transition: TRANSITION }}
                    onFocus={(e) => (e.currentTarget.style.borderColor = C.blue)}
                    onBlur={(e) => (e.currentTarget.style.borderColor = C.border)}
                  />
                </div>
              </div>

              <div className="mb-2">
                <label htmlFor="password" className="block text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-1.5">
                  Password
                </label>
                <div className="relative">
                  <Lock size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                  <input
                    id="password"
                    type={showPassword ? "text" : "password"}
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="••••••••"
                    className="w-full rounded-lg border pl-9 pr-10 py-2.5 text-sm outline-none"
                    style={{ borderColor: C.border, color: C.navy, transition: TRANSITION }}
                    onFocus={(e) => (e.currentTarget.style.borderColor = C.blue)}
                    onBlur={(e) => (e.currentTarget.style.borderColor = C.border)}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPassword((s) => !s)}
                    className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400"
                    aria-label={showPassword ? "Hide password" : "Show password"}
                  >
                    {showPassword ? <EyeOff size={16} /> : <Eye size={16} />}
                  </button>
                </div>
              </div>

              <div className="flex items-center justify-between mb-6 mt-3">
                <label className="flex items-center gap-2 text-xs text-slate-500 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={remember}
                    onChange={(e) => setRemember(e.target.checked)}
                    className="rounded"
                    style={{ accentColor: C.blue }}
                  />
                  Keep me signed in
                </label>
              </div>

              <button
                type="submit"
                disabled={submitting}
                className="w-full flex items-center justify-center gap-2 rounded-lg py-2.5 text-sm font-semibold text-white"
                style={{
                  background: `linear-gradient(135deg, ${C.blue}, ${C.red})`,
                  boxShadow: "0 4px 14px rgba(24,84,180,0.35)",
                  opacity: submitting ? 0.85 : 1,
                  transition: TRANSITION,
                }}
              >
                {submitting ? <Loader2 size={16} className="animate-spin" /> : <LogIn size={16} />}
                {submitting ? "Signing in..." : "Sign in"}
              </button>
            </form>

            <div
              className="mt-6 rounded-lg px-3 py-2.5 text-[11px] leading-relaxed"
              style={{ backgroundColor: C.surface, color: "#64748B", border: `1px solid ${C.border}` }}
            >
              Demo credentials — Username: <b style={{ color: C.navy }}>{DEMO_USERNAME}</b> · Password:{" "}
              <b style={{ color: C.navy }}>{DEMO_PASSWORD}</b>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
