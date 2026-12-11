import React, { useState, useMemo, useRef, useEffect } from "react";
import {
  ResponsiveContainer, LineChart, Line, BarChart, Bar, PieChart, Pie, Cell,
  RadialBarChart, RadialBar, PolarAngleAxis, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ScatterChart, Scatter, ReferenceLine,
} from "recharts";
import {
  LayoutDashboard, Activity, Radio, TrendingUp, AlertTriangle, Clock, Trophy,
  Wrench, Play, Pause, RotateCcw, Factory, Search, Info, ChevronRight,
  Bell, X, BellOff, CheckCircle2, AlertOctagon, Lock, Calendar, Settings,
  Circle, BellRing, Camera, ShieldCheck, LogOut,
  Database, RefreshCw, Terminal, Cpu, PlayCircle, XCircle, Loader2,
} from "lucide-react";
import DATA from "./dashboard_data.json";
import { C, SERIES_PALETTE, SHADOW_SM, SHADOW_MD, TRANSITION } from "./theme.js";

// ==========================================================================
// DATA - precomputed by export_dashboard_data.py from the REAL trained
// models (anomaly hybrid RF+IsolationForest, RUL regressor, failure-mode
// classifier) run against the REAL features.parquet training data. React
// cannot call Python/sklearn at runtime, so this JSON is the bridge: every
// number below is genuine model output on genuine sensor history, not a
// mock. Re-run export_dashboard_data.py, copy the new dashboard_data.json
// into src/, and Vite will pick it up automatically (no code change needed).
// ==========================================================================

// Compact tuple series are unpacked into named objects for chart use.
const DAILY_FIELDS = ["date", "health", "vibration", "temperature", "current"];
const HOURLY_FIELDS = ["t", "health", "pAnomaly", "rul", "fm", "vibRMS", "curAvg", "tW", "tA"];
function unpack(fields, row) {
  const o = {};
  fields.forEach((f, i) => (o[f] = row[i]));
  return o;
}
function dailyRows(machineId) {
  return (DATA.dailySeries[machineId] || []).map((r) => unpack(DAILY_FIELDS, r));
}
function hourlyRows(machineId) {
  return (DATA.hourlySeries[machineId] || []).map((r) => unpack(HOURLY_FIELDS, r));
}

function statusColor(s) {
  if (s === "Normal" || s === "Resolved") return C.green;
  if (s === "Warning" || s === "Under Maintenance") return C.amber;
  return C.red;
}
function lerp(a, b, t) {
  const c = a.map((ai, i) => Math.round(ai + (b[i] - ai) * t));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
function healthColor(v) {
  if (v == null || Number.isNaN(v)) return "#E7EBF2";
  if (v <= 50) return lerp([216, 35, 42], [214, 158, 25], v / 50);
  return lerp([214, 158, 25], [30, 158, 100], (v - 50) / 50);
}
function corrColor(v) {
  if (v == null) return "#E7EBF2";
  return v >= 0 ? lerp([255, 255, 255], [24, 84, 180], v) : lerp([255, 255, 255], [216, 35, 42], -v);
}
function statusOf(health) {
  return health >= 75 ? "Normal" : health >= 50 ? "Warning" : "Critical";
}

// Turns a model-forecasted "days to warning" figure into a short, readable
// ETA label. Uses only the number already produced by the trend-extrapolation
// forecast in export_dashboard_data.py (riskRanking[].daysToWarning) - no new
// prediction logic, just a finer-grained (hour-level) presentation of it.
function formatETA(days) {
  if (days == null) return null;
  if (days <= 0) return "Now";
  const hours = days * 24;
  if (hours <= 1) return "~1 hour";
  if (hours <= 2) return "~2 hours";
  if (hours <= 6) return "~6 hours";
  if (hours < 24) return "Within 24 hours";
  if (hours < 48) return "By tomorrow";
  return `In ~${Math.round(days)} days`;
}

// Machines still Normal today but whose health-score trend, extrapolated by
// the existing forecasting model, crosses into Warning/Critical within the
// model's forecast horizon (or is clearly degrading even if the crossing
// falls outside that horizon). Sourced entirely from DATA.riskRanking -
// the same numbers already used elsewhere (RiskRanking, MaintenanceSchedule).
function getFutureRisks(fleet) {
  const fleetById = {};
  fleet.forEach((f) => (fleetById[f.id] = f));
  return DATA.riskRanking
    .filter((r) => fleetById[r.id])
    .map((r) => ({ ...r, _machine: fleetById[r.id] }))
    .filter((r) => r._machine.status === "Normal" && (r.daysToWarning != null || r.trendDirection === "Degrading"))
    .sort((a, b) => (a.daysToWarning ?? Infinity) - (b.daysToWarning ?? Infinity));
}

// ==========================================================================
// NEAR-TERM WATCH (hour-scale) - a deliberately separate, deliberately
// simpler signal from the day-scale RUL/riskRanking model above.
// --------------------------------------------------------------------------
// riskRanking.daysToWarning comes from a model trained and evaluated at
// DAILY granularity (see 03_train_rul.py) - reporting it as "~1 hour" would
// be false precision. This instead does a plain linear-regression trend fit
// over each machine's last few *hourly* health readings (DATA.hourlySeries)
// and extrapolates when that trend would cross the next status threshold.
// It is intentionally NOT presented as a trained-model prediction - it's a
// live "at the current rate, this is where it's headed" estimate, which is
// what an hour-scale early warning can honestly promise from this data.
// ==========================================================================
function estimateNearTermTrend(machineId) {
  const rows = hourlyRows(machineId).filter((r) => r.health != null);
  if (rows.length < 4) return null;
  const recent = rows.slice(-6);
  const n = recent.length;
  const xs = recent.map((_, i) => i);
  const ys = recent.map((r) => r.health);
  const xMean = xs.reduce((a, b) => a + b, 0) / n;
  const yMean = ys.reduce((a, b) => a + b, 0) / n;
  const num = xs.reduce((s, x, i) => s + (x - xMean) * (ys[i] - yMean), 0);
  const den = xs.reduce((s, x) => s + (x - xMean) ** 2, 0) || 1;
  const slopePerHour = num / den; // health points per hour
  if (slopePerHour >= -0.15) return null; // flat or improving - nothing to warn about

  const latestHealth = ys[n - 1];
  const currentStatus = statusOf(latestHealth);
  if (currentStatus === "Critical") return null; // already in alarm, handled by the Alarms flow instead

  const threshold = currentStatus === "Normal" ? 75 : 50;
  const nextStatus = currentStatus === "Normal" ? "Warning" : "Critical";
  const hoursToNext = (latestHealth - threshold) / -slopePerHour;
  if (!Number.isFinite(hoursToNext) || hoursToNext < 0 || hoursToNext > 12) return null; // only surface genuinely near-term risk

  return { machineId, latestHealth, currentStatus, nextStatus, hoursToNext, slopePerHour };
}

function getNearTermTrendRisks(fleet) {
  return fleet
    .map((f) => {
      const trend = estimateNearTermTrend(f.id);
      return trend ? { ...trend, machine: f } : null;
    })
    .filter(Boolean)
    .sort((a, b) => a.hoursToNext - b.hoursToNext);
}
function formatHoursETA(hours) {
  if (hours < 1) return "< 1 hour";
  if (hours < 2) return "~1 hour";
  return `~${Math.round(hours)} hours`;
}

const FAILURE_ACTIONS = {
  "Bearing Wear": {
    elevated: "Schedule a bearing inspection at the next planned maintenance window.",
    critical: "Schedule immediate bearing lubrication and a full vibration spectrum analysis within 24 hours.",
  },
  "Rotor Bar Break": {
    elevated: "Check phase current balance and schedule a rotor bar continuity test.",
    critical: "Perform an immediate motor current signature analysis and restrict load within 24 hours.",
  },
  "Stator Insulation Fault": {
    elevated: "Schedule an insulation resistance test and review the cooling system's performance.",
    critical: "Perform an immediate insulation resistance test and reduce load within 24 hours.",
  },
  "Shaft Misalignment / Unbalance": {
    elevated: "Schedule a laser shaft alignment check and coupling inspection.",
    critical: "Schedule an immediate laser alignment check and coupling/foundation inspection within 24 hours.",
  },
};

// ==========================================================================
// PHOTO GUIDANCE - tells the operator, in one short line, exactly which
// physical part to point the camera at. Keyed to the same failureMode
// string already produced by the trained classifier (DATA.fleet[].failureMode
// / alarm.failureMode), so no new model logic - just a plain-language lookup
// next to a value that already exists. "hint" is the longer explanation and
// only shows on hover/tap (InfoTip) so the modal itself stays short.
// ==========================================================================
const PHOTO_GUIDANCE = {
  "Bearing Wear": {
    part: "Bearing housing (drive-end & non-drive-end)",
    hint: "Look for grease leakage, discoloration, or corrosion on both bearing housings.",
  },
  "Rotor Bar Break": {
    part: "Terminal box & overall motor body",
    hint: "The rotor is inside the housing and not visible; check for loose terminals or heat marks nearby instead.",
  },
  "Stator Insulation Fault": {
    part: "Terminal box & winding cable connections",
    hint: "Look for scorch marks, melted insulation, or a burnt smell around the connections.",
  },
  "Shaft Misalignment / Unbalance": {
    part: "Coupling & motor mounting/foundation bolts",
    hint: "Look for gaps, excess play, or loose bolts at the coupling and foundation.",
  },
};
const DEFAULT_PHOTO_GUIDANCE = {
  part: "Full machine body & nameplate",
  hint: "Not yet classified — capture the nameplate and any area that looks hot, wet, or vibrating.",
};
function getPhotoGuidance(failureMode) {
  return PHOTO_GUIDANCE[failureMode] || DEFAULT_PHOTO_GUIDANCE;
}

// A machine's maintenance workflow status is deliberately separate from its
// model-derived health status (Normal/Warning/Critical, used everywhere else
// for analytics/filters). This is the human work-order state: has anyone
// actually gone to look at it yet, and did the visit fix it or not.
const RESOLUTION_OPTIONS = [
  {
    value: "Under Maintenance",
    label: "Under Maintenance",
    hint: "Choose this if the issue is confirmed but not yet fixed - e.g. parts are on order, or the repair needs a planned shutdown.",
    icon: Wrench,
  },
  {
    value: "Resolved",
    label: "Resolved",
    hint: "Choose this if the machine has already been repaired and is back to normal operating condition.",
    icon: CheckCircle2,
  },
];

// ==========================================================================
// ALARMS - Critical machines raise an alarm that an engineer can only
// acknowledge/clear after attaching a photo (proof they physically visited
// the machine). Acknowledgements are stored in localStorage so they survive
// a page refresh; they are NOT re-derived from dashboard_data.json (that
// file is regenerated by the Python export step and has no concept of
// "who cleared what, with which photo").
// ==========================================================================
const ALARM_STORAGE_KEY = "astra_alarm_acks_v1";

function loadAckStore() {
  try {
    const raw = window.localStorage.getItem(ALARM_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch {
    return {};
  }
}
function saveAckStore(store) {
  try {
    window.localStorage.setItem(ALARM_STORAGE_KEY, JSON.stringify(store));
  } catch {
    /* localStorage unavailable (private mode, etc.) - ack just won't persist */
  }
}
function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

// A machine is "in alarm" while it's Critical. Once cleared, it stays
// cleared until the machine goes Critical again (tracked by a version
// string derived from health so a *new* critical episode re-triggers it).
function useAlarms(fleet) {
  const [acks, setAcks] = useState(loadAckStore);

  const alarms = useMemo(() => {
    return fleet
      .filter((f) => f.status === "Critical")
      .map((f) => {
        const episodeKey = `${f.id}:${f.health.toFixed(1)}`;
        const ack = acks[f.id];
        const acknowledged = !!ack && ack.episodeKey === episodeKey;
        return { ...f, episodeKey, acknowledged, ack: acknowledged ? ack : null };
      })
      .sort((a, b) => a.health - b.health);
  }, [fleet, acks]);

  const activeCount = alarms.filter((a) => !a.acknowledged).length;

  const acknowledge = (machineId, episodeKey, { photoDataUrl, photoName, engineer, note, resolution }) => {
    setAcks((prev) => {
      const next = {
        ...prev,
        [machineId]: {
          episodeKey,
          photoDataUrl,
          photoName,
          engineer: engineer || "",
          note: note || "",
          resolution: resolution || "Under Maintenance",
          ackAt: new Date().toISOString(),
        },
      };
      saveAckStore(next);
      return next;
    });
  };

  return { alarms, activeCount, acknowledge };
}

function AckModal({ alarm, onClose, onConfirm, dismissable = true, forced = false }) {
  // The popup itself can always be closed (X, backdrop click, Cancel) -
  // closing it does NOT clear the alarm. The siren sound and repeating
  // browser notification are driven separately by AlarmSiren/
  // AttentionBanner based on `activeCount`/`acknowledged`, so they keep
  // running in the background regardless of whether this modal is open or
  // closed, and the popup itself auto-reopens on refresh/re-login (see the
  // auto-interrupt effect in the main App component) as long as the alarm
  // is still unacknowledged.
  const canDismiss = dismissable;
  const [photoDataUrl, setPhotoDataUrl] = useState(null);
  const [photoName, setPhotoName] = useState("");
  const [engineer, setEngineer] = useState("");
  const [note, setNote] = useState("");
  const [resolution, setResolution] = useState(null);
  const [busy, setBusy] = useState(false);
  const fileInputRef = useRef(null);
  const guidance = getPhotoGuidance(alarm.failureMode);

  const handleFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      const url = await fileToDataUrl(file);
      setPhotoDataUrl(url);
      setPhotoName(file.name);
    } finally {
      setBusy(false);
    }
  };

  const canConfirm = !!photoDataUrl && !!resolution;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-8"
      style={{ backgroundColor: "rgba(11,31,58,0.78)" }}
      onClick={canDismiss ? onClose : undefined}
    >
      <div
        className="bg-white rounded-xl w-full max-w-3xl flex flex-col overflow-hidden"
        style={{ height: "min(90vh, 800px)", boxShadow: "0 24px 70px rgba(0,0,0,0.45)" }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between px-6 py-4 shrink-0" style={{ backgroundColor: C.red }}>
          <div className="flex items-center gap-3">
            <BellRing size={26} color="#fff" className="shrink-0" />
            <div>
              <div className="text-xs font-bold uppercase tracking-widest text-white/80">Critical Alarm — Acknowledge Required</div>
              <div className="text-2xl font-extrabold font-mono text-white">{alarm.id}</div>
              <div className="text-sm text-white/85">{alarm.plant} / {alarm.line} · Health {alarm.health.toFixed(1)}%</div>
            </div>
          </div>
          {canDismiss && (
            <button onClick={onClose} className="text-white/80 hover:text-white shrink-0">
              <X size={22} />
            </button>
          )}
        </div>

        {forced && (
          <div
            className="px-6 py-2 text-xs font-semibold flex items-center gap-2 shrink-0"
            style={{ backgroundColor: "#FCEBEA", color: C.red }}
          >
            <BellRing size={12} className="shrink-0" />
            You can close this window, but the siren and notifications keep running until it's acknowledged with a
            photo — and this popup will come back on refresh or re-login if it's still unresolved.
          </div>
        )}

        <div className="flex-1 overflow-y-auto px-6 py-6 space-y-5">
          <div
            className="rounded-md border p-3 text-sm text-slate-700 flex items-start gap-2.5"
            style={{ borderColor: C.blue + "44", backgroundColor: C.blue + "0A" }}
          >
            <Camera size={16} className="shrink-0 mt-0.5" style={{ color: C.blue }} />
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 flex-wrap">
                <span>Photo needed:</span>
                <span className="font-bold" style={{ color: C.navy }}>{guidance.part}</span>
                <InfoTip text={guidance.hint} />
              </div>
              <div className="text-xs text-slate-400 mt-0.5">
                Based on detected failure mode: <span className="font-semibold">{alarm.failureMode || "Unclassified"}</span>
              </div>
            </div>
          </div>

          <div>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="w-full flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed py-14 text-base font-semibold"
              style={{ borderColor: photoDataUrl ? C.green : C.border, color: photoDataUrl ? C.green : "#64748B" }}
            >
              {photoDataUrl ? (
                <img src={photoDataUrl} alt="Machine" className="max-h-64 rounded-lg object-cover" />
              ) : (
                <Camera size={40} />
              )}
              {photoDataUrl ? `Photo attached: ${photoName}` : busy ? "Loading photo…" : `Tap to photograph the ${guidance.part.toLowerCase()}`}
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="hidden"
              onChange={handleFile}
            />
            <div className="text-[11px] text-slate-400 mt-1.5 flex items-center gap-1">
              <ShieldCheck size={11} className="shrink-0" />
              Proof-of-presence only — the photo is attached to the record, not analyzed.
            </div>
          </div>

          <div>
            <label className="text-[11px] font-semibold uppercase tracking-wide text-slate-400 flex items-center gap-1">
              Machine status after this visit <span style={{ color: C.red }}>*</span>
            </label>
            <div className="mt-1.5 grid grid-cols-2 gap-2">
              {RESOLUTION_OPTIONS.map((opt) => {
                const Icon = opt.icon;
                const selected = resolution === opt.value;
                const color = statusColor(opt.value);
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setResolution(opt.value)}
                    className="flex flex-col items-center gap-1 rounded-lg border-2 px-3 py-3 text-sm font-semibold"
                    style={{
                      borderColor: selected ? color : C.border,
                      backgroundColor: selected ? color + "12" : "#fff",
                      color: selected ? color : "#64748B",
                    }}
                  >
                    <span className="flex items-center gap-1.5">
                      <Icon size={15} />
                      {opt.label}
                      <InfoTip text={opt.hint} />
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Engineer (optional)</label>
              <input
                value={engineer}
                onChange={(e) => setEngineer(e.target.value)}
                placeholder="Name"
                className="mt-1 w-full text-sm border rounded-md px-3 py-2"
                style={{ borderColor: C.border }}
              />
            </div>
            <div>
              <label className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Note (optional)</label>
              <input
                value={note}
                onChange={(e) => setNote(e.target.value)}
                placeholder="e.g. inspected bearing, scheduled lubrication"
                className="mt-1 w-full text-sm border rounded-md px-3 py-2"
                style={{ borderColor: C.border }}
              />
            </div>
          </div>
        </div>

        <div className="flex items-center justify-end gap-2 px-6 py-4 border-t shrink-0" style={{ borderColor: C.border }}>
          {canDismiss && (
            <button
              onClick={onClose}
              className="px-4 py-2.5 rounded-md text-sm font-medium border"
              style={{ borderColor: C.border, color: C.navy }}
            >
              Cancel
            </button>
          )}
          <button
            disabled={!canConfirm}
            onClick={() => onConfirm({ photoDataUrl, photoName, engineer, note, resolution })}
            className="flex items-center gap-1.5 px-5 py-2.5 rounded-md text-sm font-semibold text-white disabled:opacity-40 disabled:cursor-not-allowed"
            style={{ backgroundColor: resolution ? statusColor(resolution) : C.green }}
          >
            {resolution === "Under Maintenance" ? <Wrench size={16} /> : <CheckCircle2 size={16} />}
            {resolution === "Under Maintenance" ? "Save & Mark Under Maintenance" : resolution === "Resolved" ? "Save & Mark Resolved" : "Select a status to continue"}
          </button>
        </div>
      </div>
    </div>
  );
}

// ==========================================================================
// ALARM SIREN - a deliberately annoying, hard-to-ignore layer on top of the
// AttentionBanner. Browsers flat-out block audio before the user has
// interacted with the page at all - that's a platform rule, not something
// any code can override. Two paths unlock it:
//   1. Passive: the very first click/keypress anywhere on the page (nav,
//      filter chip, the popup itself, etc.) tries to resume the
//      AudioContext - works in most desktop browsers most of the time.
//   2. Guaranteed: while unlocked===false and an alarm is playing, the
//      siren pill shows an explicit "Enable Alarm Sound" button. Because
//      resume()/play() is called synchronously inside THAT click's own
//      handler, this is the one path browsers (including strict ones like
//      mobile Safari) always honor - so sound is never silently missing,
//      it just may need one guaranteed click if it arrives before any
//      other page interaction did.
// ==========================================================================
function useSirenAudio(playing) {
  const ctxRef = useRef(null);
  const timeoutRef = useRef(null);
  const [unlocked, setUnlocked] = useState(false);

  // React StrictMode (used in main.jsx) intentionally mounts every
  // component's effects, cleans them up, then mounts them again in dev -
  // this is what caught the real bug: the mount effect below used to create
  // the AudioContext and the cleanup effect closed it, but ctxRef.current
  // was never reset to null after close(). So on StrictMode's second mount,
  // getCtx() saw a truthy ref and reused the SAME now-permanently-closed
  // context forever - every later createOscillator() on it throws, which
  // silently killed the repeat-loop after just one failed tick, while
  // enableSound() still marked `unlocked = true` regardless (its resume()
  // rejection and playBeep() exception were both swallowed). That's exactly
  // why the button flipped to "Snooze" (implying sound was on) while
  // nothing ever played. Guard against a closed context here too, so this
  // can't silently happen again even if some other code path closes it.
  const getCtx = () => {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!ctxRef.current || ctxRef.current.state === "closed") {
      ctxRef.current = new AudioCtx();
    }
    return ctxRef.current;
  };

  // Actually produce one beep. Pulled out so both the passive repeat-loop
  // AND the guaranteed click-unlock path (below) trigger a beep from the
  // exact same code.
  const playBeep = (ctx) => {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(920, now);
    osc.frequency.setValueAtTime(1480, now + 0.16);
    osc.frequency.setValueAtTime(920, now + 0.32);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.linearRampToValueAtTime(0.16, now + 0.02);
    gain.gain.linearRampToValueAtTime(0.001, now + 0.46);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.48);
  };

  // Passive, best-effort unlock only (no beep) - fine for silently priming
  // the context from an unrelated click/tap elsewhere on the page, but NOT
  // sufficient on its own to guarantee the siren is actually heard (see
  // enableSound below).
  const tryUnlock = () => {
    const ctx = getCtx();
    if (!ctx) return Promise.resolve(false);
    return ctx
      .resume()
      .then(() => {
        const ok = ctx.state === "running";
        if (ok) setUnlocked(true);
        return ok;
      })
      .catch(() => false);
  };

  // GUARANTEED unlock - this is what the "Enable Alarm Sound" button calls.
  // Calling resume() and waiting for its promise, then waiting for a React
  // state update, then waiting for a LATER useEffect to finally call
  // osc.start() puts several ticks (a microtask + a render + an effect
  // flush) between the click and the first sound. Several browsers (mobile
  // Safari, some WebViews, some Chrome builds) only treat audio as
  // "user-activated" if it starts in the SAME synchronous call stack as the
  // click - by the time that later effect fires, the activation has already
  // expired, so ctx.state can report "running" while it stays completely
  // silent. That's exactly why clicking the button didn't produce sound.
  // Fix: resume() AND start the very first beep synchronously, right here,
  // inside the click handler itself.
  const enableSound = () => {
    const ctx = getCtx();
    if (!ctx) return Promise.resolve(false);
    ctx.resume().catch((err) => console.error("[alarm siren] resume() failed:", err));
    try {
      playBeep(ctx);
    } catch (err) {
      // if this browser truly can't play yet, the repeat-loop below keeps
      // retrying every 750ms once `unlocked` flips true
      console.error("[alarm siren] enableSound beep failed:", err);
    }
    setUnlocked(true);
    return Promise.resolve(true);
  };

  // Passive best-effort unlock from any interaction on the page (covers the
  // common case where the user already clicked something - e.g. logging in
  // - before an alarm even appeared). No beep involved here.
  useEffect(() => {
    tryUnlock();
    const opts = { capture: true, passive: true };
    const handler = () => tryUnlock();
    document.addEventListener("pointerdown", handler, opts);
    document.addEventListener("keydown", handler, opts);
    return () => {
      document.removeEventListener("pointerdown", handler, opts);
      document.removeEventListener("keydown", handler, opts);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Only actually schedule beeps once we KNOW the context is running -
  // scheduling oscillators against a still-suspended context is silent and
  // unreliable, which is what made the siren seem to have no sound at all.
  useEffect(() => {
    if (!playing || !unlocked) return;
    const ctx = getCtx();
    if (!ctx) return;

    let stopped = false;
    const loop = () => {
      timeoutRef.current = setTimeout(() => {
        if (stopped) return;
        try {
          playBeep(ctx);
        } catch (err) {
          // Don't let one failed tick silently kill the whole repeat-loop -
          // log it (this is exactly the kind of error that was previously
          // swallowed) and keep retrying every 750ms.
          console.error("[alarm siren] beep failed, will keep retrying:", err);
        }
        loop();
      }, 750);
    };
    // First beep of the repeat-loop fires immediately; enableSound() above
    // already played one synchronously when unlocked was triggered by the
    // button, so this just keeps the siren going every 750ms after that.
    try {
      playBeep(ctx);
    } catch (err) {
      console.error("[alarm siren] initial beep failed:", err);
    }
    loop();

    return () => {
      stopped = true;
      clearTimeout(timeoutRef.current);
    };
  }, [playing, unlocked]);

  useEffect(
    () => () => {
      if (ctxRef.current) {
        ctxRef.current.close().catch(() => {});
        ctxRef.current = null;
      }
    },
    []
  );

  return { unlocked, enableSound };
}

// Snoozing only pauses the audible siren for SNOOZE_SECONDS - it cannot
// permanently silence an unacknowledged Critical alarm. This keeps "the
// sound stays active until the operator confirms" true while still letting
// an operator work without a constant beep for a short, bounded stretch.
const SNOOZE_SECONDS = 60;

function AlarmSiren({ activeCount }) {
  const active = activeCount > 0;
  const [snoozeUntil, setSnoozeUntil] = useState(null);
  const [now, setNow] = useState(Date.now());

  useEffect(() => {
    if (!snoozeUntil) return;
    const id = setInterval(() => setNow(Date.now()), 500);
    return () => clearInterval(id);
  }, [snoozeUntil]);

  const snoozing = !!snoozeUntil && now < snoozeUntil;
  const secondsLeft = snoozing ? Math.ceil((snoozeUntil - now) / 1000) : 0;
  const playing = active && !snoozing;
  const { unlocked, enableSound } = useSirenAudio(playing);
  const needsSoundUnlock = playing && !unlocked;

  const origTitleRef = useRef(typeof document !== "undefined" ? document.title : "");
  useEffect(() => {
    if (!active) {
      document.title = origTitleRef.current;
      return;
    }
    let flip = false;
    const id = setInterval(() => {
      document.title = flip
        ? origTitleRef.current
        : `🚨 ${activeCount} CRITICAL ALARM${activeCount > 1 ? "S" : ""} — ACTION NEEDED`;
      flip = !flip;
    }, 900);
    return () => {
      clearInterval(id);
      document.title = origTitleRef.current;
    };
  }, [active, activeCount]);

  useEffect(() => {
    if (!active) setSnoozeUntil(null);
  }, [active]);

  if (!active) return null;

  return (
    <div className="fixed bottom-5 right-5 z-40">
      <div
        className="alarm-siren-btn flex items-center gap-2 rounded-full pl-3 pr-1.5 py-1.5 shadow-lg"
        style={{ backgroundColor: C.red }}
      >
        <BellRing size={16} color="#fff" className="shrink-0" />
        <span className="text-xs font-bold text-white whitespace-nowrap">
          {activeCount} active alarm{activeCount > 1 ? "s" : ""}
        </span>
        {needsSoundUnlock ? (
          <button
            onClick={enableSound}
            className="text-[11px] font-bold rounded-full px-2.5 py-1 whitespace-nowrap animate-pulse"
            style={{ backgroundColor: "#fff", color: C.red }}
            title="Your browser blocks alarm sound until you interact with the page - click to turn it on"
          >
            🔊 Enable Alarm Sound
          </button>
        ) : (
          <button
            onClick={() => setSnoozeUntil(snoozing ? null : Date.now() + SNOOZE_SECONDS * 1000)}
            className="text-[11px] font-bold rounded-full px-2.5 py-1 whitespace-nowrap"
            style={{ backgroundColor: snoozing ? "rgba(255,255,255,0.25)" : "#fff", color: snoozing ? "#fff" : C.red }}
            title="Pauses the audible siren briefly - it cannot be silenced permanently until acknowledged"
          >
            {snoozing ? `🔊 Resume in ${secondsLeft}s` : `🔇 Snooze ${SNOOZE_SECONDS}s`}
          </button>
        )}
      </div>
    </div>
  );
}

// False-alarm-reduction transparency panel. The demotion itself already
// happens upstream in export_dashboard_data.py (multi-parameter confidence +
// consecutive-reading persistence, see CRITICAL_CONFIRM_MIN_PANOMALY /
// CONSECUTIVE_CRITICAL_READINGS there) - a raw Critical-looking reading that
// fails either check is shown here as Warning, not silently dropped, so an
// engineer can see exactly which readings the filter held back and why.
function FalseAlarmFilterPanel({ fleet }) {
  const suppressed = useMemo(() => fleet.filter((f) => f.falseAlarmSuppressed), [fleet]);
  return (
    <div className="bg-white rounded-lg border p-4" style={{ borderColor: C.border }}>
      <div className="flex items-start gap-2.5">
        <ShieldCheck size={18} className="shrink-0 mt-0.5" style={{ color: C.blue }} />
        <div className="min-w-0 flex-1">
          <div className="text-sm font-semibold flex items-center gap-1.5" style={{ color: C.navy }}>
            False-alarm reduction is active
            <InfoTip text="A reading only raises the siren/popup/notification alarm once it clears TWO checks: (1) multi-parameter confidence - the anomaly-probability model and the isolation-forest outlier check must agree, not just the health score alone, and (2) consecutive-reading persistence - it must hold for 3 readings in a row (~1.5 hours), not a single noisy sample. A reading that trips the raw Critical threshold but fails either check is demoted to Warning instead of triggering the alarm - it stays visible, it just isn't allowed to interrupt the operator until confirmed." />
          </div>
          <div className="text-xs text-slate-500 mt-1">
            Every alarm below has already passed multi-parameter validation and a consecutive-reading check before it was allowed to trigger the siren/popup/notification.
          </div>
          {suppressed.length > 0 && (
            <div className="mt-3 rounded-md border p-2.5" style={{ borderColor: C.amber + "55", backgroundColor: C.amber + "0C" }}>
              <div className="text-xs font-semibold mb-1.5" style={{ color: C.navy }}>
                {suppressed.length} machine{suppressed.length > 1 ? "s" : ""} currently held at Warning — raw reading looked Critical but hasn't been confirmed yet
              </div>
              <div className="space-y-1">
                {suppressed.map((f) => (
                  <div key={f.id} className="flex items-center gap-3 text-xs text-slate-500">
                    <span className="font-mono font-semibold w-20 shrink-0" style={{ color: C.navy }}>{f.id}</span>
                    <span className="w-32 shrink-0">{f.plant} / {f.line}</span>
                    <span>Health {f.health.toFixed(1)}% · p(anomaly) {f.pAnomaly.toFixed(2)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function AlarmsPage({ alarms, onAcknowledge, fleet }) {
  if (!alarms.length) {
    return (
      <div className="space-y-5">
        <FalseAlarmFilterPanel fleet={fleet} />
        <div className="flex items-center gap-2 rounded-lg border p-6" style={{ borderColor: C.green, backgroundColor: "#EAF7F0" }}>
          <ShieldCheck size={20} style={{ color: C.green }} />
          <span className="text-sm font-medium" style={{ color: C.navy }}>
            No machines are currently in a Critical state. This log will populate automatically when one is.
          </span>
        </div>
      </div>
    );
  }

  const active = alarms.filter((a) => !a.acknowledged);
  const underMaintenance = alarms.filter((a) => a.acknowledged && a.ack.resolution === "Under Maintenance");
  const resolved = alarms.filter((a) => a.acknowledged && a.ack.resolution === "Resolved");

  return (
    <div className="space-y-6">
      <FalseAlarmFilterPanel fleet={fleet} />
      <div className="grid grid-cols-4 gap-4">
        <KPICard label="Total Critical Machines" value={alarms.length} accent={C.red} />
        <KPICard
          label="Awaiting Photo"
          value={active.length}
          accent={C.red}
          info="Critical machines with no photo on file yet."
        />
        <KPICard
          label="Under Maintenance"
          value={underMaintenance.length}
          accent={C.amber}
          icon={Wrench}
          info="Photo confirmed the issue; repair is still in progress."
        />
        <KPICard
          label="Resolved"
          value={resolved.length}
          accent={C.green}
          icon={CheckCircle2}
          info="Photo confirmed the repair is complete and the machine is back to normal."
        />
      </div>

      <div>
        <SectionLabel icon={BellRing}>Active Alarms — awaiting a photo</SectionLabel>
        {active.length === 0 ? (
          <EmptyState text="All current critical alarms have been acknowledged." />
        ) : (
          <div className="bg-white rounded-lg border overflow-hidden" style={{ borderColor: C.border }}>
            {active.map((a) => {
              const guidance = getPhotoGuidance(a.failureMode);
              return (
                <div key={a.id} className="flex items-center gap-4 px-4 py-3 border-b last:border-0" style={{ borderColor: C.border }}>
                  <span className="font-mono text-sm font-semibold w-24 shrink-0" style={{ color: C.navy }}>{a.id}</span>
                  <span className="text-xs text-slate-500 w-36 shrink-0">{a.plant} / {a.line}</span>
                  <div className="flex items-center gap-2 w-36 shrink-0">
                    <span className="text-xs tabular-nums w-10">{a.health.toFixed(1)}%</span>
                    <ProgressBar value={a.health} color={healthColor(a.health)} />
                  </div>
                  <span className="text-xs text-slate-500 flex-1 min-w-0 flex items-center gap-1">
                    Photo needed: <span className="font-bold truncate" style={{ color: C.navy }}>{guidance.part}</span>
                    <InfoTip text={guidance.hint} />
                  </span>
                  <button
                    onClick={() => onAcknowledge(a)}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold text-white shrink-0"
                    style={{ backgroundColor: C.red }}
                  >
                    <Camera size={13} /> Acknowledge with Photo
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div>
        <SectionLabel
          icon={Wrench}
          info="Machines visited and photographed, but the repair isn't finished yet."
        >
          Under Maintenance
        </SectionLabel>
        {underMaintenance.length === 0 ? (
          <EmptyState text="No machines currently under maintenance." />
        ) : (
          <ClearedAlarmGrid rows={underMaintenance} />
        )}
      </div>

      <div>
        <SectionLabel
          icon={CheckCircle2}
          info="Machines confirmed repaired and back to normal condition."
        >
          Resolved
        </SectionLabel>
        {resolved.length === 0 ? (
          <EmptyState text="No resolved alarms yet." />
        ) : (
          <ClearedAlarmGrid rows={resolved} />
        )}
      </div>
    </div>
  );
}

function ClearedAlarmGrid({ rows }) {
  return (
    <div className="grid grid-cols-2 gap-4">
      {rows.map((a) => (
        <Card key={a.id}>
          <div className="flex gap-3">
            {a.ack.photoDataUrl && (
              <img src={a.ack.photoDataUrl} alt={a.id} className="w-20 h-20 rounded-md object-cover shrink-0" />
            )}
            <div className="min-w-0 space-y-1">
              <div className="flex items-center gap-2">
                <span className="font-mono text-sm font-semibold" style={{ color: C.navy }}>{a.id}</span>
                <StatusPill status={a.ack.resolution} />
              </div>
              <div className="text-xs text-slate-500">{a.plant} / {a.line}</div>
              <div className="text-xs text-slate-400">
                Updated {new Date(a.ack.ackAt).toLocaleString()}
                {a.ack.engineer ? <> by <span className="font-semibold">{a.ack.engineer}</span></> : ""}
              </div>
              {a.ack.note && <div className="text-xs text-slate-500 italic truncate">"{a.ack.note}"</div>}
            </div>
          </div>
        </Card>
      ))}
    </div>
  );
}

// ==========================================================================
// SMALL REUSABLE COMPONENTS
// ==========================================================================

// A small, tappable/hoverable information icon that reveals a short plain-
// language explanation. Used throughout the dashboard next to every KPI,
// chart title, and table heading so a reader always has, right where they
// need it, a note on what the figure means, what data produced it, and how
// to read it - without changing any of the underlying calculations below.
function InfoTip({ text }) {
  return (
    <span className="relative inline-flex group/tip">
      <span
        tabIndex={0}
        role="note"
        aria-label={text}
        className="w-4 h-4 rounded-full flex items-center justify-center cursor-help shrink-0 outline-none"
        style={{ color: C.blue, backgroundColor: C.blue + "16" }}
      >
        <Info size={11} strokeWidth={2.5} />
      </span>
      <span
        className="pointer-events-none absolute z-30 left-1/2 -translate-x-1/2 bottom-full mb-2 w-64 rounded-lg px-3 py-2 text-xs leading-relaxed font-normal normal-case tracking-normal opacity-0 scale-95 origin-bottom group-hover/tip:opacity-100 group-hover/tip:scale-100 group-focus-within/tip:opacity-100 group-focus-within/tip:scale-100 transition-all duration-150"
        style={{ backgroundColor: C.navy, color: "#fff", boxShadow: SHADOW_MD }}
      >
        {text}
      </span>
    </span>
  );
}

function KPICard({ label, value, sub, accent, icon: Icon, info }) {
  const a = accent || C.blue;
  return (
    <div
      className="group bg-white rounded-xl border p-4 flex flex-col gap-1 min-w-0"
      style={{
        borderColor: C.border,
        borderLeftWidth: 4,
        borderLeftColor: a,
        boxShadow: SHADOW_SM,
        transition: TRANSITION,
      }}
      onMouseEnter={(e) => (e.currentTarget.style.boxShadow = SHADOW_MD)}
      onMouseLeave={(e) => (e.currentTarget.style.boxShadow = SHADOW_SM)}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
          {label}
          {info && <InfoTip text={info} />}
        </span>
        {Icon && (
          <span
            className="w-6 h-6 rounded-md flex items-center justify-center shrink-0"
            style={{ backgroundColor: a + "16", color: a }}
          >
            <Icon size={13} />
          </span>
        )}
      </div>
      <span className="text-2xl font-bold tabular-nums truncate" style={{ color: C.navy }}>
        {value}
      </span>
      {sub && <span className="text-xs text-slate-400">{sub}</span>}
    </div>
  );
}

function StatusPill({ status }) {
  const c = statusColor(status);
  return (
    <span
      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold whitespace-nowrap border"
      style={{ backgroundColor: c + "14", color: c, borderColor: c + "33" }}
    >
      <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: c, boxShadow: `0 0 0 3px ${c}22` }} />
      {status}
    </span>
  );
}

function ProgressBar({ value, max = 100, color }) {
  const pct = Math.max(0, Math.min(100, (value / max) * 100));
  return (
    <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
      <div
        className="h-full rounded-full"
        style={{ width: `${pct}%`, backgroundColor: color || C.blue, transition: "width 0.3s ease" }}
      />
    </div>
  );
}

function Card({ title, info, children, className = "" }) {
  return (
    <div
      className={"bg-white rounded-xl border p-4 " + className}
      style={{ borderColor: C.border, boxShadow: SHADOW_SM }}
    >
      {title && (
        <div className="flex items-center gap-1.5 text-sm font-semibold mb-3" style={{ color: C.navy }}>
          <span className="w-1 h-3.5 rounded-full shrink-0" style={{ backgroundColor: C.blue }} />
          {title}
          {info && <InfoTip text={info} />}
        </div>
      )}
      {!title && info && (
        <div className="flex justify-end mb-1">
          <InfoTip text={info} />
        </div>
      )}
      {children}
    </div>
  );
}

function SectionLabel({ icon: Icon, children, info }) {
  return (
    <div className="mb-3 flex items-center gap-2">
      {Icon && <Icon size={16} style={{ color: C.blue }} />}
      <span className="text-sm font-semibold uppercase tracking-wide" style={{ color: C.navy }}>
        {children}
      </span>
      {info && <InfoTip text={info} />}
    </div>
  );
}

function EmptyState({ text }) {
  return (
    <div
      className="flex items-center gap-2 rounded-lg border border-dashed p-6 text-sm text-slate-500"
      style={{ borderColor: C.border }}
    >
      <Info size={16} /> {text}
    </div>
  );
}

function Gauge({ value, label, size = 180 }) {
  const v = Math.max(0, Math.min(100, value));
  const color = v >= 75 ? C.green : v >= 50 ? C.amber : C.red;
  const data = [{ value: v }];
  return (
    <div className="flex flex-col items-center">
      <div style={{ width: size, height: size * 0.62, position: "relative" }}>
        <ResponsiveContainer width="100%" height="100%">
          <RadialBarChart innerRadius="75%" outerRadius="100%" data={data} startAngle={180} endAngle={0} barSize={14}>
            <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
            <RadialBar dataKey="value" cornerRadius={7} fill={color} background={{ fill: "#EEF2F8" }} />
          </RadialBarChart>
        </ResponsiveContainer>
        <div className="absolute inset-x-0 text-center" style={{ top: "58%" }}>
          <div className="text-xl font-bold tabular-nums" style={{ color: C.navy }}>
            {v.toFixed(1)}%
          </div>
        </div>
      </div>
      <div className="text-xs font-medium text-slate-500 mt-1 text-center">{label}</div>
    </div>
  );
}

function Donut({ data, colors, title, info }) {
  return (
    <Card title={title} info={info}>
      <ResponsiveContainer width="100%" height={220}>
        <PieChart>
          <Pie data={data} dataKey="value" nameKey="name" innerRadius={52} outerRadius={82} paddingAngle={2}>
            {data.map((d, i) => (
              <Cell key={i} fill={colors[i % colors.length]} />
            ))}
          </Pie>
          <Tooltip />
          <Legend verticalAlign="bottom" height={30} iconType="circle" wrapperStyle={{ fontSize: 12 }} />
        </PieChart>
      </ResponsiveContainer>
    </Card>
  );
}

function Chip({ active, onClick, children, tone = "dark" }) {
  const activeBg = tone === "dark" ? C.blue : C.blue;
  return (
    <button
      onClick={onClick}
      className="px-2.5 py-1 rounded-md text-xs font-medium border transition-colors"
      style={{
        backgroundColor: active ? activeBg : "transparent",
        borderColor: active ? activeBg : tone === "dark" ? "#2A4570" : C.border,
        color: active ? "#FFFFFF" : tone === "dark" ? "#AFC2E8" : "#64748B",
      }}
    >
      {children}
    </button>
  );
}

function AssetTable({ rows }) {
  return (
    <div>
      <div className="bg-white rounded-xl border overflow-x-auto" style={{ borderColor: C.border, boxShadow: SHADOW_SM }}>
        <table className="w-full text-sm">
          <thead>
            <tr className="text-left border-b sticky top-0 z-10" style={{ backgroundColor: C.surface, borderColor: C.border }}>
              {["Machine", "Plant / Production Line", "Health Score", "Remaining Useful Life (days)", "Failure Mode", "Status"].map((h) => (
                <th key={h} className="px-3 py-2.5 font-semibold text-slate-500 text-xs uppercase tracking-wide whitespace-nowrap">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr
                key={r.id}
                className="border-b last:border-0 hover:bg-blue-50/40 transition-colors"
                style={{ borderColor: C.border }}
              >
                <td className="px-3 py-2 font-mono text-xs font-semibold whitespace-nowrap" style={{ color: C.navy }}>
                  {r.id}
                </td>
                <td className="px-3 py-2 text-slate-500 whitespace-nowrap">
                  {r.plant} / {r.line}
                </td>
                <td className="px-3 py-2 w-40">
                  <div className="flex items-center gap-2">
                    <span className="tabular-nums w-12 shrink-0">{r.health.toFixed(1)}%</span>
                    <ProgressBar value={r.health} color={healthColor(r.health)} />
                  </div>
                </td>
                <td className="px-3 py-2 tabular-nums">{r.rul.toFixed(1)}</td>
                <td className="px-3 py-2 text-slate-600 whitespace-nowrap">{r.failureMode || "Not applicable"}</td>
                <td className="px-3 py-2">
                  <StatusPill status={r.status} />
                </td>
              </tr>
            ))}
            {!rows.length && (
              <tr>
                <td colSpan={6} className="px-3 py-6 text-center text-slate-400 text-sm">
                  No machines match the current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// Near-term forecast panel: machines predicted (by the existing trend model)
// to cross into Warning or Critical soon. Shown compactly on the Executive
// Overview and in full on the Failure Prediction page.
function FutureFailurePrediction({ fleet, limit }) {
  const risks = useMemo(() => getFutureRisks(fleet), [fleet]);
  const shown = limit ? risks.slice(0, limit) : risks;
  const horizon = DATA.meta?.forecastHorizonDays ?? 7;

  return (
    <div>
      <SectionLabel
        icon={Clock}
        info="Machines still Normal today whose trend is forecast to reach Warning or Critical soon. Sorted by soonest predicted onset."
      >
        Future Failure Prediction, Near-Term Watch
      </SectionLabel>
      {!shown.length ? (
        <EmptyState
          text={`No machines are currently forecasted to enter Warning/Critical within the model's ${horizon}-day forecast horizon.`}
        />
      ) : (
        <div className="bg-white rounded-xl border overflow-x-auto" style={{ borderColor: C.border, boxShadow: SHADOW_SM }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left border-b" style={{ backgroundColor: C.surface, borderColor: C.border }}>
                {["Machine", "Plant / Line", "Current Health", "Predicted Onset", "Trend", "Likely Failure Mode"].map((h) => (
                  <th key={h} className="px-3 py-2.5 font-semibold text-slate-500 text-xs uppercase tracking-wide whitespace-nowrap">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => {
                const eta = formatETA(r.daysToWarning);
                return (
                  <tr key={r.id} className="border-b last:border-0 hover:bg-amber-50/40 transition-colors" style={{ borderColor: C.border }}>
                    <td className="px-3 py-2 font-mono text-xs font-semibold whitespace-nowrap" style={{ color: C.navy }}>
                      {r.id}
                    </td>
                    <td className="px-3 py-2 text-slate-500 whitespace-nowrap">
                      {r.plant} / {r.line}
                    </td>
                    <td className="px-3 py-2 w-36">
                      <div className="flex items-center gap-2">
                        <span className="tabular-nums w-12 shrink-0">{r._machine.health.toFixed(1)}%</span>
                        <ProgressBar value={r._machine.health} color={healthColor(r._machine.health)} />
                      </div>
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold whitespace-nowrap border"
                        style={{ backgroundColor: C.amber + "14", color: "#7A5A0F", borderColor: C.amber + "33" }}
                      >
                        {eta || `Beyond ${horizon}-day horizon`}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-slate-600 whitespace-nowrap">
                      {r.trendDirection}
                      {typeof r.trendPerDay === "number" && (
                        <span className="text-slate-400"> ({r.trendPerDay > 0 ? "+" : ""}{r.trendPerDay.toFixed(2)} points/day)</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-slate-600 whitespace-nowrap">{r.dominantFailureMode || "Not applicable"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

// Hour-scale early warning panel, deliberately separate from the day-scale
// FutureFailurePrediction above it. Sourced from getNearTermTrendRisks
// (plain trend extrapolation over the last few hourly readings) - NOT the
// trained RUL/riskRanking model, and labeled as such so it isn't mistaken
// for one.
function NearTermWatchPanel({ fleet }) {
  const watch = useMemo(() => getNearTermTrendRisks(fleet), [fleet]);
  return (
    <Card
      title="Near-Term Watch (next few hours)"
      info="A short-term estimate of when a machine's health may cross its next status threshold, based on its last few hourly readings."
    >
      {watch.length === 0 ? (
        <p className="text-sm text-slate-500">No machine is currently trending toward a status change within the next several hours.</p>
      ) : (
        <div className="space-y-1.5">
          {watch.map((w) => (
            <div key={w.machineId} className="flex items-center gap-3 text-sm py-1">
              <span className="font-mono font-semibold w-20 shrink-0" style={{ color: C.navy }}>{w.machineId}</span>
              <StatusPill status={w.currentStatus} />
              <ChevronRight size={13} className="text-slate-300 shrink-0" />
              <StatusPill status={w.nextStatus} />
              <span className="text-slate-500 flex-1">in {formatHoursETA(w.hoursToNext)} at the current rate</span>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

// ==========================================================================
// SECTION 1 - EXECUTIVE OVERVIEW
// ==========================================================================
function ExecutiveOverview({ fleet }) {
  if (!fleet.length) return <EmptyState text="No machines match the current filters." />;
  const total = fleet.length;
  const avgHealth = fleet.reduce((s, f) => s + f.health, 0) / total;
  const critical = fleet.filter((f) => f.status === "Critical").length;
  const warning = fleet.filter((f) => f.status === "Warning").length;
  const nearTerm = fleet.filter((f) => f.rul < 7).length;

  const statusData = ["Normal", "Warning", "Critical"].map((s) => ({
    name: s,
    value: fleet.filter((f) => f.status === s).length,
  }));

  const lineMap = {};
  fleet.forEach((f) => {
    const k = `${f.plant} / ${f.line}`;
    if (!lineMap[k]) lineMap[k] = { sum: 0, n: 0 };
    lineMap[k].sum += f.health;
    lineMap[k].n += 1;
  });
  const lineData = Object.entries(lineMap)
    .map(([name, v]) => ({ name, health: +(v.sum / v.n).toFixed(1) }))
    .sort((a, b) => a.health - b.health);

  const watchlist = [...fleet].sort((a, b) => a.health - b.health).slice(0, 5);

  return (
    <div className="space-y-5">
      <div>
        <SectionLabel
          icon={AlertTriangle}
          info="The five lowest Health Score machines in view. Lower score and shorter Remaining Useful Life both mean higher urgency."
        >
          Priority Watchlist
        </SectionLabel>
        <AssetTable rows={watchlist} />
      </div>
      <FutureFailurePrediction fleet={fleet} limit={5} />
      <NearTermWatchPanel fleet={fleet} />
      <div className="grid grid-cols-5 gap-4">
        <KPICard
          label="Total Assets"
          value={total}
          icon={Factory}
          info="Total machines in the current filter selection."
        />
        <KPICard
          label="Fleet Average Health"
          value={`${avgHealth.toFixed(1)}%`}
          accent={avgHealth >= 75 ? C.green : avgHealth >= 50 ? C.amber : C.red}
          icon={Activity}
          info="Average Health Score (0-100%) across machines in view. Higher means healthier condition."
        />
        <KPICard
          label="Critical Assets"
          value={critical}
          accent={C.red}
          sub="Health Score below 50 percent"
          icon={AlertTriangle}
          info="Machines with Health Score below 50%. Needs prompt inspection."
        />
        <KPICard
          label="Warning Assets"
          value={warning}
          accent={C.amber}
          sub="50 to 74 percent"
          icon={AlertTriangle}
          info="Machines with Health Score between 50-74%. Degrading but not yet Critical."
        />
        <KPICard
          label="Remaining Useful Life Under 7 Days"
          value={nearTerm}
          accent={C.red}
          sub="Advance-warning window"
          icon={Clock}
          info="Machines with under 7 days of estimated Remaining Useful Life. Prioritize these for scheduling."
        />
      </div>
      <div className="grid grid-cols-3 gap-4">
        <Card
          info="Overall fleet condition at a glance. Needle moves from red to green as average health rises."
        >
          <div className="flex justify-center">
            <Gauge value={avgHealth} label="Fleet Average Health Score" size={190} />
          </div>
        </Card>
        <Donut
          data={statusData}
          colors={[C.green, C.amber, C.red]}
          title="Fleet Status Distribution"
          info="Share of the fleet in each status. A larger red/amber slice means more machines need attention."
        />
        <Card
          title="Average Health by Production Line"
          info="Average health per production line, sorted lowest first. Bars further left need the most focus."
        >
          <ResponsiveContainer width="100%" height={190}>
            <BarChart data={lineData} layout="vertical" margin={{ left: 0, right: 24 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
              <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
              <YAxis type="category" dataKey="name" width={95} tick={{ fontSize: 11 }} />
              <Tooltip formatter={(v) => `${v}%`} />
              <Bar dataKey="health" radius={[0, 4, 4, 0]}>
                {lineData.map((d, i) => (
                  <Cell key={i} fill={healthColor(d.health)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>
    </div>
  );
}

// ==========================================================================
// SECTION 2 - MACHINE HEALTH OVERVIEW
// ==========================================================================
function Heatmap({ machineIds, dateStart, dateEnd }) {
  const dates = DATA.allDates.filter((d) => (!dateStart || d >= dateStart) && (!dateEnd || d <= dateEnd));
  const lookup = {};
  machineIds.forEach((mid) => {
    const map = {};
    dailyRows(mid).forEach((r) => (map[r.date] = r.health));
    lookup[mid] = map;
  });
  if (!machineIds.length || !dates.length) return <EmptyState text="No historical data for the current filters/date range." />;
  return (
    <Card
      title="Daily Health Score Heatmap"
      info="One colored square per machine per day. Red-to-green shows worse-to-better condition."
    >
      <div className="overflow-x-auto">
        <div style={{ display: "grid", gridTemplateColumns: `88px repeat(${dates.length}, 11px)`, gap: 2, width: "max-content" }}>
          {machineIds.map((mid) => (
            <React.Fragment key={mid}>
              <div className="text-xs font-mono pr-2 flex items-center whitespace-nowrap" style={{ color: C.navy }}>
                {mid}
              </div>
              {dates.map((d) => {
                const v = lookup[mid][d];
                return (
                  <div
                    key={d}
                    title={`${mid} · ${d}: ${v != null ? v.toFixed(1) + "%" : "no reading"}`}
                    style={{ width: 11, height: 11, borderRadius: 2, backgroundColor: healthColor(v) }}
                  />
                );
              })}
            </React.Fragment>
          ))}
        </div>
      </div>
      <div className="flex items-center gap-2 mt-3 text-xs text-slate-400">
        <span>Critical</span>
        <div style={{ width: 70, height: 8, borderRadius: 4, background: `linear-gradient(to right, ${C.red}, ${C.amber}, ${C.green})` }} />
        <span>Normal</span>
        <span className="ml-4 flex items-center gap-1">
          <span style={{ width: 10, height: 10, borderRadius: 2, backgroundColor: "#E7EBF2", display: "inline-block" }} /> no reading (outside this machine's recorded window)
        </span>
      </div>
    </Card>
  );
}

// ==========================================================================
// HEALTH TREND & FORECAST - combines a machine's recorded daily Health Score
// history with a forward projection, so an operator can see not just where
// condition has been but where it's headed. The forecast is a straight-line
// continuation using the SAME trendPerDay figure already computed by
// export_dashboard_data.py and shown in the Risk Ranking table - no new
// prediction logic, just a visual of a number that already exists.
// ==========================================================================
function HealthTrendForecast({ fleet }) {
  const sortedIds = useMemo(() => [...fleet].sort((a, b) => a.health - b.health).map((f) => f.id), [fleet]);
  const [machineId, setMachineId] = useState(sortedIds[0]);
  useEffect(() => {
    if (!sortedIds.includes(machineId)) setMachineId(sortedIds[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sortedIds]);

  const machine = fleet.find((f) => f.id === machineId);
  const risk = DATA.riskRanking.find((r) => r.id === machineId);
  const history = dailyRows(machineId).filter((r) => r.health != null);

  const horizon = DATA.meta?.forecastHorizonDays || 7;
  const lastPoint = history[history.length - 1];
  const trendPerDay = risk?.trendPerDay ?? 0;
  const extendDays = Math.min(30, Math.max(horizon, risk?.daysToWarning != null ? Math.ceil(risk.daysToWarning) + 3 : horizon));

  const chartData = history.map((r) => ({ date: r.date, health: r.health }));
  if (lastPoint) {
    chartData[chartData.length - 1] = { ...chartData[chartData.length - 1], forecastHealth: lastPoint.health };
    for (let i = 1; i <= extendDays; i++) {
      const d = new Date(lastPoint.date + "T00:00:00");
      d.setDate(d.getDate() + i);
      const val = Math.max(0, Math.min(100, lastPoint.health + trendPerDay * i));
      chartData.push({ date: d.toISOString().slice(0, 10), forecastHealth: val });
    }
  }

  const eta = formatETA(risk?.daysToWarning);
  const trendLabel =
    risk?.trendDirection === "Degrading"
      ? `Degrading (${trendPerDay.toFixed(2)} pts/day)`
      : risk?.trendDirection || "Stable";

  if (!machine || !history.length) return null;

  return (
    <Card
      title="Machine Health Trend & Forecast"
      info="Solid line is actual daily Health Score; dashed line projects the current trend forward. Shows roughly when it may cross Warning (75%) or Critical (50%)."
    >
      <div className="flex items-center gap-2 mb-3 flex-wrap">
        <select
          value={machineId}
          onChange={(e) => setMachineId(e.target.value)}
          className="text-sm font-semibold border rounded-md px-2 py-1.5"
          style={{ borderColor: C.border, color: C.navy }}
        >
          {sortedIds.map((id) => (
            <option key={id} value={id}>{id}</option>
          ))}
        </select>
        <StatusPill status={machine.status} />
        <span className="text-xs text-slate-500">Trend: <span className="font-bold" style={{ color: C.navy }}>{trendLabel}</span></span>
        {eta && (
          <span
            className="text-xs font-semibold px-2.5 py-1 rounded-full ml-auto"
            style={{ backgroundColor: C.amber + "14", color: "#7A5A0F" }}
          >
            Est. reaches Warning: <span className="font-bold">{eta}</span>
          </span>
        )}
      </div>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={chartData} margin={{ left: -10, right: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
          <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={40} />
          <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
          <Tooltip
            formatter={(v, name) => [`${Number(v).toFixed(1)}%`, name === "health" ? "Actual Health" : "Forecast"]}
            labelFormatter={(d) => d}
          />
          <ReferenceLine y={75} stroke={C.amber} strokeDasharray="4 4" label={{ value: "Warning", position: "insideTopRight", fontSize: 10, fill: "#7A5A0F" }} />
          <ReferenceLine y={50} stroke={C.red} strokeDasharray="4 4" label={{ value: "Critical", position: "insideBottomRight", fontSize: 10, fill: C.red }} />
          <Line type="monotone" dataKey="health" stroke={C.blue} strokeWidth={2.5} dot={false} name="health" isAnimationActive={false} />
          <Line type="monotone" dataKey="forecastHealth" stroke={C.blue} strokeWidth={2} strokeDasharray="5 4" dot={false} name="forecastHealth" isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
      <div className="flex items-center gap-4 mt-1 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5"><span style={{ width: 14, height: 2, backgroundColor: C.blue, display: "inline-block" }} /> Actual</span>
        <span className="flex items-center gap-1.5"><span style={{ width: 14, height: 0, borderTop: `2px dashed ${C.blue}`, display: "inline-block" }} /> Forecast (trend-based)</span>
      </div>
    </Card>
  );
}

function MachineHealthOverview({ fleet, dateStart, dateEnd }) {
  if (!fleet.length) return <EmptyState text="No machines match the current filters." />;
  const normal = fleet.filter((f) => f.status === "Normal").length;
  const warning = fleet.filter((f) => f.status === "Warning").length;
  const critical = fleet.filter((f) => f.status === "Critical").length;
  const avgHealth = fleet.reduce((s, f) => s + f.health, 0) / fleet.length;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-4 gap-4">
        <KPICard
          label="Normal"
          value={normal}
          accent={C.green}
          info="Machines with Health Score of 75% or higher."
        />
        <KPICard
          label="Warning"
          value={warning}
          accent={C.amber}
          info="Machines with Health Score between 50-74%. Early signs of degradation."
        />
        <KPICard
          label="Critical"
          value={critical}
          accent={C.red}
          info="Machines with Health Score below 50%. Needs prompt inspection."
        />
        <KPICard
          label="Fleet Average Health"
          value={`${avgHealth.toFixed(1)}%`}
          info="Average Health Score (0-100%) across machines in view."
        />
      </div>
      <HealthTrendForecast fleet={fleet} />
      <div>
        <SectionLabel
          icon={Factory}
          info="Every machine in view, least healthy first."
        >
          Asset List
        </SectionLabel>
        <AssetTable rows={[...fleet].sort((a, b) => a.health - b.health)} />
      </div>
      <Heatmap machineIds={fleet.map((f) => f.id)} dateStart={dateStart} dateEnd={dateEnd} />
    </div>
  );
}

// ==========================================================================
// SECTION 3 - REAL-TIME SENSOR MONITORING (replay of real recorded data)
// ==========================================================================
function SensorReplay({ machineOptions }) {
  const [machineId, setMachineId] = useState(machineOptions[0] || null);
  useEffect(() => {
    if (!machineOptions.includes(machineId)) setMachineId(machineOptions[0] || null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [machineOptions]);

  const rows = useMemo(() => (machineId ? hourlyRows(machineId) : []), [machineId]);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(500);
  const timerRef = useRef(null);

  useEffect(() => {
    setIdx(0);
    setPlaying(false);
  }, [machineId]);

  useEffect(() => {
    clearInterval(timerRef.current);
    if (playing) {
      timerRef.current = setInterval(() => {
        setIdx((i) => {
          if (i >= rows.length - 1) {
            setPlaying(false);
            return i;
          }
          return i + 1;
        });
      }, speed);
    }
    return () => clearInterval(timerRef.current);
  }, [playing, speed, rows.length]);

  if (!machineId) return <EmptyState text="No machines match the current filters." />;
  if (!rows.length) return <EmptyState text="No recent hourly history available for this machine." />;

  const current = rows[idx];
  const windowRows = rows.slice(0, idx + 1);
  const status = statusOf(current.health);
  const fm = current.fm;
  const isCritical = current.health < 20;

  return (
    <div className="space-y-5">
      <Card>
        <div className="flex flex-wrap items-center gap-3">
          <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">Machine</span>
          <select
            value={machineId}
            onChange={(e) => setMachineId(e.target.value)}
            className="border rounded-md px-2 py-1 text-sm font-mono"
            style={{ borderColor: C.border, color: C.navy }}
          >
            {machineOptions.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <button
            onClick={() => setPlaying((p) => !p)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-medium text-white"
            style={{ backgroundColor: C.blue }}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />} {playing ? "Pause" : "Play"}
          </button>
          <button
            onClick={() => {
              setIdx(0);
              setPlaying(false);
            }}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-sm font-medium border"
            style={{ borderColor: C.border, color: C.navy }}
          >
            <RotateCcw size={14} /> Rewind
          </button>
          <div className="flex items-center gap-2 ml-auto">
            <span className="text-xs text-slate-500">Speed</span>
            <input type="range" min="150" max="1200" step="50" value={1350 - speed} onChange={(e) => setSpeed(1350 - Number(e.target.value))} />
          </div>
        </div>
        <div className="mt-2 text-xs text-slate-400">
          Replaying {machineId}'s real recorded readings ({idx + 1} of {rows.length}), scored by the actual trained models. This is not a live simulator.
        </div>
        <ProgressBar value={idx + 1} max={rows.length} color={C.blue} />
      </Card>

      <div className="grid grid-cols-4 gap-4">
        <KPICard
          label="Health Score"
          value={`${current.health.toFixed(1)}%`}
          accent={statusColor(status)}
          sub={status}
          info="Condition score (0-100%) at the current replay position. Higher means healthier."
        />
        <KPICard
          label="Predicted Remaining Useful Life"
          value={`${current.rul.toFixed(1)} days`}
          info="Estimated days this machine can keep running before maintenance is likely needed."
        />
        <KPICard
          label="Machine Identifier"
          value={machineId}
          info="Code identifying the motor currently being replayed."
        />
        <KPICard
          label="Reading Timestamp"
          value={current.t}
          info="Date and hour of the sensor reading currently shown."
        />
      </div>

      <Card>
        {status === "Normal" ? (
          <div className="flex items-center gap-2 rounded-md p-3 text-sm" style={{ backgroundColor: C.green + "14", color: "#0F6B44" }}>
            <CheckCircle2 size={16} className="shrink-0" />
            No fault indication. All monitored parameters within normal operating range.
          </div>
        ) : (
          <div
            className="rounded-md p-3 text-sm space-y-1"
            style={{ backgroundColor: (isCritical ? C.red : C.amber) + "14", color: isCritical ? "#8C2E25" : "#7A5A0F" }}
          >
            <div className="flex items-center gap-2 font-semibold">
              {isCritical ? <AlertOctagon size={16} className="shrink-0" /> : <AlertTriangle size={16} className="shrink-0" />}
              {isCritical ? "This motor needs attention now." : "Keep an eye on this motor."}
            </div>
            <div>
              <b>Predicted Failure Mode:</b> {fm || "Unclassified"}
            </div>
            <div>
              <b>Recommended Action:</b>{" "}
              {fm && FAILURE_ACTIONS[fm] ? (isCritical ? FAILURE_ACTIONS[fm].critical : FAILURE_ACTIONS[fm].elevated) : "Manual inspection by a qualified technician is required."}
            </div>
          </div>
        )}
      </Card>

      <div className="grid grid-cols-2 gap-4">
        <Card
          title="Vibration Detail (Root Mean Square, g)"
          info="Vibration (g) over the replay. Rising or spiking suggests developing mechanical wear."
        >
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={windowRows}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
              <XAxis dataKey="t" tick={{ fontSize: 9 }} minTickGap={30} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip />
              <Line type="monotone" dataKey="vibRMS" stroke={C.blue} dot={false} strokeWidth={2} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card
          title="Current Detail (Average, Amperes)"
          info="Average current (A) over the replay. Sudden jumps can indicate an electrical fault."
        >
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={windowRows}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
              <XAxis dataKey="t" tick={{ fontSize: 9 }} minTickGap={30} />
              <YAxis tick={{ fontSize: 10 }} />
              <Tooltip />
              <Line type="monotone" dataKey="curAvg" stroke={C.green} dot={false} strokeWidth={2} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>
      <Card
        title="Temperature Detail (degrees Celsius)"
        info="Winding vs ambient temperature. A widening gap suggests the motor itself is overheating."
      >
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={windowRows}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis dataKey="t" tick={{ fontSize: 9 }} minTickGap={30} />
            <YAxis tick={{ fontSize: 10 }} />
            <Tooltip />
            <Legend wrapperStyle={{ fontSize: 12 }} />
            <Line type="monotone" dataKey="tW" name="Winding" stroke={C.red} dot={false} strokeWidth={2} isAnimationActive={false} />
            <Line type="monotone" dataKey="tA" name="Ambient" stroke={C.blueLight} dot={false} strokeDasharray="4 3" isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </Card>
    </div>
  );
}

// ==========================================================================
// SECTION 4 - HISTORICAL ANALYTICS
// ==========================================================================
const SENSOR_FIELD_LABELS = {
  health: "Health Score (percent)",
  vibration: "Vibration, Root Mean Square (g)",
  temperature: "Winding Temperature (degrees Celsius)",
  current: "Average Current (Amperes)",
};

function HistoricalAnalytics({ fleet, machineIds, dateStart, dateEnd }) {
  const [selected, setSelected] = useState(machineIds.slice(0, 5));
  const [sensorField, setSensorField] = useState("vibration");
  useEffect(() => {
    setSelected((s) => {
      const kept = s.filter((m) => machineIds.includes(m));
      return kept.length ? kept : machineIds.slice(0, 5);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [machineIds]);

  if (!machineIds.length) return <EmptyState text="No historical data for the current filters/date range." />;

  const dates = DATA.allDates.filter((d) => (!dateStart || d >= dateStart) && (!dateEnd || d <= dateEnd));
  const dateSet = new Set(dates);
  const chartData = dates.map((d) => {
    const row = { date: d };
    selected.forEach((mid) => {
      const hit = dailyRows(mid).find((r) => r.date === d);
      if (hit) row[mid] = hit[sensorField];
    });
    return row;
  });

  return (
    <div className="space-y-5">
      <Card
        info="Daily value of a chosen sensor for the machines you select. A rising or falling line signals a trend."
      >
        <div className="flex flex-wrap items-center gap-3 mb-3">
          <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">Sensor Measurement</span>
          <select value={sensorField} onChange={(e) => setSensorField(e.target.value)} className="border rounded-md px-2 py-1 text-sm" style={{ borderColor: C.border, color: C.navy }}>
            {Object.entries(SENSOR_FIELD_LABELS).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
          <span className="text-xs text-slate-400">({dates.length} days in range)</span>
        </div>
        <div className="flex flex-wrap gap-1.5 mb-3">
          {machineIds.map((m) => (
            <Chip key={m} tone="light" active={selected.includes(m)} onClick={() => setSelected((s) => (s.includes(m) ? s.filter((x) => x !== m) : [...s, m]))}>
              {m}
            </Chip>
          ))}
        </div>
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
            <XAxis dataKey="date" tick={{ fontSize: 10 }} minTickGap={40} />
            <YAxis tick={{ fontSize: 10 }} />
            <Tooltip />
            <Legend wrapperStyle={{ fontSize: 11 }} />
            {selected.map((m, i) => (
              <Line key={m} type="monotone" dataKey={m} stroke={SERIES_PALETTE[i % SERIES_PALETTE.length]} dot={false} strokeWidth={2} connectNulls isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </Card>
    </div>
  );
}

// ==========================================================================
// SECTION 5 - FAILURE PREDICTION
// ==========================================================================
function IncidentTimeline({ machineIds, dateStart, dateEnd }) {
  const dates = DATA.allDates.filter((d) => (!dateStart || d >= dateStart) && (!dateEnd || d <= dateEnd));
  const rows = machineIds
    .map((mid) => {
      const events = dailyRows(mid)
        .filter((r) => dates.includes(r.date) && statusOf(r.health) !== "Normal")
        .map((r) => ({ date: r.date, status: statusOf(r.health) }));
      return { mid, events };
    })
    .filter((r) => r.events.length);

  if (!rows.length) return <EmptyState text="No Warning/Critical readings in the current filter/date selection." />;
  const idxOf = (d) => dates.indexOf(d);
  const span = Math.max(dates.length - 1, 1);

  return (
    <Card
      title="Anomaly Incident Timeline"
      info="One dot per Warning/Critical day per machine. Amber = Warning, red = Critical; hover a dot for its date."
    >
      <div className="space-y-2">
        {rows.map(({ mid, events }) => (
          <div key={mid} className="flex items-center gap-3">
            <div className="w-20 font-mono text-xs font-semibold shrink-0" style={{ color: C.navy }}>
              {mid}
            </div>
            <div className="flex-1 h-5 rounded bg-slate-50 relative" style={{ border: `1px solid ${C.border}` }}>
              {events.map((e, i) => (
                <div
                  key={i}
                  title={`${mid} · ${e.date} · ${e.status}`}
                  className="absolute rounded-full"
                  style={{
                    left: `${(idxOf(e.date) / span) * 100}%`,
                    top: "50%",
                    width: 8,
                    height: 8,
                    marginTop: -4,
                    marginLeft: -4,
                    backgroundColor: statusColor(e.status),
                  }}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
      <div className="flex items-center gap-4 mt-3 text-xs text-slate-500">
        <span>{dates[0]}</span>
        <span className="ml-auto">{dates[dates.length - 1]}</span>
      </div>
    </Card>
  );
}

function FailurePrediction({ fleet, machineIds, dateStart, dateEnd }) {
  const [machineId, setMachineId] = useState(fleet[0]?.id);
  useEffect(() => {
    if (!fleet.find((f) => f.id === machineId)) setMachineId(fleet[0]?.id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fleet]);

  if (!fleet.length) return <EmptyState text="No machines match the current filters." />;
  const machine = fleet.find((f) => f.id === machineId) || fleet[0];

  const flagged = fleet.filter((f) => f.failureMode);
  const fmCounts = {};
  flagged.forEach((f) => (fmCounts[f.failureMode] = (fmCounts[f.failureMode] || 0) + 1));
  const fmData = Object.entries(fmCounts).map(([name, value]) => ({ name, value }));

  const importance = DATA.featureImportance;
  const isCritical = machine.health < 20;

  return (
    <div className="space-y-5">
      <FutureFailurePrediction fleet={fleet} />
      <Card>
        <div className="flex items-center gap-3">
          <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">Machine to inspect</span>
          <select value={machine.id} onChange={(e) => setMachineId(e.target.value)} className="border rounded-md px-2 py-1 text-sm font-mono" style={{ borderColor: C.border, color: C.navy }}>
            {[...fleet].sort((a, b) => a.health - b.health).map((f) => (
              <option key={f.id} value={f.id}>
                {f.id} - {f.health.toFixed(1)}%
              </option>
            ))}
          </select>
        </div>
      </Card>

      <div className="grid grid-cols-3 gap-4">
        <Card
          info="Probability (0-100%) this machine's current readings are abnormal. Green to red as risk rises."
        >
          <div className="flex justify-center">
            <Gauge value={machine.pAnomaly * 100} label="Anomaly Probability" size={170} />
          </div>
        </Card>
        <Card
          info="Key model outputs for this machine in one place: Remaining Useful Life, failure mode, and Health Score."
        >
          <div className="space-y-3">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Predicted Remaining Useful Life</div>
              <div className="text-xl font-bold tabular-nums" style={{ color: C.navy }}>
                {machine.rul.toFixed(1)} days
              </div>
            </div>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Predicted Failure Mode</div>
              <div className="text-lg font-semibold" style={{ color: C.navy }}>
                {machine.failureMode || "None"}
              </div>
            </div>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">Health Score</div>
              <div className="text-xl font-bold tabular-nums" style={{ color: statusColor(machine.status) }}>
                {machine.health.toFixed(1)} %
              </div>
            </div>
          </div>
        </Card>
        {fmData.length ? (
          <Donut
            data={fmData}
            colors={SERIES_PALETTE}
            title="Predicted Failure Mode Distribution"
            info="Count of machines per predicted failure mode. Larger slice means more common."
          />
        ) : (
          <Card title="Predicted Failure Mode Distribution">
            <div className="flex items-center gap-2 rounded-md p-3 text-sm" style={{ backgroundColor: C.green + "14", color: "#0F6B44" }}>
              <CheckCircle2 size={16} className="shrink-0" />
              No machine in the current filter selection has an active failure-mode flag.
            </div>
          </Card>
        )}
      </div>

      <Card>
        {machine.status === "Normal" ? (
          <div className="flex items-center gap-2 rounded-md p-3 text-sm" style={{ backgroundColor: C.green + "14", color: "#0F6B44" }}>
            <CheckCircle2 size={16} className="shrink-0" />
            No fault indication. All monitored parameters within normal operating range.
          </div>
        ) : (
          <div
            className="rounded-md p-3 text-sm space-y-1"
            style={{ backgroundColor: (isCritical ? C.red : C.amber) + "14", color: isCritical ? "#8C2E25" : "#7A5A0F" }}
          >
            <div className="flex items-center gap-2 font-semibold">
              {isCritical ? <AlertOctagon size={16} className="shrink-0" /> : <AlertTriangle size={16} className="shrink-0" />}
              {isCritical ? "This motor needs attention now." : "Keep an eye on this motor."}
              {machine.override && (
                <span className="flex items-center gap-1">
                  <Lock size={14} className="shrink-0" /> AUTOMATIC CRITICAL OVERRIDE ACTIVE
                </span>
              )}
            </div>
            <div>
              <b>Recommended Action:</b>{" "}
              {machine.failureMode && FAILURE_ACTIONS[machine.failureMode]
                ? isCritical
                  ? FAILURE_ACTIONS[machine.failureMode].critical
                  : FAILURE_ACTIONS[machine.failureMode].elevated
                : "Manual inspection by a qualified technician is required."}
            </div>
          </div>
        )}
      </Card>

      <Card
        title="Feature Importance, Anomaly Model (Random Forest)"
        info="Feature importance for the anomaly model. Longer bars influence its decisions most."
      >
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={[...importance].reverse()} layout="vertical" margin={{ left: 0, right: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
            <XAxis type="number" tick={{ fontSize: 10 }} />
            <YAxis type="category" dataKey="feature" width={170} tick={{ fontSize: 9 }} />
            <Tooltip />
            <Bar dataKey="importance" fill={C.blue} radius={[0, 4, 4, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <SectionLabel
        icon={Activity}
        info="One dot per Warning/Critical day per machine. Amber = Warning, red = Critical."
      >
        Anomaly Incident Timeline
      </SectionLabel>
      <IncidentTimeline machineIds={machineIds} dateStart={dateStart} dateEnd={dateEnd} />
    </div>
  );
}

// ==========================================================================
// SECTION 6 - REMAINING USEFUL LIFE (RUL)
// ==========================================================================
function RULPage({ fleet }) {
  if (!fleet.length) return <EmptyState text="No machines match the current filters." />;
  const avgRul = fleet.reduce((s, f) => s + f.rul, 0) / fleet.length;
  const worst = [...fleet].sort((a, b) => a.rul - b.rul)[0];
  const under7 = fleet.filter((f) => f.rul < 7).length;
  const under30 = fleet.filter((f) => f.rul < 30).length;

  const barData = [...fleet].sort((a, b) => a.rul - b.rul);
  const scatterByStatus = ["Normal", "Warning", "Critical"].map((s) => ({
    status: s,
    points: fleet.filter((f) => f.status === s).map((f) => ({ rul: f.rul, health: f.health, id: f.id })),
  }));
  const urgent = [...fleet].sort((a, b) => a.rul - b.rul).slice(0, 6);
  const horizonCap = 90;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-4 gap-4">
        <KPICard
          label="Fleet Average Remaining Useful Life"
          value={`${avgRul.toFixed(1)} days`}
          icon={Clock}
          info="Average estimated days-to-maintenance across machines in view."
        />
        <KPICard
          label="Shortest Remaining Useful Life"
          value={`${worst.rul.toFixed(1)} days`}
          sub={worst.id}
          accent={C.red}
          icon={AlertTriangle}
          info="Machine with the least estimated running time left."
        />
        <KPICard
          label="Remaining Useful Life Under 7 Days"
          value={under7}
          accent={C.red}
          icon={Clock}
          info="Machines with under 7 days of estimated life remaining."
        />
        <KPICard
          label="Remaining Useful Life Under 30 Days"
          value={under30}
          accent={C.amber}
          icon={Clock}
          info="Machines with under 30 days of estimated life remaining."
        />
      </div>
      <div className="grid grid-cols-2 gap-4">
        <Card
          title="Remaining Useful Life by Machine"
          info="Machines ranked by estimated running time left, shortest first."
        >
          <ResponsiveContainer width="100%" height={Math.max(280, barData.length * 24)}>
            <BarChart data={barData} layout="vertical" margin={{ left: 0, right: 30 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
              <XAxis type="number" tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="id" width={70} tick={{ fontSize: 10, fontFamily: "monospace" }} />
              <Tooltip formatter={(v) => `${v} days`} />
              <Bar dataKey="rul" radius={[0, 4, 4, 0]}>
                {barData.map((d, i) => (
                  <Cell key={i} fill={d.rul < 7 ? C.red : d.rul < 30 ? C.amber : C.green} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card
          title="Remaining Useful Life Compared to Health Score"
          info="Remaining Useful Life vs Health Score per machine. Lower-left points are most urgent."
        >
          <ResponsiveContainer width="100%" height={Math.max(280, barData.length * 24)}>
            <ScatterChart margin={{ left: 0, right: 20, top: 10, bottom: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={C.border} />
              <XAxis type="number" dataKey="rul" name="Remaining Useful Life (days)" tick={{ fontSize: 10 }} />
              <YAxis type="number" dataKey="health" name="Health Score (percent)" domain={[0, 100]} tick={{ fontSize: 10 }} />
              <Tooltip cursor={{ strokeDasharray: "3 3" }} formatter={(v, n) => [v, n]} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {scatterByStatus.map((s) => (
                <Scatter key={s.status} name={s.status} data={s.points} fill={statusColor(s.status)} />
              ))}
            </ScatterChart>
          </ResponsiveContainer>
        </Card>
      </div>
      <div>
        <SectionLabel
          icon={Clock}
          info="How much estimated life is left on the six most urgent machines. Fuller red bar means less time remains."
        >
          Most Urgent Assets
        </SectionLabel>
        <Card>
          <div className="space-y-2">
            {urgent.map((f) => {
              const used = 1 - Math.min(f.rul / horizonCap, 1);
              return (
                <div key={f.id} className="flex items-center gap-3">
                  <div className="w-20 font-mono text-xs font-semibold shrink-0" style={{ color: C.navy }}>
                    {f.id}
                  </div>
                  <ProgressBar value={used * 100} color={f.rul < 7 ? C.red : f.rul < 30 ? C.amber : C.green} />
                  <div className="w-24 text-xs text-right shrink-0 text-slate-500">{f.rul.toFixed(1)} days left</div>
                </div>
              );
            })}
          </div>
        </Card>
      </div>
      <div>
        <SectionLabel
          icon={Clock}
          info="Every machine ranked by Remaining Useful Life, shortest first."
        >
          Full Remaining Useful Life Table
        </SectionLabel>
        <AssetTable rows={[...fleet].sort((a, b) => a.rul - b.rul)} />
      </div>
    </div>
  );
}

// ==========================================================================
// SECTION 7 - MACHINE RISK RANKING
// ==========================================================================
function RiskRanking({ rows }) {
  if (!rows.length) return <EmptyState text="No historical data for the current filters." />;
  const highlights = rows.filter((r) => r.avgPeriod < 50 || r.trendDirection === "Degrading").slice(0, 3);
  const chartData = [...rows].sort((a, b) => a.probDegraded - b.probDegraded);

  return (
    <div className="space-y-5">
      <Card
        info="Machines trending toward degradation soonest. Red needs attention sooner than amber."
      >
        <div className="text-xs text-slate-500 mb-3">
          Looks at each motor's Health Score trend over the last <b>{DATA.meta.trendWindowDays} days</b> and projects <b>{DATA.meta.forecastHorizonDays} days</b> ahead.
        </div>
        {highlights.length ? (
          <div className="space-y-2">
            {highlights.map((r) => (
              <div
                key={r.id}
                className="rounded-md p-3 text-sm"
                style={{
                  backgroundColor: (r.avgPeriod < 20 ? C.red : C.amber) + "14",
                  color: r.avgPeriod < 20 ? "#8C2E25" : "#7A5A0F",
                }}
              >
                {r.summary}
              </div>
            ))}
          </div>
        ) : (
          <div className="flex items-center gap-2 rounded-md p-3 text-sm" style={{ backgroundColor: C.green + "14", color: "#0F6B44" }}>
            <CheckCircle2 size={16} className="shrink-0" />
            No machine needs attention over the trend window. Fleet is Stable or Improving.
          </div>
        )}
      </Card>

      <Card
        title="Near-Term Degradation Risk by Machine"
        info="Machines ranked by probability of degrading soon. Longer red bar means higher risk."
      >
        <ResponsiveContainer width="100%" height={Math.max(280, chartData.length * 24)}>
          <BarChart data={chartData} layout="vertical" margin={{ left: 0, right: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={C.border} horizontal={false} />
            <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 10 }} />
            <YAxis type="category" dataKey="id" width={70} tick={{ fontSize: 10, fontFamily: "monospace" }} />
            <Tooltip formatter={(v) => `${v}%`} />
            <Bar dataKey="probDegraded" radius={[0, 4, 4, 0]}>
              {chartData.map((d, i) => (
                <Cell key={i} fill={healthColor(100 - d.probDegraded)} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Card>

      <div>
        <SectionLabel
          icon={Trophy}
          info="Full risk assessment per machine: trend, forecast, and recommended action."
        >
          Full Risk Ranking Table
        </SectionLabel>
        <div className="bg-white rounded-lg border overflow-x-auto" style={{ borderColor: C.border }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left border-b" style={{ backgroundColor: C.surface, borderColor: C.border }}>
                {["Machine", "Trend", "Current Health", "Forecasted Health", "Risk", "Days to Warning", "Suspected Fault", "Recommended Action"].map((h) => (
                  <th key={h} className="px-3 py-2 font-semibold text-slate-500 text-xs uppercase whitespace-nowrap">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="border-b last:border-0 hover:bg-slate-50" style={{ borderColor: C.border }}>
                  <td className="px-3 py-2 font-mono text-xs font-semibold" style={{ color: C.navy }}>
                    {r.id}
                  </td>
                  <td className="px-3 py-2 whitespace-nowrap">
                    <span
                      className="inline-flex items-center gap-1.5"
                      style={{ color: r.trendDirection === "Degrading" ? C.red : r.trendDirection === "Improving" ? C.green : "#64748B" }}
                    >
                      <Circle
                        size={8}
                        fill={r.trendDirection === "Degrading" ? C.red : r.trendDirection === "Improving" ? C.green : "#CBD5E1"}
                        stroke="none"
                      />
                      {r.trendDirection}
                    </span>
                  </td>
                  <td className="px-3 py-2 tabular-nums">{r.current.toFixed(1)}%</td>
                  <td className="px-3 py-2 tabular-nums">{r.forecast.toFixed(1)}%</td>
                  <td className="px-3 py-2 w-32">
                    <div className="flex items-center gap-2">
                      <span className="tabular-nums w-9">{r.probDegraded.toFixed(0)}%</span>
                      <ProgressBar value={r.probDegraded} color={healthColor(100 - r.probDegraded)} />
                    </div>
                  </td>
                  <td className="px-3 py-2 tabular-nums">{r.daysToWarning != null ? r.daysToWarning.toFixed(1) : "Not applicable"}</td>
                  <td className="px-3 py-2 text-slate-600 whitespace-nowrap">{r.dominantFailureMode || "Not applicable"}</td>
                  <td className="px-3 py-2 text-slate-600 max-w-xs">{r.recommendedAction}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ==========================================================================
// SECTION 8 - MAINTENANCE SCHEDULE
// ==========================================================================
function MaintenanceSchedule({ rows }) {
  if (!rows.length) return <EmptyState text="No maintenance actions currently required for the filtered fleet." />;
  const immediate = rows.filter((r) => r.priority === "Immediate").length;
  const thisWeek = rows.filter((r) => r.priority === "This Week").length;
  const maxOffset = Math.max(30, ...rows.map((r) => r.offsetDays));
  const priorityColor = { Immediate: C.red, "This Week": C.amber, "This Month": C.blueLight, Monitor: C.green };

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-3 gap-4">
        <KPICard
          label="Open Actions"
          value={rows.length}
          info="Total recommended maintenance actions across the filtered fleet."
        />
        <KPICard
          label="Immediate"
          value={immediate}
          accent={C.red}
          info="Actions that should be carried out right away, with no safe delay."
        />
        <KPICard
          label="This Week"
          value={thisWeek}
          accent={C.amber}
          info="Actions that should be scheduled within the next 7 days."
        />
      </div>
      <div className="flex items-center gap-1.5 text-xs text-slate-400">
        <Calendar size={13} className="shrink-0" />
        Schedule dates are relative to each machine's own most recent recorded reading.
      </div>

      <Card
        title="Maintenance Schedule Timeline"
        info="When each recommended action is due. Bars further right are scheduled sooner."
      >
        <div className="space-y-2">
          {rows.map((r) => {
            const pct = Math.min(100, (r.offsetDays / maxOffset) * 100);
            const color = priorityColor[r.priority] || C.blue;
            return (
              <div key={r.id} className="flex items-center gap-3">
                <div className="w-20 font-mono text-xs font-semibold shrink-0" style={{ color: C.navy }}>
                  {r.id}
                </div>
                <div className="flex-1 h-5 rounded bg-slate-100 relative overflow-hidden">
                  <div className="h-full rounded flex items-center justify-end pr-2" style={{ width: `${Math.max(pct, 6)}%`, backgroundColor: color }}>
                    <span className="text-[10px] text-white font-medium whitespace-nowrap">{r.scheduledDate}</span>
                  </div>
                </div>
                <div className="w-24 text-xs shrink-0" style={{ color }}>
                  {r.priority}
                </div>
              </div>
            );
          })}
        </div>
      </Card>

      <div>
        <SectionLabel
          icon={Wrench}
          info="Every open maintenance action. Sort by Priority, starting with Immediate."
        >
          Maintenance Work List
        </SectionLabel>
        <div className="bg-white rounded-lg border overflow-x-auto" style={{ borderColor: C.border }}>
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left border-b" style={{ backgroundColor: C.surface, borderColor: C.border }}>
                {["Machine", "Priority", "Scheduled Date", "Suspected Fault", "Recommended Action"].map((h) => (
                  <th key={h} className="px-3 py-2 font-semibold text-slate-500 text-xs uppercase whitespace-nowrap">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} className="border-b last:border-0 hover:bg-slate-50" style={{ borderColor: C.border }}>
                  <td className="px-3 py-2 font-mono text-xs font-semibold" style={{ color: C.navy }}>
                    {r.id}
                  </td>
                  <td className="px-3 py-2" style={{ color: priorityColor[r.priority] }}>
                    {r.priority}
                  </td>
                  <td className="px-3 py-2 tabular-nums">{r.scheduledDate}</td>
                  <td className="px-3 py-2 text-slate-600 whitespace-nowrap">{r.dominantFailureMode || "Not applicable"}</td>
                  <td className="px-3 py-2 text-slate-600 max-w-md">{r.recommendedAction}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

// ==========================================================================
// REALTIME DATA & RETRAIN - new navbar module.
//
// Mirrors the "Predictive Maintenance (PoC) - Local / Simulation Mode"
// panel from the bootcamp slide deck (Rotary Controls sliders + Model &
// Artefak status), but wired to the REAL project instead of a mock:
//   - "Add Reading to CSV" calls the local backend (realtime_server.py),
//     which appends one row to
//     induction_motor_predictive_maintenance_dummy_data.csv - the exact
//     file 01_feature_engineering.py already reads.
//   - "Train Now" calls the same backend, which re-runs the existing
//     Python pipeline end-to-end (01 -> 02 -> 03 -> 04 ->
//     export_dashboard_data.py, in that order, unmodified) and copies the
//     freshly exported dashboard_data.json into dashboard-app/src/ so a
//     page reload shows the retrained numbers.
// See realtime_server.py for the backend and README.md "Part C" for setup.
// ==========================================================================
const SENSOR_SLIDER_DEFAULTS = {
  current_A: 5.2, temperature_C: 40, rpm: 1500, vibration_g: 0.02,
  torque_Nm: 10, audio_level_dB: 40,
};

const PIPELINE_STEPS = [
  { key: "01_feature_engineering.py", label: "Feature Engineering", desc: "raw CSV -> features.parquet" },
  { key: "02_train_anomaly.py", label: "Train Anomaly Model", desc: "RandomForest + IsolationForest" },
  { key: "03_train_rul.py", label: "Train RUL Model", desc: "GradientBoosting regressor" },
  { key: "04_train_failure_mode.py", label: "Train Failure-Mode Model", desc: "RandomForest classifier" },
  { key: "export_dashboard_data.py", label: "Export Dashboard Data", desc: "-> dashboard_data.json" },
];

const KNOWN_MODELS = [
  { file: "model_anomaly_hybrid.joblib", desc: "IsolationForest + RandomForest (anomaly detection)" },
  { file: "model_rul_gbm.joblib", desc: "GradientBoosting (Remaining Useful Life)" },
  { file: "model_failure_mode_rf.joblib", desc: "RandomForest (failure-mode classifier)" },
];

function SliderRow({ label, value, onChange, min, max, step, unit }) {
  return (
    <div>
      <div className="flex items-center justify-between text-xs mb-1">
        <span className="font-semibold text-slate-600">{label}</span>
        <span className="font-mono font-semibold tabular-nums" style={{ color: C.navy }}>
          {value}{unit}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="w-full"
        style={{ accentColor: C.blue }}
      />
    </div>
  );
}

function RealtimeIngest() {
  const [machineList, setMachineList] = useState([]);
  const [machinesLoading, setMachinesLoading] = useState(true);
  const [machinesError, setMachinesError] = useState(null);
  const [machineId, setMachineId] = useState("");

  const [sensors, setSensors] = useState(SENSOR_SLIDER_DEFAULTS);
  const [healthStatus, setHealthStatus] = useState("Normal");
  const [failureMode, setFailureMode] = useState("none");

  const [adding, setAdding] = useState(false);
  const [addError, setAddError] = useState(null);
  const [addedRows, setAddedRows] = useState([]);

  const [trainState, setTrainState] = useState({ status: "idle", log: [], current_step: null });
  const pollRef = useRef(null);

  const loadMachines = React.useCallback(() => {
    setMachinesLoading(true);
    setMachinesError(null);
    fetch("/api/machines")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then((data) => {
        setMachineList(data.machines || []);
        if (data.machines?.length && !machineId) setMachineId(data.machines[0].id);
      })
      .catch((e) => setMachinesError(String(e.message || e)))
      .finally(() => setMachinesLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => { loadMachines(); }, [loadMachines]);

  // Prefill sliders with that machine's last known reading so "add data" is
  // an adjustment from reality, not a guess from zero.
  useEffect(() => {
    const m = machineList.find((x) => x.id === machineId);
    if (!m) return;
    setSensors({
      current_A: m.current_avg_A,
      temperature_C: m.temperature_winding_C,
      rpm: m.rpm,
      vibration_g: m.vibration_rms_g,
      torque_Nm: m.torque_Nm,
      audio_level_dB: m.audio_level_dB,
    });
  }, [machineId, machineList]);

  function setSensor(key, value) {
    setSensors((s) => ({ ...s, [key]: value }));
  }

  async function handleAddReading() {
    if (!machineId) return;
    setAdding(true);
    setAddError(null);
    try {
      const res = await fetch("/api/readings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          machine_id: machineId,
          current_A: sensors.current_A,
          temperature_C: sensors.temperature_C,
          rpm: sensors.rpm,
          vibration_g: sensors.vibration_g,
          torque_Nm: sensors.torque_Nm,
          audio_level_dB: sensors.audio_level_dB,
          health_status: healthStatus,
          failure_mode: failureMode,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      setAddedRows((rows) => [data.row, ...rows].slice(0, 8));
      loadMachines(); // refresh "last known reading" (operating_hours advanced, etc.)
    } catch (e) {
      setAddError(String(e.message || e));
    } finally {
      setAdding(false);
    }
  }

  function stopPolling() {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }

  async function pollStatus() {
    try {
      const res = await fetch("/api/train/status");
      const data = await res.json();
      setTrainState(data);
      if (data.status === "success" || data.status === "error") stopPolling();
    } catch {
      // transient network hiccup while polling - next tick will retry
    }
  }

  async function handleTrain() {
    setAddError(null);
    try {
      const res = await fetch("/api/train", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      setTrainState({ status: "running", log: [], current_step: null });
      stopPolling();
      pollRef.current = setInterval(pollStatus, 1200);
    } catch (e) {
      setAddError(String(e.message || e));
    }
  }

  useEffect(() => () => stopPolling(), []);

  const training = trainState.status === "running";
  const currentStepIdx = PIPELINE_STEPS.findIndex((s) => s.key === trainState.current_step);
  const backendUnreachable = !machinesLoading && machinesError;

  return (
    <div className="space-y-5">
      {backendUnreachable && (
        <div
          className="flex items-start gap-2 rounded-lg border p-4 text-sm"
          style={{ borderColor: C.red, backgroundColor: "#FDECEC", color: C.redDark }}
        >
          <AlertOctagon size={16} className="mt-0.5 shrink-0" />
          <div>
            <div className="font-semibold">Can&apos;t reach the local realtime API ({machinesError}).</div>
            <div className="mt-1">
              Start it with <code className="font-mono bg-white/60 px-1 rounded">python realtime_server.py</code>{" "}
              from the project root (installs: <code className="font-mono bg-white/60 px-1 rounded">pip install -r requirements.txt</code>).
              It must be running alongside <code className="font-mono bg-white/60 px-1 rounded">npm run dev</code>.
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-5 gap-5">
        {/* LEFT: add a realtime reading ------------------------------------ */}
        <div className="xl:col-span-3 space-y-4">
          <Card
            title="Add Realtime Reading"
            info="Appends one row to induction_motor_predictive_maintenance_dummy_data.csv - the same CSV the training pipeline reads. Sliders default to that machine's last known reading."
          >
            <div className="flex items-center gap-2 mb-4">
              <span className="text-xs font-semibold text-slate-600 shrink-0">Machine</span>
              <select
                value={machineId}
                onChange={(e) => setMachineId(e.target.value)}
                disabled={machinesLoading || !machineList.length}
                className="border rounded-md px-2 py-1.5 text-sm font-mono flex-1"
                style={{ borderColor: C.border, color: C.navy }}
              >
                {machineList.map((m) => (
                  <option key={m.id} value={m.id}>{m.id}</option>
                ))}
              </select>
              <button
                onClick={loadMachines}
                title="Refresh machine list / last readings"
                className="p-1.5 rounded-md border"
                style={{ borderColor: C.border, color: C.navy }}
              >
                <RefreshCw size={14} className={machinesLoading ? "animate-spin" : ""} />
              </button>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4">
              <SliderRow label="Current (avg, A)" unit=" A" min={0} max={15} step={0.01}
                value={sensors.current_A} onChange={(v) => setSensor("current_A", v)} />
              <SliderRow label="Winding Temperature" unit=" °C" min={20} max={120} step={0.1}
                value={sensors.temperature_C} onChange={(v) => setSensor("temperature_C", v)} />
              <SliderRow label="Speed" unit=" RPM" min={0} max={3000} step={1}
                value={sensors.rpm} onChange={(v) => setSensor("rpm", v)} />
              <SliderRow label="Vibration (RMS)" unit=" g" min={0} max={0.2} step={0.001}
                value={sensors.vibration_g} onChange={(v) => setSensor("vibration_g", v)} />
              <SliderRow label="Torque" unit=" N·m" min={0} max={30} step={0.1}
                value={sensors.torque_Nm} onChange={(v) => setSensor("torque_Nm", v)} />
              <SliderRow label="Audio Level" unit=" dB" min={0} max={100} step={0.1}
                value={sensors.audio_level_dB} onChange={(v) => setSensor("audio_level_dB", v)} />
            </div>

            <div className="grid grid-cols-2 gap-4 mt-4">
              <div>
                <div className="text-xs font-semibold text-slate-600 mb-1">Health Status (label)</div>
                <select
                  value={healthStatus}
                  onChange={(e) => setHealthStatus(e.target.value)}
                  className="border rounded-md px-2 py-1.5 text-sm w-full"
                  style={{ borderColor: C.border, color: C.navy }}
                >
                  {["Normal", "Warning", "Critical", "Failure"].map((s) => <option key={s}>{s}</option>)}
                </select>
              </div>
              <div>
                <div className="text-xs font-semibold text-slate-600 mb-1">Failure Mode (label)</div>
                <select
                  value={failureMode}
                  onChange={(e) => setFailureMode(e.target.value)}
                  className="border rounded-md px-2 py-1.5 text-sm w-full"
                  style={{ borderColor: C.border, color: C.navy }}
                >
                  {["none", "bearing_wear", "rotor_bar_break", "shaft_misalignment_unbalance"].map((s) => (
                    <option key={s}>{s}</option>
                  ))}
                </select>
              </div>
            </div>

            {addError && (
              <div className="mt-3 text-xs font-semibold" style={{ color: C.red }}>{addError}</div>
            )}

            <button
              onClick={handleAddReading}
              disabled={adding || !machineId}
              className="mt-4 w-full flex items-center justify-center gap-2 rounded-md py-2.5 text-sm font-semibold text-white disabled:opacity-50"
              style={{ backgroundColor: C.blue }}
            >
              {adding ? <Loader2 size={15} className="animate-spin" /> : <Database size={15} />}
              {adding ? "Adding to CSV..." : "Add Reading to CSV"}
            </button>
          </Card>

          {addedRows.length > 0 && (
            <Card title="Recently Added (this session)" info="Rows appended to the CSV since this page loaded.">
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-left text-slate-500 border-b" style={{ borderColor: C.border }}>
                      <th className="py-1.5 pr-3">Timestamp</th>
                      <th className="py-1.5 pr-3">Machine</th>
                      <th className="py-1.5 pr-3">Current (avg)</th>
                      <th className="py-1.5 pr-3">Temp (winding)</th>
                      <th className="py-1.5 pr-3">RPM</th>
                      <th className="py-1.5 pr-3">Vib RMS</th>
                      <th className="py-1.5 pr-3">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {addedRows.map((r, i) => (
                      <tr key={i} className="border-b last:border-0" style={{ borderColor: C.border }}>
                        <td className="py-1.5 pr-3 font-mono">{r.timestamp}</td>
                        <td className="py-1.5 pr-3 font-mono font-semibold" style={{ color: C.navy }}>{r.machine_id}</td>
                        <td className="py-1.5 pr-3 tabular-nums">{r.current_avg_A} A</td>
                        <td className="py-1.5 pr-3 tabular-nums">{r.temperature_winding_C} °C</td>
                        <td className="py-1.5 pr-3 tabular-nums">{r.rpm}</td>
                        <td className="py-1.5 pr-3 tabular-nums">{r.vibration_rms_g} g</td>
                        <td className="py-1.5 pr-3 font-semibold" style={{ color: statusColor(r.health_status) }}>
                          {r.health_status}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}
        </div>

        {/* RIGHT: model status + train pipeline ------------------------------ */}
        <div className="xl:col-span-2 space-y-4">
          <Card title="Model & Artefak" info="Trained model files already present in the project root.">
            <div className="space-y-2.5">
              {KNOWN_MODELS.map((m) => (
                <div key={m.file} className="flex items-start gap-2 text-xs">
                  <CheckCircle2 size={14} className="mt-0.5 shrink-0" style={{ color: C.green }} />
                  <div className="min-w-0">
                    <div className="font-mono font-semibold truncate" style={{ color: C.navy }}>{m.file}</div>
                    <div className="text-slate-500">{m.desc}</div>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          <Card
            title="Retrain Pipeline"
            info="Runs the existing Python scripts in order, exactly as in README.md Part A: feature engineering, the 3 model-training scripts, then export_dashboard_data.py."
          >
            <div className="space-y-2 mb-4">
              {PIPELINE_STEPS.map((s, i) => {
                const done = training && currentStepIdx > i;
                const active = training && currentStepIdx === i;
                const finishedOk = trainState.status === "success";
                const icon = finishedOk || done
                  ? <CheckCircle2 size={14} style={{ color: C.green }} />
                  : active
                    ? <Loader2 size={14} className="animate-spin" style={{ color: C.blue }} />
                    : trainState.status === "error" && active
                      ? <XCircle size={14} style={{ color: C.red }} />
                      : <Circle size={13} className="text-slate-300" />;
                return (
                  <div key={s.key} className="flex items-center gap-2 text-xs">
                    {icon}
                    <span className="font-semibold" style={{ color: active ? C.navy : "#475569" }}>{s.label}</span>
                    <span className="text-slate-400 font-mono truncate">{s.desc}</span>
                  </div>
                );
              })}
            </div>

            <button
              onClick={handleTrain}
              disabled={training}
              className="w-full flex items-center justify-center gap-2 rounded-md py-2.5 text-sm font-semibold text-white disabled:opacity-60"
              style={{ backgroundColor: training ? C.blueLight : C.red }}
            >
              {training ? <Loader2 size={15} className="animate-spin" /> : <PlayCircle size={15} />}
              {training ? "Training in progress..." : "Train Now (rerun full pipeline)"}
            </button>

            {trainState.status === "success" && (
              <div className="mt-3 flex items-center justify-between gap-2 rounded-md p-2.5 text-xs font-semibold"
                style={{ backgroundColor: "#EAF7F0", color: C.green }}>
                <span className="flex items-center gap-1.5"><CheckCircle2 size={14} /> Training complete - dashboard_data.json refreshed.</span>
                <button
                  onClick={() => window.location.reload()}
                  className="flex items-center gap-1 rounded px-2 py-1 text-white"
                  style={{ backgroundColor: C.green }}
                >
                  <RefreshCw size={12} /> Reload Dashboard
                </button>
              </div>
            )}
            {trainState.status === "error" && (
              <div className="mt-3 rounded-md p-2.5 text-xs font-semibold" style={{ backgroundColor: "#FDECEC", color: C.redDark }}>
                Training failed - see the log below for the Python traceback.
              </div>
            )}

            {trainState.log.length > 0 && (
              <div className="mt-4">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400 mb-1.5">
                  <Terminal size={12} /> Pipeline Log
                </div>
                <div
                  className="rounded-md p-2.5 text-[11px] font-mono overflow-y-auto whitespace-pre-wrap"
                  style={{ backgroundColor: C.navy800, color: "#B9C7E3", maxHeight: 220 }}
                >
                  {trainState.log.join("\n")}
                </div>
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}

// ==========================================================================
// NAVIGATION + SIDEBAR
// ==========================================================================
const NAV_ITEMS = [
  { key: "overview", label: "Overview", icon: LayoutDashboard },
  { key: "sensors", label: "Sensor Data", icon: Radio },
  { key: "predictions", label: "Predictions", icon: AlertTriangle },
  { key: "realtime", label: "Realtime Data & Retrain", icon: Cpu },
  { key: "schedule", label: "Maintenance Schedule", icon: Wrench },
  { key: "alarms", label: "Alarms", icon: Bell },
];

// Sub-tabs shown *within* a nav section, so related pages that used to be
// separate top-level menu items live together instead of forcing the user
// to hunt across the sidebar for things that answer the same question.
const SUB_TABS = {
  overview: [
    { key: "fleet", label: "Fleet Summary" },
    { key: "health", label: "Machine Health" },
  ],
  sensors: [
    { key: "live", label: "Live Monitoring" },
    { key: "history", label: "History & Trends" },
  ],
  predictions: [
    { key: "risk", label: "Risk Ranking" },
    { key: "failure", label: "Failure Mode" },
    { key: "rul", label: "Remaining Useful Life" },
  ],
};

function SubTabs({ section, tab, setTab }) {
  const tabs = SUB_TABS[section];
  if (!tabs) return null;
  return (
    <div className="flex gap-1 mb-5 border-b" style={{ borderColor: C.border }}>
      {tabs.map((t) => (
        <button
          key={t.key}
          onClick={() => setTab(t.key)}
          className="px-3.5 py-2 text-sm font-semibold -mb-px border-b-2 transition-colors"
          style={{
            borderColor: tab === t.key ? C.blue : "transparent",
            color: tab === t.key ? C.blue : "#64748B",
          }}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

// Standalone diagnostic - plays a tone directly on click, completely
// independent of the alarm/siren system, its own throwaway AudioContext.
// If this button (clicked directly, nothing else going on) still doesn't
// produce sound, the problem is NOT in the alarm code - it's the
// browser/tab/OS blocking or muting audio for this site, and no amount of
// app code can fix that; only the volume/mute/site-permission needs to be
// checked (see the on-screen result message for what to look at).
function SoundTestButton() {
  const [status, setStatus] = useState(null); // null | "ok" | "error" | "unsupported"

  const handleTest = () => {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) {
        setStatus("unsupported");
        return;
      }
      const ctx = new AudioCtx();
      ctx.resume().catch(() => {});
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(880, now);
      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.25, now + 0.02);
      gain.gain.linearRampToValueAtTime(0.001, now + 0.35);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.4);
      setStatus("ok");
      setTimeout(() => ctx.close().catch(() => {}), 1000);
    } catch {
      setStatus("error");
    }
  };

  return (
    <div>
      {/* <button
        onClick={handleTest}
        className="w-full flex items-center justify-center gap-1.5 text-[11px] font-semibold rounded-md py-1.5"
        style={{ backgroundColor: "rgba(255,255,255,0.08)", color: "#B9C7E3" }}
        title="Plays a short test tone directly, independent of the alarm system - use this to check if this browser/device can play any sound at all for this site"
      >
        🔈 Test Sound
      </button>
      {status === "ok" && (
        <div className="text-[10px] text-slate-400 mt-1 leading-snug">
          Tone was sent to the browser. If you didn't hear anything, this is <b>not an app bug</b> — check the tab's speaker icon isn't muted, the site's Sound permission (right-click the tab, or Edge padlock → Site permissions → Sound), and your system volume/output device.
        </div>
      )} */}
      {status === "error" && (
        <div className="text-[10px] text-slate-400 mt-1 leading-snug">
          Browser blocked/errored playing it — open DevTools (F12) → Console for the exact error.
        </div>
      )}
      {status === "unsupported" && (
        <div className="text-[10px] text-slate-400 mt-1 leading-snug">This browser has no Web Audio support.</div>
      )}
    </div>
  );
}

function Sidebar({
  section, setSection,
  allPlants, plants, setPlants,
  lineOptions, lines, setLines,
  machineOptions, machines, setMachines,
  statuses, setStatuses,
  dateStart, setDateStart, dateEnd, setDateEnd,
  activeAlarmCount = 0,
  underMaintenanceCount = 0,
  DATA,
}) {
  const toggle = (arr, setArr, v) => setArr(arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);
  return (
    <aside
      className="w-72 shrink-0 flex flex-col"
      style={{ background: `linear-gradient(180deg, ${C.navy} 0%, ${C.navy800} 100%)`, color: "#fff" }}
    >
      <div className="h-1" style={{ background: `linear-gradient(90deg, ${C.red} 0%, ${C.red} 50%, ${C.blueLight} 50%, ${C.blueLight} 100%)` }} />
      <div className="px-5 py-5 flex items-center gap-2.5 border-b" style={{ borderColor: "#1E3A63" }}>
        <div
          className="w-9 h-9 rounded-lg flex items-center justify-center font-bold shrink-0"
          style={{ background: `linear-gradient(135deg, ${C.blue}, ${C.red})`, boxShadow: "0 2px 8px rgba(24,84,180,0.45)" }}
        >
          <Settings size={17} color="#fff" />
        </div>
        <div className="min-w-0">
          <div className="font-semibold leading-tight truncate">Predictive Maintenance</div>
          <div className="text-[11px] text-slate-400">Induction Motor Fleet</div>
        </div>
      </div>

      <nav className="px-3 py-4 space-y-1">
        {NAV_ITEMS.map(({ key, label, icon: Icon }) => {
          const active = section === key;
          return (
            <button
              key={key}
              onClick={() => setSection(key)}
              className="relative w-full flex items-center gap-2.5 pl-3.5 pr-3 py-2 rounded-md text-sm text-left transition-colors"
              style={{
                backgroundColor: active ? "rgba(24,84,180,0.22)" : "transparent",
                color: active ? "#fff" : "#B9C7E3",
              }}
              onMouseEnter={(e) => { if (!active) e.currentTarget.style.backgroundColor = "rgba(255,255,255,0.05)"; }}
              onMouseLeave={(e) => { if (!active) e.currentTarget.style.backgroundColor = "transparent"; }}
            >
              {active && (
                <span
                  className="absolute left-0 top-1.5 bottom-1.5 w-1 rounded-full"
                  style={{ backgroundColor: C.blueLight }}
                />
              )}
              <Icon size={16} style={{ color: active ? C.blueLight : undefined }} />
              <span className="flex-1 truncate">{label}</span>
              {key === "alarms" && activeAlarmCount > 0 && (
                <span
                  className="text-[10px] font-bold rounded-full min-w-[18px] h-[18px] flex items-center justify-center px-1"
                  style={{ backgroundColor: active ? "#fff" : C.red, color: active ? C.red : "#fff" }}
                >
                  {activeAlarmCount}
                </span>
              )}
              {key === "alarms" && activeAlarmCount === 0 && underMaintenanceCount > 0 && (
                <span
                  title={`${underMaintenanceCount} machine(s) under maintenance`}
                  className="text-[10px] font-bold rounded-full min-w-[18px] h-[18px] flex items-center justify-center px-1"
                  style={{ backgroundColor: active ? "#fff" : C.amber, color: active ? C.amber : "#fff" }}
                >
                  {underMaintenanceCount}
                </span>
              )}
              {active && <ChevronRight size={14} />}
            </button>
          );
        })}
      </nav>

      <div className="px-4 py-3 border-t space-y-4 overflow-y-auto" style={{ borderColor: "#1E3A63" }}>
        <SoundTestButton />

        <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400 pt-2">
          <Search size={12} /> Filters
        </div>

        <div>
          <div className="text-[11px] text-slate-400 mb-1.5">Plant</div>
          <div className="flex flex-wrap gap-1.5">
            {allPlants.map((p) => (
              <Chip key={p} active={plants.includes(p)} onClick={() => toggle(plants, setPlants, p)}>
                {p}
              </Chip>
            ))}
          </div>
        </div>

        <div>
          <div className="text-[11px] text-slate-400 mb-1.5">Production Line</div>
          <div className="flex flex-wrap gap-1.5">
            {lineOptions.map((l) => (
              <Chip key={l} active={lines.includes(l)} onClick={() => toggle(lines, setLines, l)}>
                {l}
              </Chip>
            ))}
          </div>
        </div>

        <div>
          <div className="text-[11px] text-slate-400 mb-1.5">Machine Identifier ({machines.length} of {machineOptions.length})</div>
          <div className="flex flex-wrap gap-1 max-h-32 overflow-y-auto pr-1">
            {machineOptions.map((m) => (
              <Chip key={m} active={machines.includes(m)} onClick={() => toggle(machines, setMachines, m)}>
                {m}
              </Chip>
            ))}
          </div>
        </div>

        <div>
          <div className="text-[11px] text-slate-400 mb-1.5">Status</div>
          <div className="flex flex-wrap gap-1.5">
            {["Normal", "Warning", "Critical"].map((s) => (
              <Chip key={s} active={statuses.includes(s)} onClick={() => toggle(statuses, setStatuses, s)}>
                {s}
              </Chip>
            ))}
          </div>
        </div>

        <div>
          <div className="text-[11px] text-slate-400 mb-1.5">Date Range</div>
          <div className="flex flex-col gap-2">
            <div>
              <span className="text-[10px] text-slate-400 block mb-1">Start Date</span>
              <input
                type="date"
                value={dateStart}
                min={DATA?.meta?.minDate || ""}
                max={DATA?.meta?.maxDate || ""}
                onChange={(e) => setDateStart(e.target.value)}
                className="w-full text-xs font-mono rounded-md px-3 py-1.5 text-white border border-slate-700/60 focus:outline-none focus:border-blue-500 transition-colors cursor-pointer"
                style={{ backgroundColor: "rgba(255, 255, 255, 0.08)", colorScheme: "dark" }}
              />
            </div>
            <div>
              <span className="text-[10px] text-slate-400 block mb-1">End Date</span>
              <input
                type="date"
                value={dateEnd}
                min={DATA?.meta?.minDate || ""}
                max={DATA?.meta?.maxDate || ""}
                onChange={(e) => setDateEnd(e.target.value)}
                className="w-full text-xs font-mono rounded-md px-3 py-1.5 text-white border border-slate-700/60 focus:outline-none focus:border-blue-500 transition-colors cursor-pointer"
                style={{ backgroundColor: "rgba(255, 255, 255, 0.08)", colorScheme: "dark" }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="mt-auto px-4 py-3 border-t space-y-1.5" style={{ borderColor: "#1E3A63" }}>
        <div className="flex items-center gap-1.5 text-[11px]" style={{ color: "#DCE4F5" }}>
          <Calendar size={12} className="shrink-0" style={{ color: C.blueLight }} />
          <span className="text-slate-400">Data reference date:</span>
          <span className="font-semibold">{DATA?.meta?.referenceDate || "-"}</span>
        </div>
        <div className="flex items-center gap-1.5 text-[11px]" style={{ color: "#DCE4F5" }}>
          <Clock size={12} className="shrink-0" style={{ color: C.blueLight }} />
          <span className="text-slate-400">Exported:</span>
          <span className="font-semibold">{DATA?.meta?.generatedAt || "-"}</span>
        </div>
      </div>
    </aside>
  );
}

// ==========================================================================
// ATTENTION BANNER - one single, unified "what needs attention right now"
// banner, replacing what used to be three separate stacked banners
// (AlertsBanner, UrgentFailureAlert, AlarmBanner). Two tiers only:
//   1. Active Critical alarms (needs a photo to clear) - highest priority.
//   2. Near-Term Watch - machines trending toward the next status threshold
//      within a few hours, from the hour-scale trend estimate above (NOT
//      the day-scale RUL/riskRanking model - see estimateNearTermTrend).
// A single opt-in browser-notification toggle covers both tiers instead of
// asking twice.
// ==========================================================================
// In-app mute for the OS/browser push toasts. This is deliberately separate
// from the actual Notification permission: revoking permission means going
// through the browser's own site-settings UI (slow, easy to forget how to
// undo), whereas this is a one-click on/off right in the banner, remembered
// across reloads via localStorage. Muting does NOT touch the in-app siren
// or the AttentionBanner row itself - those still show the alarm - it only
// stops the `new Notification(...)` OS toast from firing.
const NOTIF_MUTE_KEY = "astra_notif_muted_v1";
function loadNotifMuted() {
  try {
    return window.localStorage.getItem(NOTIF_MUTE_KEY) === "1";
  } catch {
    return false;
  }
}

function AttentionBanner({ fleet, alarms, onAcknowledge, onOpenAlarms }) {
  const [expanded, setExpanded] = useState(true);
  const [notifPermission, setNotifPermission] = useState(
    typeof window !== "undefined" && "Notification" in window ? Notification.permission : "unsupported"
  );
  const [notifMuted, setNotifMuted] = useState(loadNotifMuted);
  // Last-notified timestamp per alarm episode, not a one-time "seen" set -
  // an unacknowledged Critical alarm keeps re-notifying every
  // NOTIF_REPEAT_MS until it's confirmed with a photo, instead of alerting
  // once and then going silent for however long the operator ignores it.
  const lastNotifiedRef = useRef(new Map());

  const activeAlarms = useMemo(() => alarms.filter((a) => !a.acknowledged), [alarms]);
  const watch = useMemo(() => getNearTermTrendRisks(fleet), [fleet]);
  const totalCount = activeAlarms.length + watch.length;

  useEffect(() => {
    if (notifPermission !== "granted" || notifMuted) return;
    const NOTIF_REPEAT_MS = 5 * 60 * 1000;

    const fireDue = () => {
      const now = Date.now();
      activeAlarms.forEach((m) => {
        const key = `alarm-${m.id}-${m.episodeKey}`;
        const last = lastNotifiedRef.current.get(key);
        if (last != null && now - last < NOTIF_REPEAT_MS) return;
        lastNotifiedRef.current.set(key, now);
        try {
          new Notification(`Critical: ${m.id}`, {
            body: `Health ${m.health.toFixed(1)}% · ${m.failureMode || "Anomaly detected"} · photo required to clear`,
            tag: key,
            renotify: true,
          });
        } catch {
          /* fail silently - the banner already carries the same info */
        }
      });
      // drop entries for episodes that are no longer active (acknowledged/cleared)
      const activeKeys = new Set(activeAlarms.map((m) => `alarm-${m.id}-${m.episodeKey}`));
      for (const key of lastNotifiedRef.current.keys()) {
        if (!activeKeys.has(key)) lastNotifiedRef.current.delete(key);
      }
    };

    fireDue();
    const id = setInterval(fireDue, 30 * 1000);
    return () => clearInterval(id);
  }, [activeAlarms, notifPermission, notifMuted]);

  const requestNotifications = () => {
    if (typeof window === "undefined" || !("Notification" in window)) return;
    Notification.requestPermission().then((perm) => setNotifPermission(perm));
  };

  const toggleMute = () => {
    setNotifMuted((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem(NOTIF_MUTE_KEY, next ? "1" : "0");
      } catch {
        /* localStorage unavailable - mute just won't persist across reloads */
      }
      return next;
    });
  };

  if (totalCount === 0) return null;

  return (
    <div className="rounded-lg border mb-4 overflow-hidden" style={{ borderColor: C.red }}>
      <button
        onClick={() => setExpanded((v) => !v)}
        className="w-full flex items-center gap-3 px-4 py-2.5 text-left"
        style={{ backgroundColor: "#FCEBEA" }}
      >
        <BellRing size={18} style={{ color: C.red }} className="shrink-0" />
        <span className="text-sm font-semibold" style={{ color: C.red }}>
          {activeAlarms.length > 0 && `${activeAlarms.length} active critical alarm${activeAlarms.length > 1 ? "s" : ""}`}
          {activeAlarms.length > 0 && watch.length > 0 && " · "}
          {watch.length > 0 && `${watch.length} machine${watch.length > 1 ? "s" : ""} trending toward a warning in the next few hours`}
        </span>
        <span className="ml-auto flex items-center gap-3 shrink-0">
          {notifPermission !== "granted" && notifPermission !== "unsupported" && (
            <span
              onClick={(e) => { e.stopPropagation(); requestNotifications(); }}
              className="text-xs font-semibold px-2 py-1 rounded-md flex items-center gap-1"
              style={{ color: C.blue, backgroundColor: "#fff", border: `1px solid ${C.border}` }}
            >
              <BellOff size={12} /> Enable push alerts
            </span>
          )}
          {notifPermission === "granted" && (
            <span
              onClick={(e) => { e.stopPropagation(); toggleMute(); }}
              className="text-xs font-semibold px-2 py-1 rounded-md flex items-center gap-1"
              style={
                notifMuted
                  ? { color: "#fff", backgroundColor: C.navy, border: `1px solid ${C.navy}` }
                  : { color: C.blue, backgroundColor: "#fff", border: `1px solid ${C.border}` }
              }
              title={notifMuted ? "OS notification popups are muted - click to turn back on" : "Mute the repeating OS notification popup (the in-app alarm banner and siren keep working either way)"}
            >
              {notifMuted ? <><BellOff size={12} /> Push alerts muted</> : <><Bell size={12} /> Mute push alerts</>}
            </span>
          )}
          <ChevronRight size={14} style={{ color: C.red, transform: expanded ? "rotate(90deg)" : "none", transition: "transform 0.15s" }} />
        </span>
      </button>
      {expanded && (
        <div className="divide-y" style={{ borderColor: C.border, backgroundColor: "#fff" }}>
          {activeAlarms.map((a) => (
            <div key={`alarm-${a.id}`} className="flex items-center gap-3 px-4 py-2.5">
              <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded shrink-0" style={{ backgroundColor: C.red, color: "#fff" }}>
                Critical
              </span>
              <span className="font-mono text-xs font-semibold w-24 shrink-0" style={{ color: C.navy }}>{a.id}</span>
              <span className="text-xs text-slate-500 flex-1">{a.plant} / {a.line} · Health {a.health.toFixed(1)}%</span>
              <button
                onClick={() => onAcknowledge(a)}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-semibold text-white shrink-0"
                style={{ backgroundColor: C.navy }}
              >
                <Camera size={12} /> Acknowledge
              </button>
            </div>
          ))}
          {watch.map((w) => (
            <div key={`watch-${w.machineId}`} className="flex items-center gap-3 px-4 py-2.5">
              <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded shrink-0" style={{ backgroundColor: C.amber, color: "#fff" }}>
                Watch
              </span>
              <span className="font-mono text-xs font-semibold w-24 shrink-0" style={{ color: C.navy }}>{w.machineId}</span>
              <span className="text-xs text-slate-500 flex-1">
                Trending {w.currentStatus} → {w.nextStatus} in {formatHoursETA(w.hoursToNext)} at the current rate
              </span>
            </div>
          ))}
          {activeAlarms.length > 0 && (
            <div className="px-4 py-2 text-right">
              <span onClick={onOpenAlarms} className="text-xs font-semibold underline cursor-pointer" style={{ color: C.red }}>
                View full Alarms log
              </span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}


// ==========================================================================
// MAIN APP
// ==========================================================================
export default function PredictiveMaintenanceDashboard({ onLogout }) {
  const allMachines = DATA.fleet.map((f) => f.id);
  const allPlants = [...new Set(DATA.fleet.map((f) => f.plant))];
  const allLinesGlobal = [...new Set(DATA.fleet.map((f) => f.line))];

  const [section, setSection] = useState("overview");
  const [tab, setTab] = useState({ overview: "fleet", sensors: "live", predictions: "risk" });
  const setCurrentTab = (t) => setTab((prev) => ({ ...prev, [section]: t }));
  const currentTab = tab[section];
  const [plants, setPlants] = useState(allPlants);
  const [lines, setLines] = useState(allLinesGlobal);
  const [machines, setMachines] = useState(allMachines);
  const [statuses, setStatuses] = useState(["Normal", "Warning", "Critical"]);
  const [dateStart, setDateStart] = useState(DATA.meta.minDate);
  const [dateEnd, setDateEnd] = useState(DATA.meta.maxDate);

  const { alarms, activeCount, acknowledge } = useAlarms(DATA.fleet);
  const underMaintenanceCount = useMemo(
    () => alarms.filter((a) => a.acknowledged && a.ack.resolution === "Under Maintenance").length,
    [alarms]
  );
  const [ackTarget, setAckTarget] = useState(null); // machine currently being acknowledged in the modal
  const [ackForced, setAckForced] = useState(false); // true = auto-popped, cannot be dismissed without confirming
  const seenAlarmEpisodesRef = useRef(new Set());

  // Auto-interrupt: the moment a machine is Critical and unacknowledged -
  // whether it just went Critical, or it was already Critical and the page
  // was refreshed/the operator logged back in - pop the near-fullscreen,
  // non-dismissable alarm screen automatically instead of waiting for the
  // engineer to notice the banner. seenAlarmEpisodesRef only prevents
  // re-popping an episode that's already the one on screen; it resets on
  // every mount (refresh/re-login), so an unresolved alarm reliably forces
  // the popup again every time.
  useEffect(() => {
    const unseen = alarms.filter((a) => !a.acknowledged && !seenAlarmEpisodesRef.current.has(a.episodeKey));
    if (unseen.length) {
      unseen.forEach((a) => seenAlarmEpisodesRef.current.add(a.episodeKey));
      setAckTarget((current) => current || unseen[0]);
      setAckForced(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alarms]);

  const lineOptions = useMemo(() => [...new Set(DATA.fleet.filter((f) => plants.includes(f.plant)).map((f) => f.line))], [plants]);
  const machineOptions = useMemo(
    () => [...new Set(DATA.fleet.filter((f) => plants.includes(f.plant) && lines.includes(f.line)).map((f) => f.id))],
    [plants, lines]
  );

  useEffect(() => setLines((l) => l.filter((x) => lineOptions.includes(x))), [lineOptions]);
  useEffect(() => setMachines((m) => m.filter((x) => machineOptions.includes(x))), [machineOptions]);

  const filteredFleet = useMemo(
    () => DATA.fleet.filter((f) => plants.includes(f.plant) && lines.includes(f.line) && machines.includes(f.id) && statuses.includes(f.status)),
    [plants, lines, machines, statuses]
  );
  const filteredIds = filteredFleet.map((f) => f.id);
  const filteredRisk = useMemo(() => DATA.riskRanking.filter((r) => filteredIds.includes(r.id)), [filteredIds]);
  const filteredSchedule = useMemo(() => DATA.maintenanceSchedule.filter((r) => filteredIds.includes(r.id)), [filteredIds]);

  const navMeta = NAV_ITEMS.find((n) => n.key === section);

  return (
    <div className="flex min-h-screen w-full" style={{ backgroundColor: C.surface, fontFamily: "Poppins, ui-sans-serif, system-ui" }}>
      <Sidebar
        section={section}
        setSection={setSection}
        allPlants={allPlants}
        plants={plants}
        setPlants={setPlants}
        lineOptions={lineOptions}
        lines={lines}
        setLines={setLines}
        machineOptions={machineOptions}
        machines={machines}
        setMachines={setMachines}
        statuses={statuses}
        setStatuses={setStatuses}
        dateStart={dateStart}
        setDateStart={setDateStart}
        dateEnd={dateEnd}
        setDateEnd={setDateEnd}
        activeAlarmCount={activeCount}
        underMaintenanceCount={underMaintenanceCount}
      />
      <main className="flex-1 p-6 overflow-y-auto">
        <div className="flex items-center justify-between gap-3 mb-1 flex-wrap">
          <div className="flex items-center gap-2.5">
            <span
              className="w-9 h-9 rounded-lg flex items-center justify-center shrink-0"
              style={{ backgroundColor: C.blue + "14", color: C.blue }}
            >
              <navMeta.icon size={18} />
            </span>
            <h1 className="text-xl font-bold" style={{ color: C.navy }}>
              {navMeta.label}
            </h1>
          </div>
          <div className="flex items-center gap-2">
            <span
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold border"
              style={{ color: C.navy, backgroundColor: "#fff", borderColor: C.border }}
              title="When the data behind this dashboard was generated"
            >
              <Clock size={12} style={{ color: C.blue }} />
              {DATA.meta.generatedAt}
            </span>
            <span
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold border"
              style={{ color: C.green, backgroundColor: C.green + "12", borderColor: C.green + "33" }}
            >
              <span className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: C.green }} />
              Live model output
            </span>
            {onLogout && (
              <button
                onClick={onLogout}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-semibold border"
                style={{ color: C.red, backgroundColor: "#fff", borderColor: C.border, transition: TRANSITION }}
                onMouseEnter={(e) => (e.currentTarget.style.backgroundColor = C.red + "10")}
                onMouseLeave={(e) => (e.currentTarget.style.backgroundColor = "#fff")}
                title="Sign out"
              >
                <LogOut size={12} />
                Sign out
              </button>
            )}
          </div>
        </div>
        <p className="text-xs text-slate-400 mb-5">
          Induction Motor Fleet, real trained-model output on real sensor history · {filteredFleet.length} of {allMachines.length} machines in view
        </p>

        <AttentionBanner
          fleet={filteredFleet}
          alarms={alarms}
          onAcknowledge={(a) => { setAckTarget(a); setAckForced(false); }}
          onOpenAlarms={() => setSection("alarms")}
        />

        <SubTabs section={section} tab={currentTab} setTab={setCurrentTab} />

        <div key={section + currentTab} className="dash-fade-in">
          {section === "overview" && currentTab === "fleet" && <ExecutiveOverview fleet={filteredFleet} />}
          {section === "overview" && currentTab === "health" && <MachineHealthOverview fleet={filteredFleet} dateStart={dateStart} dateEnd={dateEnd} />}
          {section === "sensors" && currentTab === "live" && <SensorReplay machineOptions={filteredIds.length ? filteredIds : allMachines} />}
          {section === "sensors" && currentTab === "history" && <HistoricalAnalytics fleet={filteredFleet} machineIds={filteredIds} dateStart={dateStart} dateEnd={dateEnd} />}
          {section === "realtime" && <RealtimeIngest />}
          {section === "predictions" && currentTab === "risk" && <RiskRanking rows={filteredRisk} />}
          {section === "predictions" && currentTab === "failure" && <FailurePrediction fleet={filteredFleet} machineIds={filteredIds} dateStart={dateStart} dateEnd={dateEnd} />}
          {section === "predictions" && currentTab === "rul" && <RULPage fleet={filteredFleet} />}
          {section === "schedule" && <MaintenanceSchedule rows={filteredSchedule} />}
          {section === "alarms" && (
            <AlarmsPage alarms={alarms} fleet={DATA.fleet} onAcknowledge={(a) => { setAckTarget(a); setAckForced(false); }} />
          )}
        </div>
      </main>

      <AlarmSiren activeCount={activeCount} />

      {ackTarget && (
        <AckModal
          alarm={ackTarget}
          forced={ackForced}
          onClose={() => setAckTarget(null)}
          onConfirm={(payload) => {
            acknowledge(ackTarget.id, ackTarget.episodeKey, payload);
            setAckTarget(null);
          }}
        />
      )}
    </div>
  );
}