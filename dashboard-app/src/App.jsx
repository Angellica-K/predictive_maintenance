import { useState } from "react";
import PredictiveMaintenanceDashboard from "./PredictiveMaintenanceDashboard.jsx";
import LoginPage from "./LoginPage.jsx";

// Storage keys for the client-side login gate (see LoginPage.jsx for why
// this is local-only, no backend). Session storage is used by default so a
// closed tab requires signing in again; local storage is used only when the
// user ticks "Keep me signed in".
const SESSION_KEY = "astra_pm_authed";
const LOCAL_KEY = "astra_pm_authed_remember";

function readInitialAuth() {
  try {
    return sessionStorage.getItem(SESSION_KEY) === "1" || localStorage.getItem(LOCAL_KEY) === "1";
  } catch {
    return false; // storage can throw in some privacy modes - fail safe to logged-out
  }
}

function App() {
  const [authed, setAuthed] = useState(readInitialAuth);

  function handleLogin(remember) {
    try {
      if (remember) localStorage.setItem(LOCAL_KEY, "1");
      sessionStorage.setItem(SESSION_KEY, "1");
    } catch {
      // ignore storage errors - user stays logged in for this render regardless
    }
    setAuthed(true);
  }

  function handleLogout() {
    try {
      sessionStorage.removeItem(SESSION_KEY);
      localStorage.removeItem(LOCAL_KEY);
    } catch {
      // ignore storage errors
    }
    setAuthed(false);
  }

  if (!authed) {
    return <LoginPage onLogin={handleLogin} />;
  }
  return <PredictiveMaintenanceDashboard onLogout={handleLogout} />;
}

export default App;
