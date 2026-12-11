// ==========================================================================
// THEME - Astra Otoparts identity: corporate blue and red on a clean white
// surface. Shared by the Login page and the Dashboard so both always use
// the exact same palette. Values are unchanged from the original dashboard
// file - this module only centralizes them so they aren't duplicated.
// ==========================================================================
export const C = {
  navy: "#0B2E6B",       // primary brand blue, used for sidebar and headings
  navy700: "#123B85",
  navy600: "#1B4B9E",
  navy800: "#071F4D",
  surface: "#F4F6FB",
  border: "#E2E6F0",
  blue: "#1854B4",       // primary interactive blue
  blueLight: "#5C8CE0",
  green: "#1E9E64",
  amber: "#D69E19",
  red: "#D8232A",        // Astra Otoparts brand red, used for critical status and alerts
  redDark: "#A81820",
};

export const SERIES_PALETTE = ["#1854B4", "#D8232A", "#1E9E64", "#D69E19", "#5C8CE0", "#7A5AF8", "#0EA5B7", "#64748B"];

// Shared visual tokens - purely cosmetic (shadows/transitions), used by the
// small reusable components so cards/KPIs/sidebar/login share one modern look.
export const SHADOW_SM = "0 1px 2px rgba(11,31,58,0.05), 0 1px 3px rgba(11,31,58,0.06)";
export const SHADOW_MD = "0 4px 14px rgba(11,31,58,0.10)";
export const TRANSITION = "all 0.18s ease";
