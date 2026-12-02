// Colours shared by canvas layers. UI chrome uses the 4-colour base of the theme; data hues are
// reserved for satellites (categorical palette validated on the #1F0318 surface: lightness band,
// chroma, adjacent CVD ΔE >= 8.4, normal-vision ΔE >= 19.3, contrast >= 3:1). Satellites are always
// direct-labelled, so identity never relies on colour alone. Targets and stations use text inks.

export const BASE = { bg: "#1F0318", accent: "#F2AF29", line: "#DD5013", text: "#FFFCF9" };
export const INK = { primary: "#FFFCF9", secondary: "#d9cfc9", muted: "#9c8b8f", faint: "rgba(255,252,249,0.14)" };
export const SEA = "#25101f";
export const LAND = "#3a2430";
export const SAT_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"];
export const MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace';

/** Colour of satellite k: fixed order, never cycled (a 9th satellite reuses grey + its label). */
export const satColor = k => (k < SAT_COLORS.length ? SAT_COLORS[k] : INK.secondary);

export function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

/** Status colours (reserved, always shown with an icon and a text label). */
export const STATUS = { good: "#0ca30c", critical: "#d03b3b", warning: "#fab219" };
