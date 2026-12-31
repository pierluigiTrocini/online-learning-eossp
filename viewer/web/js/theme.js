// Colours shared by canvas layers. UI chrome uses the 4-colour base of the theme; data hues are
// reserved for satellites (13 categorical hues validated on the #1F0318 surface: lightness band,
// chroma, adjacent CVD ΔE >= 11, normal-vision ΔE >= 20, contrast >= 3:1; pairs that are not
// adjacent can look alike, down to ΔE 9 and less with CVD). Satellites are always direct-labelled and
// the selected one stands out, so identity never relies on colour alone. A target takes the light
// tint of its satellite; free targets and stations use text inks.

export const BASE = { bg: "#1F0318", accent: "#F2AF29", line: "#DD5013", text: "#FFFCF9" };
export const INK = { primary: "#FFFCF9", secondary: "#d9cfc9", muted: "#9c8b8f", faint: "rgba(255,252,249,0.14)" };
export const SEA = "#25101f";
export const LAND = "#3a2430";
export const SAT_COLORS = ["#fd6358", "#b779fb", "#0285a2", "#5ab72f", "#b45c05", "#b341a9", "#34a2fe", "#058d66", "#c89306", "#f5609a", "#5e65e4", "#09b3b1", "#7c7d02"];
export const MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace';

/** Colour of satellite k: fixed order, never cycled (a 14th satellite reuses grey + its label). */
export const satColor = k => (k < SAT_COLORS.length ? SAT_COLORS[k] : INK.secondary);

const TINT_WHITE = 0.45;   // share of white in the tint of a satellite
/** Light tint of satellite k, for the targets assigned to it: same hue as its marker, lighter. */
export const satTint = k => `#${channels(satColor(k)).map(v => Math.round(v + (255 - v) * TINT_WHITE).toString(16).padStart(2, "0")).join("")}`;

export function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

/** Series about the learning (each pair validated on the panel for CVD and contrast >= 3:1); never told apart by colour alone. */
export const SERIES = { estimate: "#3987e5", bonus: "#c98500", perRound: "#c98500", trajectory: "#3987e5" };

/** Clear-sky probability θ: one hue, darker = cloudier (ramp validated on SEA: monotone, contrast >= 2.5:1). */
const THETA = ["#1757ac", "#257de0", "#519ced", "#84b9f3", "#cce3fd"];
/** Error of the estimate: blue = too low, grey = right, red = too high (poles: CVD ΔE 19). Full colour from ±50 points. */
const ERROR = ["#3987e5", "#4c4450", "#e66767"];

const channels = hex => { const n = parseInt(hex.slice(1), 16); return [n >> 16, (n >> 8) & 255, n & 255]; };
function ramp(stops, x) {
  const u = Math.max(0, Math.min(1, x)) * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(u));
  const a = channels(stops[i]), b = channels(stops[i + 1]);
  return a.map((v, k) => Math.round(v + (b[k] - v) * (u - i)));
}
export const thetaColor = x => ramp(THETA, x);
export const errorColor = e => ramp(ERROR, 0.5 + e);
export const THETA_CSS = `linear-gradient(90deg, ${THETA.join(", ")})`;
export const ERROR_CSS = `linear-gradient(90deg, ${ERROR.join(", ")})`;
/** Text colour that reads on a filled cell. */
export const inkOn = ([r, g, b]) => (0.299 * r + 0.587 * g + 0.114 * b > 140 ? BASE.bg : INK.primary);

/** Status colours (reserved, always shown with an icon and a text label). */
export const STATUS = { good: "#0ca30c", critical: "#d03b3b", warning: "#fab219" };
