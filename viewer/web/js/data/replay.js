// Replay: list the run folders served by nginx under /runs/ and load one into an Episode.

import { Episode, TABLES } from "./store.js";

async function listDir(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (!r.ok) return [];
  return (await r.json()).filter(e => e.type === "directory");
}

/** Run folders, newest first: [{name, mtime, live}] ("live/<dir>" for live episodes). */
export async function listRuns() {
  const top = await listDir("/runs/");
  const out = top.filter(e => e.name !== "live" && e.name !== "reference").map(e => ({ name: e.name, mtime: Date.parse(e.mtime), live: false }));
  if (top.some(e => e.name === "live")) {
    for (const e of await listDir("/runs/live/")) out.push({ name: `live/${e.name}`, mtime: Date.parse(e.mtime), live: true });
  }
  return out.sort((a, b) => b.mtime - a.mtime);
}

function parseJsonl(text) {
  const rows = [];
  for (const line of text.split("\n")) if (line.trim()) rows.push(JSON.parse(line));
  return rows;
}

/** Load the log folder `name` (relative to /runs/). Tables missing in older schemas are skipped. */
export async function loadRun(name) {
  const base = `/runs/${name}/`;
  const metaRes = await fetch(base + "meta.json", { cache: "no-store" });
  if (!metaRes.ok) throw new Error(`cannot read ${base}meta.json (${metaRes.status})`);
  const ep = new Episode(await metaRes.json(), "replay", name);
  const texts = await Promise.all(TABLES.map(t => fetch(`${base}${t}.jsonl`, { cache: "no-store" }).then(r => (r.ok ? r.text() : ""))));
  TABLES.forEach((t, i) => { for (const row of parseJsonl(texts[i])) ep.append(t, row); });
  const sum = await fetch(base + "summary.json", { cache: "no-store" });
  if (sum.ok) ep.summary = await sum.json();
  return ep;
}
