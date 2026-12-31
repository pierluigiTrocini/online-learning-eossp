// Live client: SSE stream and controls of the live server (eosol.live.server), proxied by nginx
// under /live/. Events: status, meta (new episode), rows (one simulator step), end.

import { Episode } from "./store.js";

const BASE = "/live";

async function json(path, init) {
  const r = await fetch(BASE + path, { cache: "no-store", ...init });
  let body = null; try { body = await r.json(); } catch { body = null; }
  return { ok: r.ok, status: r.status, body };
}

/** True when the live server answers within `ms`. */
export async function liveAvailable(ms = 2500) {
  const ac = new AbortController(), to = setTimeout(() => ac.abort(), ms);
  try { return (await fetch(BASE + "/status", { cache: "no-store", signal: ac.signal })).ok; }
  catch { return false; }
  finally { clearTimeout(to); }
}

export class LiveClient {
  /** @param {{onEpisode(ep), onRows(ep), onStatus(st), onEnd(ep), onError(msg)}} h */
  constructor(h) { this.h = h; this.es = null; this.ep = null; this.episodeId = null; this.status = null; }

  connect() {
    this.close();
    const es = this.es = new EventSource(BASE + "/stream");
    es.addEventListener("status", e => { this.status = JSON.parse(e.data); this.h.onStatus(this.status); });
    es.addEventListener("meta", e => {
      const d = JSON.parse(e.data);
      this.episodeId = d.episode_id;
      this.ep = new Episode(d.meta, "live", `live (episode ${d.episode_id})`);
      this.h.onEpisode(this.ep);
    });
    es.addEventListener("rows", e => {
      const d = JSON.parse(e.data);
      if (!this.ep || d.episode_id !== this.episodeId) return;
      this.ep.appendRows(d.rows); this.h.onRows(this.ep);
    });
    es.addEventListener("end", e => {
      const d = JSON.parse(e.data);
      if (!this.ep || d.episode_id !== this.episodeId) return;
      this.ep.summary = d.summary; this.h.onEnd(this.ep);
    });
    es.onerror = () => this.h.onError("connection to the live server lost, retrying…");
    es.onopen = () => this.h.onError("");
  }

  close() { if (this.es) this.es.close(); this.es = null; }

  control(msg) { return json("/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(msg) }); }
  scenario(body) { return json("/scenario", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  config() { return json("/config"); }
  scenarios() { return json("/scenarios"); }
  learners() { return json("/learners"); }
  states() { return json("/states"); }
}
