// Live scenario editor: preset loader, restart with seed, policy and initial state, JSON config with real-time syntax
// check and an explicit "Apply" (the simulation is never restarted while typing). Server-side
// validation errors (pydantic) are listed under the editor; on error the running episode is untouched.

import { PolicyForm } from "./policyform.js";

export class ScenarioEditor {
  constructor(dlg, live, onInfo) {
    this.dlg = dlg; this.live = live; this.onInfo = onInfo; this.applied = "";
    this.q = s => dlg.querySelector(s);
    this.who = new PolicyForm(this.q("#sd-who"));
    this.q("#sd-json").addEventListener("input", () => this.check());
    this.q("#sd-apply").addEventListener("click", () => this.apply());
    this.q("#sd-load").addEventListener("click", () => this.loadPreset());
    this.q("#sd-restart").addEventListener("click", () => this.restart());
  }

  async open() {
    this.errors([]);
    const [cfg, names, learners, states] = await Promise.all([this.live.config(), this.live.scenarios(), this.live.learners(), this.live.states()]);
    if (!cfg.ok) { this.errors(["live server not reachable"]); }
    const text = cfg.ok ? JSON.stringify(cfg.body, null, 2) : "";
    this.q("#sd-json").value = text; this.applied = text;
    this.q("#sd-preset").replaceChildren(...(names.ok ? names.body : []).map(n => new Option(n, n)));
    if (cfg.ok) { this.q("#sd-preset").value = cfg.body.name; this.q("#sd-seed").value = cfg.body.seed; }
    this.who.set(learners.ok ? learners.body : [], states.ok ? states.body : [], this.live.status);
    this.check();
    this.dlg.showModal();
  }

  /** Real-time JSON syntax check; "Apply" only for valid JSON that differs from what is running. */
  check() {
    const text = this.q("#sd-json").value, msg = this.q("#sd-syntax");
    try {
      JSON.parse(text);
      const changed = text.trim() !== this.applied.trim();
      msg.textContent = changed ? "valid JSON · not applied yet" : "valid JSON · same as the running scenario";
      msg.dataset.kind = "ok"; this.q("#sd-apply").disabled = !changed;
      return true;
    } catch (e) {
      msg.textContent = `JSON syntax error: ${e.message}`; msg.dataset.kind = "bad"; this.q("#sd-apply").disabled = true;
      return false;
    }
  }

  errors(list) {
    const box = this.q("#sd-errors");
    box.replaceChildren(...list.map(t => { const li = document.createElement("li"); li.textContent = t; return li; }));
    box.hidden = !list.length;
  }

  async _post(body, what) {
    this.errors([]);
    const r = await this.live.scenario(body);
    if (!r.ok) { this.errors((r.body && r.body.errors) || [`${what} failed (${r.status})`]); return false; }
    this.onInfo(`${what}: ${r.body.scenario}, seed ${r.body.seed}, ${r.body.satellites} satellites — episode restarted`);
    this.dlg.close(); return true;
  }

  /** Policy and initial state of the form, or null after showing what is wrong with them. */
  policy() { try { return this.who.value(); } catch (e) { this.errors([e.message]); return null; } }

  apply() {
    if (!this.check()) return;
    const who = this.policy(); if (who) this._post({ config: JSON.parse(this.q("#sd-json").value), ...who }, "Applied");
  }

  loadPreset() { const who = this.policy(); if (who) this._post({ name: this.q("#sd-preset").value, ...who }, "Loaded preset"); }

  async restart() {
    this.errors([]);
    const seed = Number(this.q("#sd-seed").value);
    if (!Number.isInteger(seed) || seed < 0) { this.errors(["seed must be a non-negative integer"]); return; }
    const who = this.policy(); if (!who) return;
    const r = await this.live.control({ action: "restart", seed, ...who });
    if (!r.ok) { this.errors((r.body && r.body.errors) || [(r.body && r.body.error) || "restart failed"]); return; }
    this.onInfo(`Restarted with seed ${seed}, policy ${who.policy.label ?? who.policy}${who.load_state ? `, starting from ${who.load_state}` : ""}`); this.dlg.close();
  }
}
