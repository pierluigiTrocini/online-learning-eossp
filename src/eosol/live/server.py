"""Live server: runs episodes and streams them to the web viewer over Server-Sent Events.

Standard library only. Endpoints:

    GET  /stream     SSE: ``status``, ``meta``, ``rows`` (one per simulator step), ``end``.
                     A new subscriber first receives a snapshot of the current episode.
    GET  /status     current state (JSON)
    GET  /config     scenario in use (JSON)
    GET  /scenarios  names of configs/scenarios/*.yaml
    GET  /learners   descriptions of the learners of --learners-from
    GET  /states     initial states: the files of runs/states/ (run_episode.py --save-state)
    POST /control    {"action": "pause" | "resume"}
                     {"action": "speed", "speed": <sim seconds per real second> | "max"}
                     {"action": "restart", "seed"?: int, "policy"?: <policy>, "load_state"?: <name>}
    POST /scenario   {"name": "<scenario>"} or {"config": {...}}, optional "policy" and
                     "load_state";
                     400 with the validation errors (the running episode is untouched).

A <policy> is "greedy", "random", "known_theta" (π*) or the description of a learner, such as
{"kind": "ucb", "label": "ucb_window", "window": 40, "xi": 0.1}. Without it the current one stays.
"load_state" is a name of /states; without it the learner starts from nothing.

Usage:
    uv run python -m eosol.live.server --config configs/scenarios/walker_4sat.yaml --speed 60
"""

from __future__ import annotations

import argparse
import json
import queue
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from eosol.config import ScenarioConfig, load_config
from eosol.config.models import LearnerSpec
from eosol.live.hub import LiveHub
from eosol.online.config import load_online_config
from eosol.policies.plans import PolicySpec, parse_policy, policy_label

SCENARIOS_DIR = Path(__file__).resolve().parents[3] / "configs" / "scenarios"
MAX_BODY = 1_000_000  # [bytes]
KEEPALIVE_S = 15.0


def validation_errors(e: ValidationError) -> list[str]:
    """Pydantic errors as ``"field.path: message"`` lines."""
    return [f"{'.'.join(str(p) for p in err['loc']) or '(root)'}: {err['msg']}" for err in e.errors()]


def scenario_names(directory: Path = SCENARIOS_DIR) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.yaml"))


def parse_scenario_request(msg: Any, directory: Path = SCENARIOS_DIR) -> tuple[ScenarioConfig, PolicySpec | None, str | None]:
    """Validate a POST /scenario body. Raises ValueError (with a list of errors in args[1])."""
    if not isinstance(msg, dict):
        raise ValueError("invalid scenario", ["body must be a JSON object with 'name' or 'config'"])
    unknown = sorted(set(msg) - {"name", "config", "policy", "load_state"})
    if unknown:
        raise ValueError("invalid scenario", [f"unknown key: {k}" for k in unknown])
    if ("name" in msg) == ("config" in msg):
        raise ValueError("invalid scenario", ["give exactly one of 'name' or 'config'"])
    try:
        policy = None if msg.get("policy") is None else parse_policy(msg["policy"])
    except ValidationError as e:
        raise ValueError("invalid policy", validation_errors(e)) from None
    except ValueError as e:
        raise ValueError("invalid policy", [str(e)]) from None
    try:
        if "name" in msg:
            if msg["name"] not in scenario_names(directory):
                raise ValueError("invalid scenario", [f"unknown scenario {msg['name']!r}; known: {scenario_names(directory)}"])
            return load_config(directory / f"{msg['name']}.yaml"), policy, msg.get("load_state")
        return ScenarioConfig.model_validate(msg["config"]), policy, msg.get("load_state")
    except ValidationError as e:
        raise ValueError("invalid scenario", validation_errors(e)) from None
    except yaml.YAMLError as e:
        raise ValueError("invalid scenario", [f"YAML error: {e}"]) from None


def make_handler(hub: LiveHub, scenarios_dir: Path = SCENARIOS_DIR, learners: Sequence[LearnerSpec] = ()) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/status":
                return self._send(200, hub.status())
            if path == "/config":
                with hub.cond:
                    return self._send(200, hub.cfg.model_dump(mode="json"))
            if path == "/scenarios":
                return self._send(200, scenario_names(scenarios_dir))
            if path == "/learners":
                return self._send(200, [x.model_dump(mode="json") for x in learners])
            if path == "/states":
                return self._send(200, hub.states())
            if path != "/stream":
                return self._send(404, {"error": "not found"})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")  # nginx: do not buffer SSE
            self.end_headers()
            q = hub.subscribe()
            try:
                while True:
                    try:
                        text = q.get(timeout=KEEPALIVE_S)
                    except queue.Empty:
                        text = ": keepalive\n\n"
                    if text == "":  # server shutting down
                        break
                    self.wfile.write(text.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(q)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/control", "/scenario"):
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", 0) or 0)
            if n > MAX_BODY:
                return self._send(413, {"error": "body too large (max 1 MB)"})
            try:
                msg = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError as e:
                return self._send(400, {"error": f"invalid JSON: {e}"})
            try:
                if path == "/control":
                    if not isinstance(msg, dict):
                        raise ValueError("body must be a JSON object")
                    return self._send(200, hub.control(msg))
                return self._send(200, hub.load_scenario(*parse_scenario_request(msg, scenarios_dir)))
            except ValidationError as e:  # before ValueError, its base class
                return self._send(400, {"error": "invalid policy", "errors": validation_errors(e)})
            except ValueError as e:
                errors = e.args[1] if len(e.args) > 1 else [str(e)]
                return self._send(400, {"error": e.args[0] if len(e.args) > 1 else str(e), "errors": errors})

    return Handler


def make_server(hub: LiveHub, host: str = "0.0.0.0", port: int = 8081, scenarios_dir: Path = SCENARIOS_DIR, learners: Sequence[LearnerSpec] = ()) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(hub, scenarios_dir, learners))
    server.daemon_threads = True
    return server


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=None)
    who = ap.add_mutually_exclusive_group()
    who.add_argument("--policy", choices=["greedy", "random", "known_theta"], default="greedy")
    who.add_argument("--learner", default=None, help="label of a learner of --learners-from")
    ap.add_argument("--learners-from", type=Path, default=Path("configs/online/wide_stationary.yaml"), help="abstract experiment that describes the learners")
    ap.add_argument("--speed", default="60", help="simulated seconds per real second, or 'max'")
    ap.add_argument("--paused", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--runs", type=Path, default=Path("runs"), help="root folder of the logs (live/ goes inside)")
    a = ap.parse_args()
    cfg = load_config(a.config, seed=a.seed)
    speed = None if a.speed == "max" else float(a.speed)
    source = load_online_config(a.learners_from)
    policy = a.policy if a.learner is None else source.learner(a.learner)
    hub = LiveHub(cfg, policy=policy, speed=speed, paused=a.paused, runs_root=a.runs)
    hub.start()
    server = make_server(hub, a.host, a.port, learners=source.learners)
    print(f"eosol live: {cfg.name}, seed {cfg.seed}, policy {policy_label(policy)}, speed {a.speed}, http://{a.host}:{a.port}/stream", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
