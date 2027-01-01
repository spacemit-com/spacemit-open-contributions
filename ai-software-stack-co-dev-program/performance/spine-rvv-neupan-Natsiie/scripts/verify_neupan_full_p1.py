#!/usr/bin/env python3
"""
Closed-loop stability verification of ORIGINAL hanruihua/NeuPAN navigation simulation
with ALL THREE RVV operator optimizations (PR1 LayerNorm + PR2 VLA Tanh + P1 Tiled Linear,
ZERO fusion) executing the ENTIRE 6-layer DUNE network LIVE on SpacemiT K3 A100 (CPU 8 via SpeRT).

Saves full geometry + trajectory telemetry to TRACE_OUT_PATH (default ./neupan_full_p1_trace.json).
"""
import json
import os
import struct
import subprocess
import sys
import numpy as np
import torch
import torch.nn as nn
import irsim
from neupan import neupan


class K3A100FullDuneClient:
    def __init__(self):
        ssh_target = os.environ.get("K3_SSH_TARGET", "")
        worker_bin = os.environ.get("K3_WORKER_BIN", "./k3_dune_full_worker_a100")
        if ssh_target:
            cmd = ["ssh", "-o", "BatchMode=yes"]
            ssh_key = os.environ.get("K3_SSH_KEY", "")
            ssh_port = os.environ.get("K3_SSH_PORT", "")
            if ssh_key:
                cmd += ["-i", ssh_key]
            if ssh_port:
                cmd += ["-p", ssh_port]
            cmd += [ssh_target, worker_bin]
        else:
            cmd = [worker_bin]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.call_count = 0
        self.max_openloop_diff = 0.0
        self.k3_times_us = []
        self.out_d = 4

    def _read_exact(self, nbytes: int) -> bytes:
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = self.proc.stdout.read(nbytes - len(buf))
            if not chunk:
                raise RuntimeError("K3 A100 DUNE worker closed unexpectedly")
            buf.extend(chunk)
        return bytes(buf)

    def load_model(self, model: nn.Module):
        mlp = model.MLP
        in_d = int(mlp[0].in_features)
        hid_d = int(mlp[0].out_features)
        out_d = int(mlp[13].out_features)
        eps = float(mlp[1].eps)
        self.out_d = out_d

        tensors = [
            mlp[0].weight, mlp[0].bias,
            mlp[1].weight, mlp[1].bias,
            mlp[3].weight, mlp[3].bias,
            mlp[5].weight, mlp[5].bias,
            mlp[6].weight, mlp[6].bias,
            mlp[8].weight, mlp[8].bias,
            mlp[10].weight, mlp[10].bias,
            mlp[11].weight, mlp[11].bias,
            mlp[13].weight, mlp[13].bias,
        ]
        self.proc.stdin.write(struct.pack("<iiiif", 1, in_d, hid_d, out_d, eps))
        for t in tensors:
            arr = t.detach().contiguous().to(dtype=torch.float32, device="cpu").numpy()
            self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        (st,) = struct.unpack("<i", self._read_exact(4))
        assert st == 0, f"load_model failed with status {st}"

    def forward_dune(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        in_d = orig_shape[-1]
        x_2d = x.detach().contiguous().to(dtype=torch.float32, device="cpu").view(-1, in_d)
        n = x_2d.shape[0]
        if n == 0:
            return torch.empty((*orig_shape[:-1], self.out_d), dtype=x.dtype, device=x.device)

        self.proc.stdin.write(struct.pack("<iq", 2, n))
        self.proc.stdin.write(x_2d.numpy().tobytes())
        self.proc.stdin.flush()

        (elapsed_us,) = struct.unpack("<d", self._read_exact(8))
        raw = self._read_exact(n * self.out_d * 4)
        out_np = np.frombuffer(raw, dtype=np.float32).copy().reshape((*orig_shape[:-1], self.out_d))
        self.call_count += 1
        self.k3_times_us.append(elapsed_us)
        return torch.from_numpy(out_np).to(dtype=x.dtype, device=x.device)

    def close(self):
        try:
            self.proc.stdin.write(struct.pack("<i", 0))
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait(timeout=5)


class K3FullDuneModule(nn.Module):
    def __init__(self, orig_model: nn.Module, client: K3A100FullDuneClient):
        super().__init__()
        self.orig_model = orig_model
        self.client = client
        self.local_calls = 0
        self.client.load_model(orig_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_k3 = self.client.forward_dune(x)
        self.local_calls += 1
        if self.local_calls <= 40:
            with torch.no_grad():
                out_pt = self.orig_model(x)
                diff = float(torch.max(torch.abs(out_k3 - out_pt)).item())
                if diff > self.client.max_openloop_diff:
                    self.client.max_openloop_diff = diff
        return out_k3


def extract_geometry(env, planner):
    obstacles = []
    for ob in env.obstacle_list:
        shape = str(getattr(ob, "shape", "polygon"))
        if shape == "circle":
            st = np.asarray(ob.state, dtype=float).reshape(-1)
            r = float(getattr(ob, "radius", 1.0))
            obstacles.append({"type": "circle", "cx": round(float(st[0]), 3), "cy": round(float(st[1]), 3), "r": round(r, 3)})
        else:
            verts = np.asarray(ob.vertices, dtype=float)
            pts = [[round(float(verts[0, j]), 3), round(float(verts[1, j]), 3)] for j in range(verts.shape[1])]
            obstacles.append({"type": "polygon", "pts": pts})

    # Robot local footprint (centered at origin, heading=0)
    rv = np.asarray(env.robot.original_vertices, dtype=float)
    robot_poly = [[round(float(rv[0, j]), 3), round(float(rv[1, j]), 3)] for j in range(rv.shape[1])]

    # Waypoints / reference path from planner
    ref_path = []
    if hasattr(planner, "initial_path") and planner.initial_path is not None:
        for p in planner.initial_path:
            arr = np.asarray(p, dtype=float).reshape(-1)
            ref_path.append([round(float(arr[0]), 3), round(float(arr[1]), 3)])

    goal = ref_path[-1] if ref_path else [round(float(env.robot.goal[0, 0]), 3), round(float(env.robot.goal[1, 0]), 3)]

    return {
        "x_range": [float(env._world.x_range[0]), float(env._world.x_range[1])],
        "y_range": [float(env._world.y_range[0]), float(env._world.y_range[1])],
        "obstacles": obstacles,
        "robot_poly": robot_poly,
        "ref_path": ref_path,
        "goal": goal,
    }


def run_closed_loop(example_dir: str, scenario: str, use_k3: bool, client: K3A100FullDuneClient | None, max_steps: int = 350):
    orig_cwd = os.getcwd()
    os.chdir(example_dir)
    try:
        env_file = os.path.join(scenario, "env.yaml")
        planner_file = os.path.join(scenario, "planner.yaml")
        env = irsim.make(env_file, save_ani=False, full=False, display=False)
        planner = neupan.init_from_yaml(planner_file)

        geom = extract_geometry(env, planner)

        if use_k3:
            planner.pan.dune_layer.model = K3FullDuneModule(planner.pan.dune_layer.model, client)

        states = []
        actions = []
        step_k3_us = []
        arrived = False
        stopped = False
        collided = False
        nan_found = False

        for step in range(max_steps):
            robot_state = env.get_robot_state()
            lidar_scan = env.get_lidar_scan()
            points = planner.scan_to_point(robot_state, lidar_scan)

            t_idx_before = len(client.k3_times_us) if use_k3 else 0
            action, info = planner(robot_state, points, None)
            if use_k3:
                step_us = sum(client.k3_times_us[t_idx_before:])
                step_k3_us.append(round(step_us, 1))

            st_arr = np.asarray(robot_state, dtype=np.float64).reshape(-1)
            ac_arr = np.asarray(action, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(st_arr)) or not np.all(np.isfinite(ac_arr)):
                nan_found = True
                break
            states.append([round(float(st_arr[0]), 4), round(float(st_arr[1]), 4), round(float(st_arr[2]), 4)])
            actions.append([round(float(ac_arr[0]), 4), round(float(ac_arr[1]), 4)])

            if info.get("stop", False):
                stopped = True
            if info.get("arrive", False):
                arrived = True
                break

            env.step(action)
            if getattr(env.robot, "collision_flag", False):
                collided = True
                break
            if env.done():
                if getattr(env.robot, "arrive_flag", False):
                    arrived = True
                break

        env.end(0)
        return {
            "steps": len(states),
            "arrived": arrived,
            "stopped": stopped,
            "collided": collided,
            "nan": nan_found,
            "states": states,
            "actions": actions,
            "step_k3_us": step_k3_us,
            "geometry": geom,
        }
    finally:
        os.chdir(orig_cwd)


def main():
    example_dir = os.environ.get("NEUPAN_EXAMPLE_DIR", "./NeuPAN/example")
    scenarios = ["corridor/diff", "polygon_robot/diff", "convex_obs/diff"]

    client = K3A100FullDuneClient()
    trace_out = {"scenarios": []}
    all_ok = True

    try:
        for sc in scenarios:
            print(f"\n=== Closed-Loop Stability Test (ALL 3 RVV Opts LIVE on K3 A100): {sc} ===")
            calls_before = client.call_count
            times_before = len(client.k3_times_us)
            client.max_openloop_diff = 0.0

            res_pt = run_closed_loop(example_dir, sc, use_k3=False, client=None, max_steps=350)
            res_k3 = run_closed_loop(example_dir, sc, use_k3=True, client=client, max_steps=350)
            calls_used = client.call_count - calls_before
            sc_times = client.k3_times_us[times_before:]
            med_us = float(np.median(sc_times)) if sc_times else 0.0

            s_pt = np.array(res_pt["states"])
            s_k3 = np.array(res_k3["states"])
            min_len = min(len(s_pt), len(s_k3))
            pose_diffs = np.linalg.norm(s_pt[:min_len, :2] - s_k3[:min_len, :2], axis=1)
            early_len = min(75, min_len)
            early_pose_err = float(np.max(pose_diffs[:early_len])) if early_len > 0 else 0.0
            final_goal_dist_k3 = float(np.linalg.norm(s_k3[-1, :2] - np.array(res_k3["geometry"]["goal"])))

            print(f"  [PyTorch Native]         steps={res_pt['steps']:3d} arrived={res_pt['arrived']} collided={res_pt['collided']} nan={res_pt['nan']}")
            print(f"  [K3 A100 Full 3-Opt RVV] steps={res_k3['steps']:3d} arrived={res_k3['arrived']} collided={res_k3['collided']} nan={res_k3['nan']} (live K3 DUNE calls={calls_used}, median_call={med_us:.1f} us)")
            print(f"  [Accuracy & Stability]   openloop_full_DUNE_max_err={client.max_openloop_diff:.3e} | first_{early_len}_steps_max_pos_err={early_pose_err:.3e} m | final_goal_dist={final_goal_dist_k3:.3f} m")

            ok = bool(res_k3["arrived"] and not res_k3["collided"] and not res_k3["nan"])
            print(f"  => Stability Verdict: {'PASS' if ok else 'FAIL'}")
            all_ok &= ok

            trace_out["scenarios"].append({
                "name": sc,
                "geometry": res_k3["geometry"],
                "pt": {
                    "steps": res_pt["steps"],
                    "arrived": res_pt["arrived"],
                    "collided": res_pt["collided"],
                    "states": res_pt["states"],
                    "actions": res_pt["actions"],
                },
                "k3": {
                    "steps": res_k3["steps"],
                    "arrived": res_k3["arrived"],
                    "collided": res_k3["collided"],
                    "states": res_k3["states"],
                    "actions": res_k3["actions"],
                    "step_k3_us": res_k3["step_k3_us"],
                    "calls": calls_used,
                    "median_call_us": round(med_us, 1),
                    "openloop_max_err": float(f"{client.max_openloop_diff:.3e}"),
                    "early_pos_err_m": float(f"{early_pose_err:.3e}"),
                },
            })
    finally:
        client.close()

    out_path = os.environ.get("TRACE_OUT_PATH", "./neupan_full_p1_trace.json")
    with open(out_path, "w") as f:
        json.dump(trace_out, f)
    print(f"\nSaved full closed-loop telemetry trace to: {out_path}")
    print(f"OVERALL 3-SCENARIO STABILITY TEST: {'ALL PASSED' if all_ok else 'FAILED'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
