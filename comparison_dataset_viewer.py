#!/usr/bin/env python3
"""
Streamlit viewer for comparison sweep pickles (see comparison_dataset_batch.py).

No safe-control-gym / comparison.py imports.

Run (local):
  streamlit run comparison_dataset_viewer.py -- --pkl /path/to/dataset.pkl

On Streamlit Cloud the repo path often has no bundled .pkl (or it exceeds Git limits).
Use either:
  • Sidebar file upload, or
  • Secrets / env COMPARISON_DATASET_URL pointing to a direct-download URL for the pickle.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import pickle
import tempfile
import threading
import traceback
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Serialize all matplotlib figure/animation work (main thread + prefetch thread).
MPL_LOCK = threading.Lock()

# Downsample long rollouts so GIF encoding stays fast and reliable.
MAX_ANIM_FRAMES = 280

# (cache_key -> (gif_bytes | None, error_message | None))
_GIF_CACHE: Dict[Tuple[Any, ...], Tuple[Optional[bytes], Optional[str]]] = {}

Quad = Tuple[float, float, float, float]

STATE_LABELS = [r"$x$", r"$\dot x$", r"$\theta$", r"$\dot\theta$"]

CTRL_KEYS = ("ppo", "lqr", "gain_scheduled_lqr", "affine_rl")
CTRL_DISPLAY = {
    "ppo": "PPO (RL)",
    "lqr": "LQR",
    "gain_scheduled_lqr": "gain-sched. LQR",
    "affine_rl": r"RL@$x_g$ affine",
}


def _quad_key(th: float, xv: float, xd: float, thd: float) -> Quad:
    return (
        round(float(th), 10),
        round(float(xv), 10),
        round(float(xd), 10),
        round(float(thd), 10),
    )


def _unique_sorted_grid(meta: Dict[str, Any], name: str) -> List[float]:
    g = meta.get(name)
    if g is None:
        return [0.0]
    arr = np.asarray(g, dtype=np.float64).ravel()
    u = np.unique(arr)
    return [float(x) for x in u]


def build_run_index(runs: List[Dict[str, Any]]) -> Dict[Quad, Dict[str, Any]]:
    out: Dict[Quad, Dict[str, Any]] = {}
    for r in runs:
        k = _quad_key(
            float(r["init_theta"]),
            float(r["init_x"]),
            float(r.get("init_x_dot", 0.0)),
            float(r.get("init_theta_dot", 0.0)),
        )
        out[k] = r
    return out


def parse_cli_pkl_path() -> Optional[str]:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--pkl", type=str, default=None)
    args, _ = p.parse_known_args()
    return args.pkl


def load_payload(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def _dataset_secret_url(st_module: Any) -> Optional[str]:
    v = os.environ.get("COMPARISON_DATASET_URL", "").strip()
    if v:
        return v
    try:
        u = st_module.secrets.get("COMPARISON_DATASET_URL")
    except Exception:
        return None
    if u is None:
        return None
    s = str(u).strip()
    return s or None


def _write_upload_to_slot(uf: Any, slot: int) -> Tuple[str, float, int]:
    """Write one uploaded pickle to a stable temp name per slot + filename + size."""
    raw_name = getattr(uf, "name", "upload.pkl") or "upload.pkl"
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in raw_name)[:80]
    data = uf.getvalue()
    dest = os.path.join(
        tempfile.gettempdir(),
        f"comparison_dataset_viewer_up_{slot}_{safe}_{len(data)}.pkl",
    )
    with open(dest, "wb") as f:
        f.write(data)
    st_info = os.stat(dest)
    return dest, float(st_info.st_mtime), int(st_info.st_size)


def _ensure_url_downloaded(url: str) -> Tuple[str, float, int]:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    dest = os.path.join(tempfile.gettempdir(), f"comparison_dataset_{h}.pkl")
    if not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "comparison-dataset-viewer/1.0"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            chunk = resp.read()
        with open(dest, "wb") as f:
            f.write(chunk)
    st_info = os.stat(dest)
    return dest, float(st_info.st_mtime), int(st_info.st_size)


def compute_synced_cartpole_obs_for_run(
    run: Dict[str, Any],
    dt: float,
    n_frames: int = MAX_ANIM_FRAMES,
) -> Tuple[Dict[str, np.ndarray], float]:
    """
    Build per-controller (n_out, 4) obs rows sampled at the same global times in [0, T_end],
    where T_end is the longest episode horizon among controllers. Shorter trajectories hold
    their last state for the remainder so all GIFs stay time-aligned.
    """
    tr = run.get("trajectories") or {}
    obs_map: Dict[str, np.ndarray] = {}
    for ck in CTRL_KEYS:
        tdict = tr.get(ck)
        if tdict is None or not tdict.get("obs"):
            continue
        o = np.asarray(tdict["obs"][0], dtype=np.float64)
        if o.ndim != 2 or o.shape[1] < 4:
            continue
        obs_map[ck] = o[:, :4]
    if not obs_map:
        return {}, float(dt)

    dt = float(dt)
    T_end = max((obs_map[k].shape[0] - 1) * dt for k in obs_map)
    if T_end <= 0:
        T_end = dt
    max_len = max(obs_map[k].shape[0] for k in obs_map)
    n_out = int(max(2, min(int(n_frames), max_len)))

    times = np.linspace(0.0, T_end, num=n_out, dtype=np.float64)
    synced: Dict[str, np.ndarray] = {}
    for ck, o in obs_map.items():
        n_k = int(o.shape[0])
        T_k = (n_k - 1) * dt
        idx_list = []
        for t in times:
            t_clamped = min(float(t), T_k) if T_k > 0 else 0.0
            j = int(np.round(t_clamped / dt)) if dt > 0 else 0
            j = max(0, min(n_k - 1, j))
            idx_list.append(j)
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        synced[ck] = o[idx_arr]

    dt_frame = T_end / float(max(n_out - 1, 1))
    return synced, dt_frame


def _composite_sync_digest(synced: Dict[str, np.ndarray]) -> str:
    h = hashlib.md5()
    for ck in CTRL_KEYS:
        arr = synced.get(ck)
        if arr is None:
            h.update(b"\0")
        else:
            h.update(np.asarray(arr, dtype=np.float64).tobytes())
    return h.hexdigest()


def _composite_gif_cache_key(
    pkl_path: str,
    quad_key: Quad,
    pole: float,
    dt_frame: float,
    digest: str,
) -> Tuple[str, str, Quad, float, float, str]:
    return (
        "composite",
        pkl_path,
        quad_key,
        round(float(pole), 6),
        round(float(dt_frame), 10),
        digest,
    )


def get_or_compute_composite_cartpole_gif(
    pkl_path: str,
    quad_key: Quad,
    pole: float,
    run: Dict[str, Any],
    dt_anim: float,
) -> Tuple[Optional[bytes], Optional[str]]:
    synced, dt_frame = compute_synced_cartpole_obs_for_run(run, dt_anim)
    if not synced:
        return None, "no trajectories for animation"
    digest = _composite_sync_digest(synced)
    ck = _composite_gif_cache_key(pkl_path, quad_key, pole, dt_frame, digest)
    with MPL_LOCK:
        if ck in _GIF_CACHE:
            return _GIF_CACHE[ck]
        data, err = cartpole_quad_animation_to_gif_bytes(synced, dt_frame, pole)
        _GIF_CACHE[ck] = (data, err)
        return data, err


def prefetch_cartpole_gifs_for_run(
    pkl_path: str,
    run: Dict[str, Any],
    quad_key: Quad,
    pole: float,
    dt_anim: float,
) -> None:
    """Fill composite GIF cache (call from background thread or main)."""
    get_or_compute_composite_cartpole_gif(pkl_path, quad_key, pole, run, dt_anim)


def maybe_start_gif_prefetch_thread(
    st_module: Any,
    pkl_path: str,
    run: Dict[str, Any],
    quad_key: Quad,
    pole: float,
    dt_anim: float,
) -> None:
    """Start a background prefetch once per (path, IC, pole, dt); survives Streamlit reruns."""
    sig = (pkl_path, quad_key, round(float(pole), 6), round(float(dt_anim), 10))
    if st_module.session_state.get("_gif_prefetch_sig") == sig:
        return
    st_module.session_state["_gif_prefetch_sig"] = sig

    def _work() -> None:
        try:
            prefetch_cartpole_gifs_for_run(pkl_path, run, quad_key, pole, dt_anim)
        except Exception:
            traceback.print_exc()

    # Non-daemon: avoids aggressive teardown of workers in some Streamlit / embedded setups.
    threading.Thread(target=_work, daemon=False, name="cartpole-gif-prefetch").start()


def _x_goal_vector(run: Dict[str, Any], meta: Dict[str, Any]) -> np.ndarray:
    """4-vector stabilization goal [x, ẋ, θ, θ̇] from meta or run linearity."""
    if meta.get("x_goal") is not None:
        g = np.asarray(meta["x_goal"], dtype=np.float64).ravel()
    else:
        lin = run.get("linearity") or {}
        g = np.asarray(lin.get("x_goal", np.zeros(4)), dtype=np.float64).ravel()
    if g.size < 4:
        g = np.pad(g, (0, 4 - g.size), mode="constant")
    return g[:4]


def _apply_maybe_symmetric_force_ylim(
    ax: Any,
    *arrays: Any,
    within: float = 50.0,
) -> None:
    """
    If all plotted force samples lie in [-within, within], use default y autoscaling.
    If any sample exceeds that band, fix ylim to exactly ±within (values outside clip at the frame).
    """
    parts: List[np.ndarray] = []
    for a in arrays:
        if a is None:
            continue
        v = np.asarray(a, dtype=np.float64).ravel()
        if v.size:
            parts.append(v)
    if not parts:
        return
    y = np.concatenate(parts)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return
    abs_max = float(np.max(np.abs(y)))
    w = float(within)
    if abs_max <= w:
        ax.relim(visible_only=False)
        ax.autoscale_view(scalex=False, scaley=True)
        return
    ax.set_ylim(-w, w)


def controller_stabilized(
    run: Dict[str, Any],
    ctrl_key: str,
    x_goal: np.ndarray,
    *,
    pos_tol_m: float = 0.45,
    angle_tol_rad: float = 0.4,
    vel_tol: float = 2.5,
) -> bool:
    """
    Success = final state is near the stabilization goal (trajectory end), not gym “constraint” flags.
    """
    tr = (run.get("trajectories") or {}).get(ctrl_key)
    if tr is None or not tr.get("obs"):
        return False
    obs = np.asarray(tr["obs"][0], dtype=np.float64)
    if obs.ndim != 2 or obs.shape[0] < 1 or obs.shape[1] < 4:
        return False
    last = obs[-1, :4]
    xg = np.asarray(x_goal, dtype=np.float64).ravel()[:4]
    d = np.abs(last - xg)
    return bool(
        d[0] <= pos_tol_m
        and d[2] <= angle_tol_rad
        and d[1] <= vel_tol
        and d[3] <= vel_tol
    )


def fig_trajectories(
    run: Dict[str, Any],
    dt: float,
    episode_len_sec: float = 0.0,
):
    import matplotlib.pyplot as plt

    with MPL_LOCK:
        tr = run["trajectories"]
        colors = {
            "lqr": "#2196F3",
            "gslqr": "#2E7D32",
            "ppo": "#F44336",
            "affine": "#F57C00",
        }

        def _obs_act(key: str):
            tdict = tr.get(key)
            if tdict is None:
                return None, None, 0, 0
            obs = np.array(tdict["obs"][0])
            if key == "ppo" or key == "affine_rl":
                act = np.atleast_2d(np.array(tdict["current_physical_action"][0]))
            else:
                act = np.atleast_2d(np.array(tdict["action"][0]))
            return obs, act, obs.shape[0], act.shape[0]

        lqr_obs, lqr_act, n_lqr_o, n_lqr_a = _obs_act("lqr")
        ppo_obs, ppo_act, n_ppo_o, n_ppo_a = _obs_act("ppo")
        gs_obs, gs_act, n_gs_o, n_gs_a = _obs_act("gain_scheduled_lqr")
        aff_obs, aff_act, n_aff_o, n_aff_a = _obs_act("affine_rl")

        if lqr_obs is None:
            lqr_obs = np.zeros((0, 4))
            lqr_act = np.zeros((0, 1))
            n_lqr_o = n_lqr_a = 0
        if ppo_obs is None:
            ppo_obs = np.zeros((0, 4))
            ppo_act = np.zeros((0, 1))
            n_ppo_o = n_ppo_a = 0

        t_lqr_obs = np.arange(n_lqr_o) * dt
        t_ppo_obs = np.arange(n_ppo_o) * dt
        t_lqr_act = np.arange(n_lqr_a) * dt
        t_ppo_act = np.arange(n_ppo_a) * dt
        t_gs_obs = np.arange(n_gs_o) * dt if n_gs_o else None
        t_gs_act = np.arange(n_gs_a) * dt if n_gs_a else None
        t_aff_obs = np.arange(n_aff_o) * dt if n_aff_o else None
        t_aff_act = np.arange(n_aff_a) * dt if n_aff_a else None

        t_plot_hi = max(
            float(t_lqr_obs[-1]) if n_lqr_o else 0.0,
            float(t_ppo_obs[-1]) if n_ppo_o else 0.0,
            float(t_lqr_act[-1]) if n_lqr_a else 0.0,
            float(t_ppo_act[-1]) if n_ppo_a else 0.0,
            float(t_aff_obs[-1]) if t_aff_obs is not None and n_aff_o else 0.0,
            float(t_aff_act[-1]) if t_aff_act is not None and n_aff_a else 0.0,
            float(t_gs_obs[-1]) if t_gs_obs is not None and n_gs_o else 0.0,
            float(t_gs_act[-1]) if t_gs_act is not None and n_gs_a else 0.0,
            float(episode_len_sec),
        )

        state_long = [
            "Cart Position (m)",
            "Cart Velocity (m/s)",
            "Pole Angle (rad)",
            "Pole Angular Vel (rad/s)",
        ]

        fig, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
        fig.suptitle(
            "CartPole: LQR, gain-scheduled LQR, PPO (RL), affine-RL@$x_g$ (trajectories)",
            fontsize=14,
            fontweight="bold",
        )

        for i in range(4):
            ax = axes[i]
            if n_lqr_o:
                ax.plot(
                    t_lqr_obs,
                    lqr_obs[:, i],
                    color=colors["lqr"],
                    linewidth=1.5,
                    label="LQR",
                    alpha=0.95,
                )
            if t_gs_obs is not None and gs_obs is not None and gs_obs.shape[0] > 0:
                ax.plot(
                    t_gs_obs,
                    gs_obs[:, i],
                    color=colors["gslqr"],
                    linewidth=1.4,
                    linestyle="-.",
                    label="gain-sched. LQR",
                    alpha=0.9,
                )
            if n_ppo_o:
                ax.plot(
                    t_ppo_obs,
                    ppo_obs[:, i],
                    color=colors["ppo"],
                    linewidth=1.5,
                    linestyle="--",
                    label="PPO (RL)",
                    alpha=0.95,
                )
            if t_aff_obs is not None and aff_obs is not None and aff_obs.shape[0] > 0:
                ax.plot(
                    t_aff_obs,
                    aff_obs[:, i],
                    color=colors["affine"],
                    linewidth=1.2,
                    label=r"RL@$x_g$ affine",
                    alpha=0.9,
                )
            ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
            ax.set_ylabel(state_long[i], fontsize=9)
            ax.set_xlim(0.0, t_plot_hi)
            if i == 0:
                ax.legend(loc="upper right", fontsize=7)
            ax.grid(True, alpha=0.3)

        ax_a = axes[4]
        if n_lqr_a:
            ax_a.plot(t_lqr_act, lqr_act[:, 0], color=colors["lqr"], linewidth=1.5, label="LQR")
        if t_gs_act is not None and n_gs_a:
            ax_a.plot(
                t_gs_act,
                gs_act[:, 0],
                color=colors["gslqr"],
                linewidth=1.4,
                linestyle="-.",
                label="gain-sched. LQR",
            )
        if n_ppo_a:
            ax_a.plot(
                t_ppo_act,
                ppo_act[:, 0],
                color=colors["ppo"],
                linewidth=1.5,
                linestyle="--",
                label="PPO (RL)",
            )
        if t_aff_act is not None and n_aff_a:
            ax_a.plot(
                t_aff_act,
                aff_act[:, 0],
                color=colors["affine"],
                linewidth=1.2,
                label=r"RL@$x_g$ affine",
            )
        ax_a.axhline(0, color="gray", linewidth=0.8, linestyle=":")
        ax_a.set_ylabel("Control Force (N)", fontsize=9)
        ax_a.set_xlabel("Time (s)", fontsize=10)
        ax_a.set_xlim(0.0, t_plot_hi)
        _force_series = []
        if n_lqr_a:
            _force_series.append(lqr_act[:, 0])
        if t_gs_act is not None and n_gs_a:
            _force_series.append(gs_act[:, 0])
        if n_ppo_a:
            _force_series.append(ppo_act[:, 0])
        if t_aff_act is not None and n_aff_a:
            _force_series.append(aff_act[:, 0])
        ax_a.legend(loc="upper right", fontsize=7)
        ax_a.grid(True, alpha=0.3)

        fig.tight_layout()
        _apply_maybe_symmetric_force_ylim(ax_a, *_force_series)
        return fig


def fig_action_linearity(run: Dict[str, Any]):
    import matplotlib.pyplot as plt

    lin = run.get("linearity")
    if lin is None:
        raise ValueError("no linearity data")

    with MPL_LOCK:
        G_l = np.asarray(lin["G_lqr"], dtype=np.float64).reshape(-1)
        G_ppo = np.asarray(lin["G_ppo"], dtype=np.float64)
        ppo_obs = np.asarray(lin["ppo_obs"], dtype=np.float64)[:, :4]
        ppo_u_phys = np.asarray(lin["ppo_u_phys"], dtype=np.float64).ravel()
        x_goal = np.asarray(lin["x_goal"], dtype=np.float64).ravel()
        dt = float(lin["dt"])
        u_lqr_eq = lin["u_lqr_eq"]
        u_ppo_xg = float(lin["u_ppo_xg"])
        G_ppo_xg = np.asarray(lin["G_ppo_xg"], dtype=np.float64).ravel()
        u_gs_on_ppo_path = np.asarray(lin["u_gs_on_ppo"], dtype=np.float64).ravel()
        G_gs_on_ppo_path = np.asarray(lin["G_gs_on_ppo"], dtype=np.float64)
    
        T0 = G_ppo.shape[0]
        Tm = int(min(T0, ppo_u_phys.size, ppo_obs.shape[0]))
        G_ppo = G_ppo[:Tm]
        ppo_u_phys = ppo_u_phys[:Tm]
        ppo_obs = ppo_obs[:Tm]
        u_gs_on_ppo_path = u_gs_on_ppo_path[:Tm]
        G_gs_on_ppo_path = G_gs_on_ppo_path[:Tm, :]
        T = Tm
        t = np.arange(T) * dt
    
        dx = ppo_obs - x_goal[None, :]
        u_hat_lqr = -(G_l[None, :] * dx).sum(axis=1)
        u_lqr_on_ppo = u_hat_lqr + float(np.asarray(u_lqr_eq, dtype=np.float64).ravel()[0])
        u_taylor_xg = u_ppo_xg - (G_ppo_xg[None, :] * dx).sum(axis=1)
        term_lqr = G_l[None, :] * dx
        term_ppo = G_ppo * dx
        term_gs = G_gs_on_ppo_path * dx
    
        grad_dot_x = (G_ppo * ppo_obs).sum(axis=1)
        b_pwa = ppo_u_phys + grad_dot_x
        b_lqr_affine = float((G_l * x_goal).sum() + float(u_lqr_eq))
        b_gs_on_ppo = u_gs_on_ppo_path + (G_gs_on_ppo_path * ppo_obs).sum(axis=1)
    
        col_ppo, col_lqr, col_gs = "#F44336", "#2196F3", "#2E7D32"
        col_lin_ppo = "#800000"
        col_err = "#757575"

        fig, axes = plt.subplots(6, 1, figsize=(10, 18), sharex=True)

        ax0 = axes[0]
        ax0.plot(t, ppo_u_phys, color=col_ppo, linewidth=1.5, linestyle="-", label=r"$u_\mathrm{PPO}$", alpha=0.95)
        ax0.plot(t, u_lqr_on_ppo, color=col_lqr, linewidth=1.5, linestyle="-", label=r"$u_\mathrm{LQR}$", alpha=0.9)
        if u_gs_on_ppo_path.shape[0] == T:
            ax0.plot(t, u_gs_on_ppo_path, color=col_gs, linewidth=1.5, linestyle="-", label=r"$u_\mathrm{GSLQR}$", alpha=0.9)
        ax0.plot(t, u_taylor_xg, color=col_lin_ppo, linewidth=1.5, linestyle="-", label=r"$u_\mathrm{LinPPO}$", alpha=0.95)
        ax0.set_ylabel("Force (N)")
        _u_series = [ppo_u_phys, u_lqr_on_ppo, u_taylor_xg]
        if u_gs_on_ppo_path.shape[0] == T:
            _u_series.insert(2, u_gs_on_ppo_path)
        ax0.legend(loc="upper right", fontsize=5.5)
        ax0.grid(True, alpha=0.3)

        labels = STATE_LABELS
        for k in range(4):
            ax = axes[k + 1]
            ax.plot(t, G_ppo[:, k], color=col_ppo, linewidth=1.0, linestyle="-", label=r"PPO $G_i(t)$", alpha=0.9)
            ax.axhline(G_l[k], color=col_lqr, linewidth=1.5, linestyle="-", label=r"LQR $G_i$")
            ax.plot(t, term_ppo[:, k], color=col_ppo, linewidth=0.9, linestyle=":", label=r"PPO $G_i (x-x_g)_i$", alpha=0.85)
            ax.plot(t, term_lqr[:, k], color=col_lqr, linewidth=0.9, linestyle=":", label=r"LQR $G_i (x-x_g)_i$", alpha=0.9)
            ax.plot(t, G_gs_on_ppo_path[:, k], color=col_gs, linewidth=1.0, linestyle="-", label=r"GS-LQR $G_i(t)$", alpha=0.9)
            ax.plot(t, term_gs[:, k], color=col_gs, linewidth=0.9, linestyle=":", label=r"GS-LQR $G_i(x-x_g)_i$", alpha=0.9)
            ax.set_ylabel(labels[k])
            ax.grid(True, alpha=0.3)
            if k == 0:
                ax.legend(loc="upper right", fontsize=5.5, framealpha=0.92)
            axt = ax.twinx()
            axt.plot(t, dx[:, k], color=col_err, linewidth=0.9, linestyle="--", alpha=0.9)
            axt.set_ylabel(r"$(x-x_g)_i$", color=col_err, fontsize=8)
            axt.tick_params(axis="y", labelcolor=col_err)
    
        ax5 = axes[5]
        ax5.plot(t, b_pwa, color=col_ppo, linewidth=1.2, linestyle="-", label=r"$b_\mathrm{PPO}(t)=u+G^\top x$")
        ax5.axhline(
            b_lqr_affine,
            color=col_lqr,
            linewidth=2.0,
            linestyle="-",
            label=(r"LQR $G x_g + U_\mathrm{EQ}$ = %.4g N" % b_lqr_affine),
        )
        ax5.plot(
            t,
            b_gs_on_ppo,
            color=col_gs,
            linewidth=1.2,
            linestyle="-",
            label=r"$b_\mathrm{GS}(t)=u+G^\top x$ (GS-LQR on $x_\mathrm{ppo}$)",
            alpha=0.95,
        )
        ylo, yhi = float(np.min(b_pwa)), float(np.max(b_pwa))
        ylo = min(ylo, b_lqr_affine)
        yhi = max(yhi, b_lqr_affine)
        ylo = min(ylo, float(np.min(b_gs_on_ppo)))
        yhi = max(yhi, float(np.max(b_gs_on_ppo)))
        pad = 0.05 * (yhi - ylo + 1e-9)
        ax5.set_ylim(ylo - pad, yhi + pad)
        ax5.set_ylabel("Offset (N)")
        ax5.set_xlabel("Time (s)")
        ax5.set_title(
            r"Affine offset in $u = w^\top x + b$: full-network $b(t)$ (jumps at ReLU boundaries)",
            fontsize=7,
        )
        ax5.legend(loc="best", fontsize=5.5)
        ax5.grid(True, alpha=0.3)
        t_hi = float(t[-1]) if T else 0.0
        for ax in axes:
            ax.set_xlim(0.0, t_hi)
        fig.tight_layout()
        _apply_maybe_symmetric_force_ylim(ax0, *_u_series)
        return fig
    
    
def _animation_fig_to_gif_bytes(
    fig: Any,
    apply_frame,
    n_frames: int,
    dt_frame: float,
    dpi: int,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Encode one matplotlib figure + per-frame callback as GIF (PillowWriter, then PIL raster)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation as mpl_animation

    fps = min(30.0, max(1.0, 1.0 / float(dt_frame)))
    buf = io.BytesIO()
    err_primary = "unknown"
    try:
        anim = mpl_animation.FuncAnimation(
            fig,
            apply_frame,
            frames=n_frames,
            interval=1000.0 / fps,
            blit=False,
        )
        anim.save(buf, writer=mpl_animation.PillowWriter(fps=fps), dpi=dpi)
        buf.seek(0)
        data = buf.read()
        if data:
            return data, None
        err_primary = "PillowWriter produced empty buffer"
    except Exception as e:
        err_primary = f"PillowWriter: {e!s}\n{traceback.format_exc()}"
    finally:
        plt.close(fig)

    return None, err_primary


def _animation_fig_to_gif_bytes_pil_fallback(
    fig: Any,
    apply_frame,
    n_frames: int,
    dt_frame: float,
    dpi: int,
    err_primary: str,
) -> Tuple[Optional[bytes], Optional[str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = min(30.0, max(1.0, 1.0 / float(dt_frame)))
    try:
        from PIL import Image

        frames_pil: List[Any] = []
        duration_ms = int(max(1.0, 1000.0 / fps))
        for i in range(n_frames):
            apply_frame(i)
            fbuf = io.BytesIO()
            fig.savefig(fbuf, format="png", dpi=dpi)
            fbuf.seek(0)
            im = Image.open(fbuf).convert("RGBA")
            frames_pil.append(im.copy())
            im.close()
        out = io.BytesIO()
        if not frames_pil:
            return None, err_primary
        frames_pil[0].save(
            out,
            format="GIF",
            save_all=True,
            append_images=frames_pil[1:],
            duration=duration_ms,
            loop=0,
            optimize=False,
        )
        for im in frames_pil:
            im.close()
        out.seek(0)
        data = out.read()
        if data:
            return data, None
        return None, err_primary + "\nPIL GIF: empty output"
    except Exception as e:
        return None, (err_primary + f"\nPIL fallback: {e!s}\n{traceback.format_exc()}")
    finally:
        plt.close(fig)


def _build_quad_cartpole_figure(
    synced: Dict[str, np.ndarray],
    pole_length: float,
    x_threshold: float = 2.4,
) -> Tuple[Optional[Any], Optional[Any], int]:
    """Return (fig, apply_frame, n_frames) for a 2×2 synced cartpole composite, or (None, None, 0)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    L = float(pole_length)
    cart_w, cart_h = 0.28, 0.12
    x_margin = 0.15
    y_hi = L + cart_h + 0.15
    y_lo = -0.05

    lengths = [int(synced[k].shape[0]) for k in CTRL_KEYS if synced.get(k) is not None]
    n_frames = max(lengths) if lengths else 0
    if n_frames < 1:
        return None, None, 0

    fig, axes_grid = plt.subplots(2, 2, figsize=(11.0, 9.0))
    axes_flat = [axes_grid[0, 0], axes_grid[0, 1], axes_grid[1, 0], axes_grid[1, 1]]

    updaters: List[Any] = []

    for ax, ck in zip(axes_flat, CTRL_KEYS):
        o = synced.get(ck)
        ax.set_title(CTRL_DISPLAY[ck], fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlim(-x_threshold - x_margin, x_threshold + x_margin)
        ax.set_ylim(y_lo, y_hi)
        ax.set_xlabel("x (m)", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.plot(
            [-x_threshold - x_margin, x_threshold + x_margin],
            [0, 0],
            "k-",
            linewidth=1.0,
            zorder=0,
        )

        if o is None or o.shape[0] < 1:
            ax.set_facecolor("#eeeeee")
            ax.text(0.0, L * 0.45, "No trajectory", ha="center", va="center", fontsize=11)
            updaters.append(lambda _i: None)
            continue

        obs_arr = np.asarray(o, dtype=np.float64)
        pole_line, = ax.plot(
            [0, 0], [0, L], color="#5D4037", linewidth=2.5, solid_capstyle="round", zorder=2,
        )
        cart = Rectangle(
            (-cart_w / 2, -cart_h),
            cart_w,
            cart_h,
            linewidth=1,
            edgecolor="k",
            facecolor="#90CAF9",
            zorder=3,
        )
        ax.add_patch(cart)

        def _make_updater(line, rect, arr, Lloc, cw, ch):
            def _u(i: int) -> None:
                ii = min(int(i), int(arr.shape[0]) - 1)
                x, _xd, th, _thd = arr[ii]
                xt = x + Lloc * np.sin(th)
                yt = Lloc * np.cos(th)
                line.set_data([x, xt], [0.0, yt])
                rect.set_xy((x - cw / 2, -ch))

            return _u

        updaters.append(_make_updater(pole_line, cart, obs_arr, L, cart_w, cart_h))

    def apply_frame(i: int) -> None:
        for u in updaters:
            u(i)

    fig.tight_layout()
    return fig, apply_frame, n_frames


def cartpole_quad_animation_to_gif_bytes(
    synced: Dict[str, np.ndarray],
    dt_frame: float,
    pole_length: float,
    x_threshold: float = 2.4,
    dpi: int = 95,
) -> Tuple[Optional[bytes], Optional[str]]:
    """Single GIF: 2×2 cartpole panels, one shared frame index (time-synced trajectories)."""
    fig, apply_frame, n_frames = _build_quad_cartpole_figure(synced, pole_length, x_threshold)
    if fig is None or apply_frame is None or n_frames < 1:
        return None, "no frames"
    data, err = _animation_fig_to_gif_bytes(fig, apply_frame, n_frames, float(dt_frame), dpi)
    if data:
        return data, None
    fig2, apply_frame2, n_frames2 = _build_quad_cartpole_figure(synced, pole_length, x_threshold)
    if fig2 is None or apply_frame2 is None:
        return None, err or "rebuild failed"
    return _animation_fig_to_gif_bytes_pil_fallback(
        fig2, apply_frame2, n_frames2, float(dt_frame), dpi, err or "unknown",
    )


def main():
    import matplotlib.pyplot as plt
    import streamlit as st

    st.set_page_config(page_title="Comparison sweep viewer", layout="wide")

    default_pkl = Path(__file__).resolve().parent / "comparison_sweep_dataset_small.pkl"
    cli_pkl = parse_cli_pkl_path()
    path_default = cli_pkl or (str(default_pkl) if default_pkl.is_file() else "")

    with st.sidebar:
        st.header("Data")
        uploaded_list = st.file_uploader(
            "Upload comparison .pkl",
            type=["pkl"],
            accept_multiple_files=True,
            help="One or more pickles; choose **Active upload** when you upload several. "
            "On Cloud, you can also use COMPARISON_DATASET_URL.",
        )
        active_upload_idx = 0
        ulist = uploaded_list if uploaded_list else []
        if len(ulist) > 1:

            def _upload_label(j: int) -> str:
                name = ulist[j].name
                dup = sum(1 for u in ulist if u.name == name) > 1
                return f"{name} (#{j + 1})" if dup else name

            active_upload_idx = int(
                st.selectbox(
                    "Active upload",
                    options=list(range(len(ulist))),
                    format_func=_upload_label,
                    key="comparison_viewer_active_upload",
                )
            )
        path_in = st.text_input(
            "Pickle path",
            value=path_default,
            help="Local filesystem path. On Cloud, often empty if you upload or use a URL.",
        )
        st.caption(
            "Cloud: add secret **COMPARISON_DATASET_URL** (direct download link), "
            "or use upload above."
        )
        pole_L = st.number_input("Pole length (m)", min_value=0.05, max_value=2.0, value=0.5, step=0.05)

    @st.cache_resource(show_spinner=False)
    def _cached_payload(p: str, _ver: Tuple[float, int]) -> Dict[str, Any]:
        return load_payload(p)

    path_resolved: Optional[str] = None
    cache_ver: Optional[Tuple[float, int]] = None

    if ulist:
        uf = ulist[active_upload_idx]
        path_resolved, mt, sz = _write_upload_to_slot(uf, active_upload_idx)
        cache_ver = (mt, sz)
    else:
        path_try = path_in.strip()
        secret_url = _dataset_secret_url(st)
        if path_try and os.path.isfile(path_try):
            path_resolved = path_try
            st_stat = os.stat(path_try)
            cache_ver = (float(st_stat.st_mtime), int(st_stat.st_size))
        elif secret_url:
            try:
                with st.spinner("Downloading dataset…"):
                    path_resolved, mt, sz = _ensure_url_downloaded(secret_url)
                cache_ver = (mt, sz)
            except urllib.error.URLError as e:
                st.error(f"Could not download dataset: {e}")
                return
            except OSError as e:
                st.error(f"Could not save dataset: {e}")
                return
        elif path_try:
            st.error(f"File not found: {path_try}")
            return
        else:
            st.error(
                "No dataset loaded. Upload a `.pkl`, set a valid **Pickle path**, "
                "or configure **COMPARISON_DATASET_URL** (secret or environment variable)."
            )
            return

    assert path_resolved is not None and cache_ver is not None
    path = path_resolved

    try:
        payload = _cached_payload(path, cache_ver)
    except Exception as e:
        st.exception(e)
        return

    meta = payload.get("meta") or {}
    runs = payload.get("runs") or []
    if not runs:
        st.warning("No runs in pickle.")
        return

    run_index = build_run_index(runs)
    theta_opts = _unique_sorted_grid(meta, "theta_grid")
    x_opts = _unique_sorted_grid(meta, "x_grid")
    if meta.get("theta_grid") is None and runs:
        theta_opts = sorted({round(float(r["init_theta"]), 10) for r in runs})
    if meta.get("x_grid") is None and runs:
        x_opts = sorted({round(float(r["init_x"]), 10) for r in runs})

    def _fmt(v: float) -> str:
        return f"{v:.6g}"

    col_left, col_right = st.columns([1.0, 2.5])

    with col_left:
        st.subheader("Initial condition")
        th_s = st.select_slider(
            "θ (rad)",
            options=theta_opts,
            format_func=_fmt,
            value=theta_opts[len(theta_opts) // 2],
        )
        x_s = st.select_slider(
            "x (m)",
            options=x_opts,
            format_func=_fmt,
            value=x_opts[len(x_opts) // 2],
        )
        st.caption(r"Sweep assumes $\dot x = 0$, $\dot\theta = 0$ for run lookup.")

    # Velocity ICs not exposed in UI; index matches pickled runs at zero ẋ, θ̇ (typical sweep).
    key = _quad_key(th_s, x_s, 0.0, 0.0)
    run = run_index.get(key)

    with col_left:
        st.subheader("Controller outcomes")
        if run is None:
            st.caption("Pick a valid initial condition.")
        else:
            x_goal = _x_goal_vector(run, meta)
            st.caption(
                "Success = final state near goal (|Δx|, |Δθ|, speeds)"
            )
            for ck in CTRL_KEYS:
                ok = controller_stabilized(run, ck, x_goal)
                st.metric(CTRL_DISPLAY[ck], "succeeded" if ok else "failed")

    if run is None:
        st.error(f"No run for key {key}. Check grid alignment with pickle.")
        return

    dt = float(meta.get("dt", 1.0 / 15.0))

    with col_right:
        view = st.radio(
            "View",
            ("Trajectories", "Animations", "Action linearity"),
            horizontal=True,
        )

        if run.get("error"):
            st.warning(run["error"])

        if view == "Trajectories":
            fig = fig_trajectories(run, dt, episode_len_sec=0.0)
            st.pyplot(fig)
            plt.close(fig)
            maybe_start_gif_prefetch_thread(st, path, run, key, float(pole_L), float(dt))
            st.caption(
                "Pre-rendering one combined 2×2 cartpole GIF (time-synced). Open Animations when ready."
            )

        elif view == "Action linearity":
            if run.get("linearity") is None:
                st.warning("No linearity data for this run (incomplete or failed cell).")
            else:
                fig = fig_action_linearity(run)
                st.pyplot(fig)
                plt.close(fig)
            maybe_start_gif_prefetch_thread(st, path, run, key, float(pole_L), float(dt))
            st.caption(
                "Pre-rendering the combined 2×2 cartpole GIF in the background."
            )

        else:
            st.caption(
                "Single GIF: four panels in one loop, so playback stays locked—same frame index = same time "
                "(shorter runs hold the final pose in their panel)."
            )

            with st.spinner("Rendering combined animation…"):
                gif, enc_err = get_or_compute_composite_cartpole_gif(
                    path, key, float(pole_L), run, float(dt),
                )
            if gif:
                st.image(io.BytesIO(gif))
            else:
                st.error(enc_err or "Could not encode animation")
                if enc_err:
                    with st.expander("Full encoder traceback"):
                        st.code(enc_err)


if __name__ == "__main__":
    main()
