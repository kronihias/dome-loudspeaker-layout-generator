import streamlit as st
st.set_page_config(page_title="Dome Loudspeaker Layout Generator", page_icon="🌐", layout="wide")
import numpy as np
import plotly.graph_objects as go
import json
import re
import hashlib
import urllib.parse
from datetime import datetime
import requests
import allrad
import hammer
import layout_tools
import share_link
import cad_export
import room3d

# --- Load config from URL (must run before any widgets) ---
_url_cfg = None
if "cfg" in st.query_params:
    try:
        _url_cfg = share_link.decode_cfg(st.query_params["cfg"])
    except Exception:
        st.warning("Invalid share link — using defaults.")

if _url_cfg is not None:
    _cfg_hash = st.query_params["cfg"]
    if st.session_state.get("_cfg_hash") != _cfg_hash:
        st.session_state["_cfg_hash"] = _cfg_hash
        st.session_state["w_n_points"]       = int(_url_cfg.get("n", 23))
        st.session_state["w_n_rings"]        = int(_url_cfg.get("rings", 4))
        st.session_state["w_vog"]            = bool(_url_cfg.get("vog", 1))
        st.session_state["w_rbh"]            = bool(_url_cfg.get("rbh", 0))
        st.session_state["w_dome_radius"]      = float(_url_cfg.get("r", 3.0))
        st.session_state["w_listener_height"]  = float(_url_cfg.get("lh", 1.3))
        st.session_state["w_layout_title"]     = str(_url_cfg.get("title", ""))
        st.session_state["w_layout_description"] = str(_url_cfg.get("desc", ""))
        st.session_state["w_numdir"] = ["Counter-clockwise", "Clockwise"][int(_url_cfg.get("dir", 0))]
        st.session_state["w_dec_order"]   = int(_url_cfg.get("dec_order", 5))
        st.session_state["w_dec_weights"] = str(_url_cfg.get("dec_weights", "maxrE"))

        _n  = st.session_state["w_n_points"]
        _nr = st.session_state["w_n_rings"]
        _vog = st.session_state["w_vog"]
        _rbh = st.session_state["w_rbh"]
        _rad = st.session_state["w_dome_radius"]
        _ck = f"N{_n}_R{_nr}_VoG{int(_vog)}_RBH{int(_rbh)}_r{_rad}"
        _sk = f"R{_nr}_VoG{int(_vog)}_RBH{int(_rbh)}"
        st.session_state.pop(f"_truss_overrides_{_sk}", None)

        for _i, _ring in enumerate(_url_cfg.get("rings_data", [])):
            st.session_state[f"elev_{_i}_{_ck}"]      = float(_ring.get("elev", 0))
            st.session_state[f"count_{_i}_{_ck}"]     = int(_ring.get("count", 1))
            st.session_state[f"az_offset_{_i}_{_ck}"] = float(_ring.get("az", 0))
            # Truss dimensions go in as manual overrides (see the truss planner).
            st.session_state.setdefault(f"_truss_overrides_{_sk}", {})[_i] = {
                _k: float(_ring[_k]) for _k in ("tw", "td", "th") if _k in _ring}
            # Cable suspension; absent in links created before the option existed.
            st.session_state[f"tcab_{_i}_{_sk}"] = bool(_ring.get("cab", 0))

        # Store per-speaker offsets; applied to the editor on first render.
        st.session_state["_pending_spk_offsets"] = {
            int(o["ch"]): (float(o.get("daz", 0.0)), float(o.get("del", 0.0)))
            for o in _url_cfg.get("spk_offsets", [])
        }
        # One-shot flags: consumed by the expanded= parameter on first render.
        st.session_state["_truss_exp_init"] = bool(_url_cfg.get("truss_exp", False))
        st.session_state["_wall_exp_init"]  = bool(_url_cfg.get("wall_exp",  False))
        # Room and 3D view; absent in links created before they were stored.
        _room = _url_cfg.get("room", [10.0, 10.0, 5.0])
        st.session_state["w_room_w"], st.session_state["w_room_l"], st.session_state["w_room_h"] = (
            float(_v) for _v in _room)
        _preset = str(_url_cfg.get("room_preset", "Custom"))
        st.session_state["w_room_preset"] = _preset if _preset in room3d.PRESETS else "Custom"
        st.session_state["w_view3d"] = bool(_url_cfg.get("v3d", 0))
        st.session_state["w_view3d_mode"] = {
            "wall": "Wall mount planner", "ideal": "Ideal positions (ceiling cables)",
        }.get(_url_cfg.get("v3d_mode"), "Truss planner")

# --- Parameter controls at the top ---
st.title("🌐 Ambisonic Dome Loudspeaker Layout Generator")
st.markdown(
    "Generate optimised loudspeaker layouts for ambisonic dome systems. "
    "Configure elevation rings, visualise the 3D layout and Hammer-Aitoff projection, "
    "plan speaker placement on a rectangular **truss**, or project positions onto **room walls and ceiling**. "
    "Export the layout as an IEM AllRADecoder-compatible JSON file or share the configuration via URL."
)

layout_title = st.text_input(
    "Layout Title", value="", placeholder="e.g. Concert Hall Dome — 24 ch",
    key="w_layout_title"
)
layout_description = st.text_area(
    "Description", value="", placeholder="Optional notes about this configuration...",
    key="w_layout_description", height=80
)

col1, col2, col3 = st.columns(3)
with col1:
    N_points = st.number_input("Target Speakers (for auto-distribution)", min_value=1, max_value=1000, value=23, step=1, key="w_n_points")
    _actual_total_placeholder = st.empty()
with col2:
    N_rings = st.number_input("Number of Elevation Rings", min_value=1, max_value=20, value=4, step=1, key="w_n_rings")
    Voice_of_God = st.checkbox("Include Voice of God", value=True, key="w_vog")
    Ring_below_horizon = st.checkbox("Add Ring Below Horizon", value=False, key="w_rbh")
with col3:
    dome_radius = st.number_input("Dome Radius (m)", min_value=0.1, max_value=500.0, value=3.0, step=0.5, key="w_dome_radius")
    listener_height = st.number_input("Listener Height (m)", min_value=0.0, max_value=50.0, value=1.3, step=0.1, key="w_listener_height")

_numbering_dir = st.selectbox(
    "Speaker Numbering Direction",
    ["Counter-clockwise", "Clockwise"],
    key="w_numdir",
    help="Order in which channel numbers are assigned around each ring. "
         "Counter-clockwise = increasing azimuth (towards the left); "
         "clockwise = decreasing azimuth (towards the right). "
         "Numbering always starts (channel 1) on the 0° elevation ring; any "
         "ring below the horizon is numbered last.",
)
clockwise = (_numbering_dir == "Clockwise")

# --- Ring configuration ---
st.subheader("🔧 Ring Configuration")

# Calculate default theta (elevation) values
# With VoG: last ring lands at 90° (zenith) and gets count=1 (the VoG speaker).
# Without VoG: use step = 90°/N_rings so rings space evenly below zenith
#   e.g. 3 rings → 0°, 30°, 60° instead of 0°, 45°, 90°
if Voice_of_God:
    default_theta_vals = np.linspace(np.pi/2, 0, N_rings)
else:
    step = (np.pi / 2) / N_rings
    default_theta_vals = np.linspace(np.pi/2, step, N_rings)

if Ring_below_horizon:
    theta_below = np.pi - default_theta_vals[1]
    default_theta_vals = np.insert(default_theta_vals, 0, theta_below)

# Normalize weights by sin(theta)
ring_weights = np.abs(np.sin(default_theta_vals))
default_ring_counts = np.round(ring_weights / ring_weights.sum() * N_points).astype(int)

if Voice_of_God:
    default_ring_counts[-1] = 1

diff = N_points - default_ring_counts.sum()
default_ring_counts[0] += diff

ring_point_counts = []
theta_vals = []
azimuth_offsets = []

r = dome_radius
stagger_offset = 0 if Ring_below_horizon else 1
cfg_key = f"N{N_points}_R{N_rings}_VoG{int(Voice_of_God)}_RBH{int(Ring_below_horizon)}_r{dome_radius}"
# Ring structure only (no speaker count / radius): planner settings keyed on this
# survive changes to the target speaker count and dome radius.
ring_struct_key = f"R{N_rings}_VoG{int(Voice_of_God)}_RBH{int(Ring_below_horizon)}"

# Apply an optimized layout requested on the previous run. This must happen
# before the ring widgets below are instantiated (Streamlit forbids writing a
# widget's session_state once the widget exists this run).
_pending_opt = st.session_state.pop("_pending_optimized", None)
if _pending_opt and _pending_opt.get("cfg_key") == cfg_key:
    for _i, (_el, _ct, _off) in enumerate(zip(
            _pending_opt["elevations"], _pending_opt["counts"], _pending_opt["offsets"])):
        st.session_state[f"elev_{_i}_{cfg_key}"] = float(_el)
        st.session_state[f"count_{_i}_{cfg_key}"] = int(_ct)
        st.session_state[f"az_offset_{_i}_{cfg_key}"] = float(_off)

_n_rings_total = len(default_theta_vals)
for _row_start in range(0, _n_rings_total, 5):
    _row_count = min(5, _n_rings_total - _row_start)
    _row_cols = st.columns(_row_count)
    for _ci, _col in enumerate(_row_cols):
        i = _row_start + _ci
        with _col:
            with st.container(border=True):
                st.markdown(f"**Ring {i+1}**")
                elev_deg = round(90 - np.degrees(default_theta_vals[i]), 2)
                elev_input = st.number_input(
                    "Elevation (°)", min_value=-90.0, max_value=90.0,
                    value=elev_deg, step=1.0, key=f"elev_{i}_{cfg_key}"
                )
                theta = np.radians(90 - elev_input)

                count_input = st.number_input(
                    "Speakers", min_value=0, value=int(default_ring_counts[i]),
                    step=1, key=f"count_{i}_{cfg_key}"
                )

                if elev_input >= 90.0:
                    default_az_offset = 0.0
                elif i % 2 == stagger_offset and count_input > 0:
                    default_az_offset = round(180.0 / count_input, 4)
                else:
                    default_az_offset = 0.0
                az_offset_input = st.number_input(
                    "Azimuth Offset (°)", min_value=-180.0, max_value=180.0,
                    value=default_az_offset, step=1.0, key=f"az_offset_{i}_{cfg_key}"
                )

                theta_vals.append(theta)
                ring_point_counts.append(count_input)
                azimuth_offsets.append(az_offset_input)

_actual_total = sum(ring_point_counts)
_actual_total_placeholder.metric("Actual Total Speakers", _actual_total,
    delta=int(_actual_total - N_points) if _actual_total != N_points else None)


def compute_ring_channels(counts, thetas, cw):
    """Assign channel numbers per ring.

    Numbering always starts (channel 1) with the 0°-elevation ring and proceeds
    outward/upward in the ring order; rings below the horizon are numbered last.
    Within each ring, ``cw=False`` numbers counter-clockwise (increasing
    azimuth) and ``cw=True`` clockwise, keeping the first speaker of each ring
    (at the azimuth offset) fixed and reversing the direction of the rest.
    """
    n = len(counts)
    elevs = [90.0 - np.degrees(t) for t in thetas]
    above = [i for i in range(n) if elevs[i] >= -1e-6]
    below = [i for i in range(n) if elevs[i] < -1e-6]
    order = above + below
    ring_ch = [[] for _ in range(n)]
    base = 1
    for i in order:
        M = int(counts[i])
        if M <= 0:
            continue
        if cw:
            ring_ch[i] = [base] + [base + (M - j) for j in range(1, M)]
        else:
            ring_ch[i] = [base + j for j in range(M)]
        base += M
    return ring_ch


ring_channels = compute_ring_channels(ring_point_counts, theta_vals, clockwise)

# --- Ring elevation optimizer ---
with st.expander("🔧 Optimize Ring Elevations"):
    st.caption(
        "Search ring elevations that flatten the energy distribution and maximise "
        "the energy vector rE for a chosen ambisonic order. Speaker counts follow "
        "from the elevations (Voice of God stays at 90°). Review the result and "
        "apply it to the ring configuration above."
    )
    _cur_els = [round(90 - np.degrees(t), 2) for t in theta_vals]
    _oc1, _oc2, _oc3 = st.columns(3)
    _opt_order = _oc1.selectbox(
        "Optimize for order", list(range(1, allrad.MAX_ORDER + 1)),
        index=int(st.session_state.get("w_dec_order", 5)) - 1, key="w_opt_order",
        format_func=lambda o: f"{o}th order")
    _opt_weights = _oc2.selectbox("Weights", ["maxrE", "inPhase", "none"], key="w_opt_weights")
    _opt_minel = _oc3.number_input(
        "Lowest ring elevation (°)", min_value=-60.0, max_value=80.0,
        value=float(min(_cur_els)), step=5.0, key=f"opt_minel_{cfg_key}")

    if st.button("🚀 Run optimization"):
        with st.spinner("Searching ring elevations…"):
            _opt = layout_tools.optimize_rings(
                int(N_points), len(theta_vals), bool(Voice_of_God), float(_opt_minel),
                int(_opt_order), _opt_weights, ring_below_horizon=bool(Ring_below_horizon))
        _opt.update({"cfg_key": cfg_key, "order": int(_opt_order),
                     "weights": _opt_weights, "min_el": float(_opt_minel)})
        st.session_state["_opt_result"] = _opt

    _opt = st.session_state.get("_opt_result")
    if _opt and _opt.get("cfg_key") == cfg_key:
        import pandas as pd
        # Fair before/after: score the CURRENT layout with the same surrogate.
        _cur_dirs = layout_tools.speaker_dirs(_cur_els, ring_point_counts, azimuth_offsets)
        if len(_cur_dirs) >= 4:
            _cur_q = layout_tools.analyze_layout(
                _cur_dirs, _opt["order"], _opt["weights"], _opt["min_el"])
        else:
            _cur_q = _opt["before"]
        _a = _opt["after"]
        st.dataframe(pd.DataFrame({
            "Metric": ["Energy fluctuation (dB)", "rE (mean)", "Localisation err max (°)"],
            "Current": [f"{_cur_q['energy_pp_db']:.2f}", f"{_cur_q['rE_mean']:.3f}",
                        f"{_cur_q['err_max_deg']:.1f}"],
            "Optimized": [f"{_a['energy_pp_db']:.2f}", f"{_a['rE_mean']:.3f}",
                          f"{_a['err_max_deg']:.1f}"],
        }), use_container_width=True, hide_index=True)
        st.caption("Surrogate metrics (max-rE sampling decoder). Calculate the "
                   "decoder after applying for the exact AllRAD figures.")
        st.write("**Suggested rings** (elevation° × speakers):  " +
                 ",  ".join(f"{e:g}° × {c}" for e, c in zip(_opt["elevations"], _opt["counts"])))
        if st.button("✅ Apply optimized layout"):
            # Defer the write to the next run, before the ring widgets exist.
            st.session_state["_pending_optimized"] = {
                "cfg_key": cfg_key,
                "elevations": _opt["elevations"],
                "counts": _opt["counts"],
                "offsets": _opt["offsets"],
            }
            st.session_state.pop("_opt_result", None)
            st.rerun()

# --- Core logic ---
spherical_coords = []
points = []

for i, (theta, M, az_offset) in enumerate(zip(theta_vals, ring_point_counts, azimuth_offsets)):
    if M == 0:
        continue

    phi_offset = np.radians(az_offset)
    phi_vals = np.linspace(0, 2 * np.pi, M, endpoint=False) + phi_offset
    for phi in phi_vals:
        x = r * np.sin(theta) * np.cos(phi)
        y = r * np.sin(theta) * np.sin(phi)
        z = r * np.cos(theta)
        points.append((x, y, z))

    for j, phi in enumerate(phi_vals):
        azimuth_deg = np.degrees(phi)
        if azimuth_deg > 180:
            azimuth_deg -= 360
        elevation_deg = 90 - np.degrees(theta)
        spherical_coords.append({
            "Azimuth": round(azimuth_deg, 2),
            "Elevation": round(elevation_deg, 2),
            "Radius": 1.0,
            "IsImaginary": False,
            "Channel": ring_channels[i][j],
            "Gain": 1.0
        })

points = np.array(points)

# Add imaginary speaker ("voice of hell") to close the convex hull below the
# layout. Gain 1.0 keeps the imaginary speaker's panned share redistributed to
# the surrounding real loudspeakers (the AllRAD kappa scheme) rather than
# discarded.
spherical_coords.append({
    "Azimuth": 0,
    "Elevation": -90,
    "Radius": 1.0,
    "IsImaginary": True,
    "Channel": len(spherical_coords) + 1,
    "Gain": 1.0
})

# --- Per-speaker position editor ---
# Build a config hash that changes whenever any ring parameter changes so that
# manual edits are automatically discarded when the ring layout is reconfigured.
import pandas as pd
_spk_config_str = cfg_key + f"|dir{int(clockwise)}|" + "|".join(
    f"{round(float(t),5)},{c},{round(float(a),4)}"
    for t, c, a in zip(theta_vals, ring_point_counts, azimuth_offsets)
)
_editor_key = "spk_editor_" + hashlib.md5(_spk_config_str.encode()).hexdigest()[:12]

# Maintain our own offset state so edits survive any widget interaction on the page
# (st.data_editor's internal session state can be silently re-initialized by Streamlit).
_offsets_state_key = f"_spk_offsets_{_editor_key}"
if _offsets_state_key not in st.session_state:
    # Ring config changed or first load — consume pending URL offsets if present.
    st.session_state[_offsets_state_key] = st.session_state.pop("_pending_spk_offsets", {})
_stored_offsets = st.session_state[_offsets_state_key]  # {channel: (daz, del)}

_auto_spk_list = [s for s in spherical_coords if not s["IsImaginary"]]

with st.expander("✏️ Speaker Position Offsets", expanded=False):
    st.caption("ΔAz and ΔEl are added to each speaker's auto-computed position. Resets when ring configuration changes.")
    if st.button("Reset all offsets to zero", key="reset_spk_offsets"):
        for _s in _auto_spk_list:
            _c = _s["Channel"]
            st.session_state[f"daz_{_c}_{_editor_key}"] = 0.0
            st.session_state[f"del_{_c}_{_editor_key}"] = 0.0
        st.session_state[_offsets_state_key] = {}
        st.rerun()

    # Group speakers by ring using ring_point_counts
    _delta_values = {}
    _daz_vals = {}
    _spk_idx = 0
    for _ring_i, (_ring_count, _ring_theta) in enumerate(zip(ring_point_counts, theta_vals)):
        if _ring_count == 0:
            continue
        _ring_spks = _auto_spk_list[_spk_idx: _spk_idx + _ring_count]
        _spk_idx += _ring_count
        _ring_el = round(90 - np.degrees(_ring_theta), 1)

        st.markdown(f"**Ring {_ring_i + 1} — El {_ring_el}°**")
        _label_w = 2
        _tcols = st.columns([_label_w] + [1] * _ring_count)

        # Ch header
        _tcols[0].markdown("**Ch**")
        for _i, _s in enumerate(_ring_spks):
            _tcols[_i + 1].markdown(f"**{_s['Channel']}**")

        # Az / El combined in one cell
        _tcols[0].write("Az / El (°)")
        for _i, _s in enumerate(_ring_spks):
            _tcols[_i + 1].write(f"{float(_s['Azimuth']):.1f} / {float(_s['Elevation']):.1f}")

        # ΔAz row
        _tcols[0].markdown("**ΔAz (°)**")
        for _i, _s in enumerate(_ring_spks):
            _c = _s["Channel"]
            _daz_vals[_c] = _tcols[_i + 1].number_input(
                "ΔAz", value=float(_stored_offsets.get(_c, (0.0, 0.0))[0]),
                min_value=-180.0, max_value=180.0,
                key=f"daz_{_c}_{_editor_key}", label_visibility="collapsed"
            )

        # ΔEl row
        _tcols[0].markdown("**ΔEl (°)**")
        for _i, _s in enumerate(_ring_spks):
            _c = _s["Channel"]
            _del = _tcols[_i + 1].number_input(
                "ΔEl", value=float(_stored_offsets.get(_c, (0.0, 0.0))[1]),
                min_value=-90.0, max_value=90.0,
                key=f"del_{_c}_{_editor_key}", label_visibility="collapsed"
            )
            _delta_values[_c] = (_daz_vals[_c], _del)

# Persist offsets back into our own state after every render.
st.session_state[_offsets_state_key] = _delta_values

# Rebuild spherical_coords and points applying the delta offsets.
# _edited_positions maps channel -> (final_az, final_el) for truss/wall planners.
_edited_positions = {}
_final_real = []
_final_pts = []
for _s in _auto_spk_list:
    _ch = _s["Channel"]
    _daz, _del = _delta_values.get(_ch, (0.0, 0.0))
    _az = max(-180.0, min(180.0, float(_s["Azimuth"]) + _daz))
    _el = max(-90.0,  min(90.0,  float(_s["Elevation"]) + _del))
    _edited_positions[_ch] = (_az, _el)
    _th = np.radians(90 - _el)
    _ph = np.radians(_az)
    _final_pts.append((r * np.sin(_th) * np.cos(_ph),
                       r * np.sin(_th) * np.sin(_ph),
                       r * np.cos(_th)))
    _final_real.append({"Azimuth": round(_az, 2), "Elevation": round(_el, 2),
                        "Radius": 1.0, "IsImaginary": False, "Channel": _ch, "Gain": 1.0})

# `points`/`indices` stay in ring (generation) order and are aligned with each
# other for the 3D plot; `spherical_coords` is sorted by channel for the tables
# and the JSON export.
indices = [str(_s["Channel"]) for _s in _final_real]
points = np.array(_final_pts) if _final_pts else np.zeros((0, 3))
spherical_coords = sorted(_final_real, key=lambda s: s["Channel"]) + \
    [s for s in spherical_coords if s["IsImaginary"]]

# Sphere mesh
u = np.linspace(0, np.pi, 50)
v = np.linspace(0, 2 * np.pi, 50)
u, v = np.meshgrid(u, v)
xs = r * np.sin(u) * np.cos(v)
ys = r * np.sin(u) * np.sin(v)
zs = r * np.cos(u)

# --- Plotting ---
fig = go.Figure()

fig.add_trace(go.Scatter3d(
    x=points[:, 0],
    y=points[:, 1],
    z=points[:, 2],
    mode='markers+text',
    marker=dict(size=4, color='red'),
    text=indices,
    textposition='top center',
    textfont=dict(color='#111111', size=13, family='Arial Black'),
    name="Distributed Points"
))

fig.add_trace(go.Surface(
    x=xs,
    y=ys,
    z=zs,
    showscale=False,
    opacity=0.3,
    colorscale='Greys',
    name="Sphere"
))

scale = r * 1.1
fig.update_layout(
    scene=dict(
        aspectmode='manual',
        aspectratio=dict(x=1, y=1, z=1),
        xaxis=dict(range=[-scale, scale], title='X (m)  − back / + front'),
        yaxis=dict(range=[-scale, scale], title='Y (m)  − right / + left'),
        zaxis=dict(range=[-scale, scale], title='Z (m)')
    ),
    margin=dict(l=0, r=0, b=0, t=0),
    title="Points Distributed on Full Sphere with Indices",
    scene_camera=dict(eye=dict(x=1.8, y=0, z=0.5))
)

azimuths = [spk["Azimuth"] for spk in spherical_coords if not spk["IsImaginary"]]
elevations = [spk["Elevation"] for spk in spherical_coords if not spk["IsImaginary"]]
labels = [str(spk["Channel"]) for spk in spherical_coords if not spk["IsImaginary"]]

# Cut the map off below the lowest loudspeaker: an empty lower hemisphere
# only wastes space. The same cut is used for the energy plot further down.
_map_floor = hammer.lat_floor(elevations)
fig2 = hammer.layout_figure(azimuths, elevations, labels, floor_deg=_map_floor)

col_3d, col_moll = st.columns(2)
with col_3d:
    st.subheader("🌐 3D View")
    _m3d_cams = st.columns(6)
    for _vi, (_vn, _vx, _vy, _vz) in enumerate([
        ("3D", 1.8, 0, 0.5), ("Top", 0, 0, 2.5),
        ("Front", 2.5, 0, 0.3), ("Back", -2.5, 0, 0.3),
        ("Left", 0, 2.5, 0.3), ("Right", 0, -2.5, 0.3),
    ]):
        if _m3d_cams[_vi].button(_vn, key=f"main_cam_{_vn}", use_container_width=True):
            st.session_state["main_3d_camera"] = dict(eye=dict(x=_vx, y=_vy, z=_vz))
    fig.update_layout(
        scene_camera=st.session_state.get("main_3d_camera", dict(eye=dict(x=1.8, y=0, z=0.5)))
    )
    st.plotly_chart(fig, use_container_width=True)
with col_moll:
    st.subheader("🌍 Hammer-Aitoff Projection")
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Equal-area projection as used by the IEM AllRADecoder — 0° azimuth in the "
        "centre, left loudspeakers on the left."
        + ("" if _map_floor <= -90 else
           f" The map is cut off at {_map_floor:.0f}° elevation as no loudspeakers are placed below.")
    )

# --- Expandable section: Loudspeaker Coordinates ---
with st.expander("📍 Show Loudspeaker Coordinates (Channel, Azimuth, Elevation, x, y, z)"):
    st.write("All angles are in degrees. Coordinates are in a unit sphere (radius = 1.0).")

    import pandas as pd
    coord_table = pd.DataFrame([
        {
            "Channel": spk["Channel"],
            "Azimuth (°)": spk["Azimuth"],
            "Elevation (°)": spk["Elevation"],
            "x": round(np.cos(np.radians(spk["Azimuth"])) * np.cos(np.radians(spk["Elevation"])), 6),
            "y": round(np.sin(np.radians(spk["Azimuth"])) * np.cos(np.radians(spk["Elevation"])), 6),
            "z": round(np.sin(np.radians(spk["Elevation"])), 6),
            "Imaginary": spk["IsImaginary"]
        }
        for spk in spherical_coords
    ])

    st.dataframe(coord_table, use_container_width=True, hide_index=True)


_ORIGIN_OPTS = ["Center", "Front Left", "Front Right", "Rear Left", "Rear Right"]

with st.expander("🏗️ Truss Planner",
                  expanded=st.session_state.pop("_truss_exp_init", st.session_state.get("truss_expander", False))):
    # --- Truss Configuration ---
    st.subheader("🏗️ Truss Configuration")
    truss_widths = []
    truss_depths = []
    truss_heights = []
    truss_ring_visible = []
    truss_cables = []   # per ring: speakers hang on cables below the truss
    st.caption(
        "**Hang on cables**: the truss stays at its height (e.g. near the ceiling) and each "
        "speaker is suspended below it at the height that gives its ideal elevation.")
    # Manually edited truss dimensions per ring index: {i: {"tw"|"td"|"th": value}}.
    # Truss widgets are re-created whenever their defaults change (speaker count,
    # radius, ring elevation); a new widget is seeded with the manual edit from
    # here. The widget's own arguments must stay fixed while it is being edited
    # (Streamlit derives its identity from them), so the edit is seeded through
    # session state rather than passed as value=.
    _truss_overrides = st.session_state.setdefault(f"_truss_overrides_{ring_struct_key}", {})

    for _row_start in range(0, len(theta_vals), 5):
        _row_count = min(5, len(theta_vals) - _row_start)
        _row_cols = st.columns(_row_count)
        for _ci, _col in enumerate(_row_cols):
            i = _row_start + _ci
            theta = theta_vals[i]
            with _col:
                with st.container(border=True):
                    st.markdown(f"**Ring {i+1}**")
                    default_w = round(float(2 * np.sin(theta) * r), 4)
                    # Rings below the horizon can project below the floor; clamp the
                    # default height to floor level so it satisfies min_value=0.0.
                    default_h = max(0.0, round(float(np.cos(theta) * r) + listener_height, 4))
                    _ovr = _truss_overrides.setdefault(i, {})
                    _tw_max = float(r * 20)
                    _th_max = float(r * 4 + listener_height)
                    _tkeys = {
                        "tw": f"tw_{i}_{cfg_key}_{default_w}",
                        "td": f"td_{i}_{cfg_key}_{default_w}",
                        "th": f"th_{i}_{cfg_key}_{listener_height}_{default_h}",
                    }
                    for _fk, _fmax in (("tw", _tw_max), ("td", _tw_max), ("th", _th_max)):
                        if _fk in _ovr and _tkeys[_fk] not in st.session_state:
                            st.session_state[_tkeys[_fk]] = min(_ovr[_fk], _fmax)
                    tw = st.number_input("Width (m)", min_value=0.0, max_value=_tw_max,
                        value=default_w, step=float(r * 0.1), key=_tkeys["tw"])
                    td = st.number_input("Depth (m)", min_value=0.0, max_value=_tw_max,
                        value=default_w, step=float(r * 0.1), key=_tkeys["td"])
                    th = st.number_input("Height (m, above floor)", min_value=0.0, max_value=_th_max,
                        value=default_h, step=float(r * 0.05), key=_tkeys["th"])
                    for _fk, _fv, _fd in (("tw", tw, default_w), ("td", td, default_w), ("th", th, default_h)):
                        if abs(_fv - _fd) > 1e-6:
                            _ovr[_fk] = float(_fv)
                        else:
                            _ovr.pop(_fk, None)
                    truss_widths.append(tw)
                    truss_depths.append(td)
                    truss_heights.append(th)
                    truss_cables.append(st.checkbox(
                        "Hang on cables", value=False, key=f"tcab_{i}_{ring_struct_key}",
                        help="Suspend this ring's speakers below the truss so they sit at "
                             "their ideal elevation. The truss must be at or above that height."
                    ))
                    truss_ring_visible.append(st.checkbox(
                        "Show", value=True, key=f"truss_show_{i}_{ring_struct_key}"
                    ))

    # Compute projected positions per ring
    ring_orig_pts = []
    ring_proj_pts = []
    ring_channels_list = []
    projected_elevations_all = []
    projected_x_all = []
    projected_y_all = []
    projected_z_all = []   # absolute height above floor = pz + listener_height
    orig_elevations_for_table = []
    orig_azimuths_for_table = []
    orig_channels_for_table = []
    ring_idx_for_table = []
    cable_lengths_all = []   # truss height − speaker height (0 when mounted on the truss)
    cable_too_low = []       # channels whose ideal height lies above the truss

    for i, (theta, M, az_offset, tw, td, th) in enumerate(
            zip(theta_vals, ring_point_counts, azimuth_offsets, truss_widths, truss_depths, truss_heights)):
        if M == 0:
            ring_orig_pts.append([])
            ring_proj_pts.append([])
            ring_channels_list.append([])
            continue

        phi_offset = np.radians(az_offset)
        phi_vals = np.linspace(0, 2 * np.pi, M, endpoint=False) + phi_offset
        half_w = tw / 2
        half_d = td / 2
        eps = 1e-9

        orig_ring, proj_ring, channels_ring = [], [], []

        for j, phi in enumerate(phi_vals):
            _ch_j = ring_channels[i][j]
            # Apply per-speaker position override if present
            if _ch_j in _edited_positions:
                _az_ov, _el_ov = _edited_positions[_ch_j]
                _theta_ov = np.radians(90 - _el_ov)
                _phi_ov = np.radians(_az_ov)
            else:
                _theta_ov, _phi_ov = theta, phi

            orig_ring.append((
                float(r * np.sin(_theta_ov) * np.cos(_phi_ov)),
                float(r * np.sin(_theta_ov) * np.sin(_phi_ov)),
                float(r * np.cos(_theta_ov))
            ))

            az_deg = np.degrees(_phi_ov)
            if az_deg > 180:
                az_deg -= 360
            orig_azimuths_for_table.append(round(float(az_deg), 2))
            orig_elevations_for_table.append(round(float(90 - np.degrees(_theta_ov)), 2))
            orig_channels_for_table.append(_ch_j)
            ring_idx_for_table.append(i)

            cp, sp = np.cos(_phi_ov), np.sin(_phi_ov)
            # th is floor-relative; height above listener = th - listener_height
            _th_rel = th - listener_height
            if half_w < eps and half_d < eps:
                t = 0.0
                px, py, pz = 0.0, 0.0, float(th)
                proj_elev = 90.0
            else:
                t = min(half_d / max(abs(cp), eps), half_w / max(abs(sp), eps))
                px, py, pz = float(t * cp), float(t * sp), float(th)
                proj_elev = float(np.degrees(np.arctan2(_th_rel, t)))

            if truss_cables[i]:
                # Height at which the speaker, hanging straight below its truss
                # point, is seen under its ideal elevation. Directly overhead any
                # height gives 90°, so use the dome height there.
                if t < eps:
                    _z_ideal = listener_height + float(r * np.cos(_theta_ov))
                else:
                    _z_ideal = listener_height + t * float(np.tan(np.pi / 2 - _theta_ov))
                if _z_ideal > th + 1e-6:
                    cable_too_low.append(_ch_j)
                pz = float(min(th, max(0.0, _z_ideal)))
                if t >= eps:
                    proj_elev = float(np.degrees(np.arctan2(pz - listener_height, t)))
            cable_lengths_all.append(round(float(th) - pz, 3))

            proj_ring.append((px, py, pz))
            projected_elevations_all.append(proj_elev)
            projected_x_all.append(round(px, 3))
            projected_y_all.append(round(py, 3))
            projected_z_all.append(round(pz, 3))
            channels_ring.append(_ch_j)

        ring_orig_pts.append(orig_ring)
        ring_proj_pts.append(proj_ring)
        ring_channels_list.append(channels_ring)

    # Coordinate origin selector
    _vis_truss_w = [tw for tw, vis in zip(truss_widths, truss_ring_visible) if vis]
    _vis_truss_d = [td for td, vis in zip(truss_depths, truss_ring_visible) if vis]
    _t_max_W2 = max((_w / 2 for _w in _vis_truss_w), default=0.0)
    _t_max_D2 = max((_d / 2 for _d in _vis_truss_d), default=0.0)
    _t_origin = st.selectbox("Coordinate Origin", _ORIGIN_OPTS, key="truss_origin")
    _t_ox, _t_oy = {
        "Center":      (0.0,       0.0),
        "Front Left":  (_t_max_D2,  _t_max_W2),
        "Front Right": (_t_max_D2, -_t_max_W2),
        "Rear Left":   (-_t_max_D2,  _t_max_W2),
        "Rear Right":  (-_t_max_D2, -_t_max_W2),
    }[_t_origin]

    # Truss 3D visualisation
    ring_colors = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4',
                   '#42d4f4', '#f032e6', '#bfef45', '#469990', '#dcbeff']

    fig_truss = go.Figure()

    fig_truss.add_trace(go.Surface(
        x=xs - _t_ox, y=ys - _t_oy, z=zs + listener_height,
        showscale=False, opacity=0.1,
        colorscale='Greys', name="Sphere", hoverinfo='skip'
    ))

    for i, (tw, td, th, orig_ring, proj_ring, ch_ring) in enumerate(
            zip(truss_widths, truss_depths, truss_heights, ring_orig_pts, ring_proj_pts, ring_channels_list)):
        if not orig_ring:
            continue
        if not truss_ring_visible[i]:
            continue
        color = ring_colors[i % len(ring_colors)]
        W2, D2 = tw / 2, td / 2

        # Original sphere positions — open circles, same ring color
        fig_truss.add_trace(go.Scatter3d(
            x=[p[0] - _t_ox for p in orig_ring], y=[p[1] - _t_oy for p in orig_ring],
            z=[p[2] + listener_height for p in orig_ring],
            mode='markers',
            marker=dict(size=6, color='white', opacity=0.9,
                        line=dict(color=color, width=2), symbol='circle'),
            name=f"Ring {i+1} Original"
        ))

        fig_truss.add_trace(go.Scatter3d(
            x=[-D2 - _t_ox,  D2 - _t_ox,  D2 - _t_ox, -D2 - _t_ox, -D2 - _t_ox],
            y=[-W2 - _t_oy, -W2 - _t_oy,  W2 - _t_oy,  W2 - _t_oy, -W2 - _t_oy],
            z=[ th,  th,  th,  th,  th],
            mode='lines', line=dict(color=color, width=4),
            name=f"Ring {i+1} Truss"
        ))

        line_x, line_y, line_z = [], [], []
        for orig, proj in zip(orig_ring, proj_ring):
            line_x += [orig[0] - _t_ox, proj[0] - _t_ox, None]
            line_y += [orig[1] - _t_oy, proj[1] - _t_oy, None]
            line_z += [orig[2] + listener_height, proj[2], None]
        fig_truss.add_trace(go.Scatter3d(
            x=line_x, y=line_y, z=line_z, mode='lines',
            line=dict(color=color, width=1, dash='dot'),
            showlegend=False, hoverinfo='skip'
        ))

        if truss_cables[i]:
            cab_x, cab_y, cab_z = [], [], []
            for proj in proj_ring:
                cab_x += [proj[0] - _t_ox, proj[0] - _t_ox, None]
                cab_y += [proj[1] - _t_oy, proj[1] - _t_oy, None]
                cab_z += [th, proj[2], None]
            fig_truss.add_trace(go.Scatter3d(
                x=cab_x, y=cab_y, z=cab_z, mode='lines',
                line=dict(color=color, width=2),
                showlegend=False, hoverinfo='skip'
            ))

        fig_truss.add_trace(go.Scatter3d(
            x=[p[0] - _t_ox for p in proj_ring], y=[p[1] - _t_oy for p in proj_ring],
            z=[p[2] for p in proj_ring],
            mode='markers+text', marker=dict(size=5, color=color),
            text=[str(c) for c in ch_ring], textposition='top center',
            textfont=dict(color='#111111', size=13, family='Arial Black'),
            name=f"Ring {i+1} Projected"
        ))

    max_half = max((max(tw, td) / 2 for tw, td in zip(truss_widths, truss_depths) if max(tw, td) > 0), default=1.0)
    scale_truss_xy = max(r * 1.1, max_half + 0.1)
    max_th_afl = max(truss_heights, default=listener_height)
    scale_truss_z = max(r * 1.1 + listener_height, max_th_afl + 0.1)
    fig_truss.update_layout(
        scene=dict(
            aspectmode='manual', aspectratio=dict(x=1, y=1, z=scale_truss_z / (2 * scale_truss_xy)),
            xaxis=dict(range=[-scale_truss_xy - _t_ox, scale_truss_xy - _t_ox], title='X (m)  − back / + front'),
            yaxis=dict(range=[-scale_truss_xy - _t_oy, scale_truss_xy - _t_oy], title='Y (m)  − right / + left'),
            zaxis=dict(range=[0, scale_truss_z], title='Z (m, above floor)')
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        title="Speaker Projection: Sphere → Truss",
        scene_camera=dict(eye=dict(x=1.8, y=0, z=0.5)),
        legend=dict(yanchor="top", y=0.85, xanchor="right", x=1.0)
    )

    import pandas as pd
    elev_rows = []
    _any_cables = any(c and v and n > 0 for c, v, n in
                      zip(truss_cables, truss_ring_visible, ring_point_counts))
    for ch, az, orig_el, proj_el, px, py, pz, _ri, _cab in zip(
            orig_channels_for_table, orig_azimuths_for_table,
            orig_elevations_for_table, projected_elevations_all,
            projected_x_all, projected_y_all, projected_z_all, ring_idx_for_table,
            cable_lengths_all):
        if not truss_ring_visible[_ri]:
            continue
        delta = round(proj_el - orig_el, 2)
        elev_rows.append({
            "Ch": ch, "Ring": _ri + 1, "Az (°)": az,
            "Orig Elev (°)": orig_el,
            "Proj Elev (°)": round(proj_el, 2),
            "Δ Elev (°)": delta,
            "x (m)": round(px - _t_ox, 3),
            "y (m)": round(py - _t_oy, 3),
            "z (m)": pz,
        })
        if _any_cables:
            elev_rows[-1]["Truss z (m)"] = round(float(truss_heights[_ri]), 3)
            elev_rows[-1]["Cable (m)"] = _cab
    elev_df = pd.DataFrame(elev_rows)

    def highlight_large_delta(row):
        color = 'background-color: #c0392b; color: #ffffff' if abs(row["Δ Elev (°)"]) > 5 else ''
        return [color] * len(row)

    st.subheader("🏗️ Truss Projection")
    col_tv, col_2d_truss = st.columns(2)
    with col_tv:
        _tv_cams = st.columns(6)
        for _vi, (_vn, _vx, _vy, _vz) in enumerate([
            ("3D", 1.8, 0, 0.5), ("Top", 0, 0, 2.5),
            ("Front", 2.5, 0, 0.3), ("Back", -2.5, 0, 0.3),
            ("Left", 0, 2.5, 0.3), ("Right", 0, -2.5, 0.3),
        ]):
            if _tv_cams[_vi].button(_vn, key=f"truss_cam_{_vn}", use_container_width=True):
                st.session_state["truss_3d_camera"] = dict(eye=dict(x=_vx, y=_vy, z=_vz))
        fig_truss.update_layout(
            scene_camera=st.session_state.get("truss_3d_camera", dict(eye=dict(x=1.8, y=0, z=0.5)))
        )
        st.plotly_chart(fig_truss, use_container_width=True)
    with col_2d_truss:
        _t2d_view = st.selectbox("2D View", ["Front", "Side", "Top"], index=2,
                                 key="truss_2d_view")
        fig_truss_2d = go.Figure()
        _grid = dict(showgrid=True, gridcolor='rgba(128,128,128,0.25)', gridwidth=1, dtick=1)
        _tfont = dict(color='#111111', size=13, family='Arial Black')

        def _tpos2d(dx, dy):
            """Map screen-space direction from listener to a Plotly textposition."""
            if abs(dx) < 1e-9 and abs(dy) < 1e-9:
                return 'top center'
            a = float(np.degrees(np.arctan2(dy, dx)))
            if   -22.5 <= a <=  22.5: return 'middle right'
            elif  22.5 <  a <=  67.5: return 'top right'
            elif  67.5 <  a <= 112.5: return 'top center'
            elif 112.5 <  a <= 157.5: return 'top left'
            elif a >  157.5 or a < -157.5: return 'middle left'
            elif -157.5 <= a < -112.5: return 'bottom left'
            elif -112.5 <= a <  -67.5: return 'bottom center'
            else:                      return 'bottom right'

        # Listener marker
        if _t2d_view == "Front":
            _t2d_lx, _t2d_ly = -_t_oy, listener_height
        elif _t2d_view == "Side":
            _t2d_lx, _t2d_ly = -_t_ox, listener_height
        else:
            _t2d_lx, _t2d_ly = -_t_oy, -_t_ox
        fig_truss_2d.add_trace(go.Scatter(
            x=[_t2d_lx], y=[_t2d_ly], mode='markers',
            marker=dict(size=10, color='white', symbol='cross',
                        line=dict(color='grey', width=2)),
            cliponaxis=False, name='Listener'))
        for _ri2, (tw2, td2, th2, proj2, ch2) in enumerate(
                zip(truss_widths, truss_depths, truss_heights,
                    ring_proj_pts, ring_channels_list)):
            if not proj2 or not truss_ring_visible[_ri2]:
                continue
            _c2 = ring_colors[_ri2 % len(ring_colors)]
            W22, D22 = tw2 / 2, td2 / 2
            _px2 = [p[0] - _t_ox for p in proj2]
            _py2 = [p[1] - _t_oy for p in proj2]
            _pz2 = [p[2] for p in proj2]
            _ct2 = [str(c) for c in ch2]
            def _altpos(horiz_vals, invert=False):
                """Alternate top/bottom per speaker; left/right from horizontal sign."""
                out = []
                for j, v in enumerate(horiz_vals):
                    vert = 'top' if j % 2 == 0 else 'bottom'
                    if invert:
                        side = ' left' if v > 0.05 else (' right' if v < -0.05 else ' center')
                    else:
                        side = ' right' if v > 0.05 else (' left' if v < -0.05 else ' center')
                    out.append(vert + side)
                return out

            def _add_cables_2d(horiz_vals):
                """Vertical cable lines from the truss down to each suspended speaker."""
                if not truss_cables[_ri2]:
                    return
                _cx, _cy = [], []
                for _h, _z in zip(horiz_vals, _pz2):
                    _cx += [_h, _h, None]
                    _cy += [th2, _z, None]
                fig_truss_2d.add_trace(go.Scatter(
                    x=_cx, y=_cy, mode='lines', line=dict(color=_c2, width=1),
                    showlegend=False, hoverinfo='skip'))

            if _t2d_view == "Front":
                # Y axis inverted: positive Y appears on LEFT of screen
                _tpos = _altpos(_py2, invert=True)
                fig_truss_2d.add_trace(go.Scatter(
                    x=[-W22 - _t_oy, W22 - _t_oy], y=[th2, th2],
                    mode='lines', line=dict(color=_c2, width=3),
                    name=f"Ring {_ri2+1}"))
                _add_cables_2d(_py2)
                fig_truss_2d.add_trace(go.Scatter(
                    x=_py2, y=_pz2, mode='markers+text',
                    text=_ct2, textposition=_tpos, textfont=_tfont,
                    marker=dict(size=7, color=_c2), cliponaxis=False, showlegend=False))
            elif _t2d_view == "Side":
                # X axis not inverted: positive X appears on RIGHT of screen
                _tpos = _altpos(_px2, invert=False)
                fig_truss_2d.add_trace(go.Scatter(
                    x=[-D22 - _t_ox, D22 - _t_ox], y=[th2, th2],
                    mode='lines', line=dict(color=_c2, width=3),
                    name=f"Ring {_ri2+1}"))
                _add_cables_2d(_px2)
                fig_truss_2d.add_trace(go.Scatter(
                    x=_px2, y=_pz2, mode='markers+text',
                    text=_ct2, textposition=_tpos, textfont=_tfont,
                    marker=dict(size=7, color=_c2), cliponaxis=False, showlegend=False))
            else:  # Top
                # screen: x = −py (Y inverted), y = px (front = up)
                _tpos = [_tpos2d(-py, px) for py, px in zip(_py2, _px2)]
                fig_truss_2d.add_trace(go.Scatter(
                    x=[-W22 - _t_oy, W22 - _t_oy, W22 - _t_oy, -W22 - _t_oy, -W22 - _t_oy],
                    y=[-D22 - _t_ox, -D22 - _t_ox, D22 - _t_ox, D22 - _t_ox, -D22 - _t_ox],
                    mode='lines', line=dict(color=_c2, width=3),
                    name=f"Ring {_ri2+1}"))
                fig_truss_2d.add_trace(go.Scatter(
                    x=_py2, y=_px2, mode='markers+text',
                    text=_ct2, textposition=_tpos, textfont=_tfont,
                    marker=dict(size=7, color=_c2), cliponaxis=False, showlegend=False))
        if _t2d_view == "Front":
            fig_truss_2d.update_xaxes(title_text="Y (m) + left / − right",
                autorange='reversed', **_grid)
            fig_truss_2d.update_yaxes(title_text="Z (m, above floor)",
                scaleanchor="x", scaleratio=1, **_grid)
        elif _t2d_view == "Side":
            fig_truss_2d.update_xaxes(title_text="X (m) − back / + front",
                **_grid)
            fig_truss_2d.update_yaxes(title_text="Z (m, above floor)",
                scaleanchor="x", scaleratio=1, **_grid)
        else:  # Top
            fig_truss_2d.update_xaxes(title_text="Y (m) + left / − right",
                autorange='reversed', **_grid)
            fig_truss_2d.update_yaxes(title_text="X (m) − back / + front",
                scaleanchor="x", scaleratio=1, **_grid)
        fig_truss_2d.update_layout(
            height=500, margin=dict(l=0, r=10, b=0, t=10),
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=1.0),
            uirevision=_t2d_view,
        )
        st.plotly_chart(fig_truss_2d, use_container_width=True)

        # CAD export of the selected 2D view (metres, origin as selected above)
        _t_lines, _t_spks, _t_colors = [], [], {}
        for _ri3, (tw3, td3, th3, proj3, ch3) in enumerate(
                zip(truss_widths, truss_depths, truss_heights,
                    ring_proj_pts, ring_channels_list)):
            if not proj3 or not truss_ring_visible[_ri3]:
                continue
            _tl, _sl = f"Truss ring {_ri3+1}", f"Speakers ring {_ri3+1}"
            _t_colors[_tl] = _t_colors[_sl] = ring_colors[_ri3 % len(ring_colors)]
            W3, D3 = tw3 / 2, td3 / 2
            if _t2d_view == "Top":
                _corners = [(-D3, -W3), (-D3, W3), (D3, W3), (D3, -W3)]
                _t_lines.append((_tl, [cad_export.project("Top", x - _t_ox, y - _t_oy, th3)
                                       for x, y in _corners], True))
            elif _t2d_view == "Front":
                _t_lines.append((_tl, [(-(W3 - _t_oy), th3), (-(-W3 - _t_oy), th3)], False))
            else:
                _t_lines.append((_tl, [(-D3 - _t_ox, th3), (D3 - _t_ox, th3)], False))
            for (px3, py3, pz3), c3 in zip(proj3, ch3):
                if truss_cables[_ri3] and _t2d_view != "Top" and th3 - pz3 > 1e-6:
                    _cl = f"Cables ring {_ri3+1}"
                    _t_colors[_cl] = _t_colors[_tl]
                    _t_lines.append((_cl, [
                        cad_export.project(_t2d_view, px3 - _t_ox, py3 - _t_oy, th3),
                        cad_export.project(_t2d_view, px3 - _t_ox, py3 - _t_oy, pz3)], False))
                _t_spks.append((_sl, cad_export.project(_t2d_view, px3 - _t_ox, py3 - _t_oy, pz3), c3))
        _t_dxf = cad_export.build_dxf(
            _t_lines, _t_spks,
            cad_export.project(_t2d_view, -_t_ox, -_t_oy, listener_height), _t_colors)
        _tdl1, _tdl2 = st.columns(2)
        _tdl1.download_button(
            f"⬇️ DXF ({_t2d_view} view)", _t_dxf,
            file_name=f"truss_{_t2d_view.lower()}.dxf", mime="application/dxf",
            use_container_width=True, key="truss_dxf",
            help="2D drawing in metres at 1:1 for overlaying onto a CAD plan. "
                 "Drawing origin = selected Coordinate Origin.")
        _tdl2.download_button(
            "⬇️ CSV (positions)", elev_df.to_csv(index=False).encode("utf-8"),
            file_name="truss_positions.csv", mime="text/csv",
            use_container_width=True, key="truss_csv")
    if cable_too_low:
        st.warning(
            "Truss too low for the ideal elevation of channel(s) "
            + ", ".join(str(c) for c in sorted(cable_too_low))
            + " — these speakers are placed directly on the truss. Raise the truss or reduce its width/depth.")
    st.markdown("**Elevation Changes (Sphere → Truss)**")
    st.dataframe(
        elev_df.style.apply(highlight_large_delta, axis=1),
        use_container_width=True, hide_index=True
    )


with st.expander("🏠 Wall Mount Planner",
                  expanded=st.session_state.pop("_wall_exp_init", st.session_state.get("wall_expander", False))):
    # --- Wall Mount Planner ---
    st.subheader("🏠 Wall Mount Planner")

    col_rw, col_rl, col_rh = st.columns(3)
    with col_rw:
        room_width = st.number_input("Room Width (m)", min_value=0.1, max_value=500.0, value=10.0, step=0.5, key="w_room_w")
    with col_rl:
        room_length = st.number_input("Room Length (m)", min_value=0.1, max_value=500.0, value=10.0, step=0.5, key="w_room_l")
    with col_rh:
        room_height = st.number_input("Room Height (m)", min_value=0.1, max_value=100.0, value=5.0, step=0.5, key="w_room_h")

    _wall_vis_rings = [(i, c) for i, c in enumerate(ring_point_counts) if c > 0]
    wall_ring_visible = [True] * len(theta_vals)
    if _wall_vis_rings:
        st.markdown("**Ring Visibility**")
        _wvcols = st.columns(min(len(_wall_vis_rings), 5))
        for _wci, (i, _) in enumerate(_wall_vis_rings):
            wall_ring_visible[i] = _wvcols[_wci % 5].checkbox(
                f"Ring {i+1}", value=True, key=f"wall_show_{i}_{ring_struct_key}"
            )

    # Adjusted frame: dome center (listening position) at origin, z up
    half_rw  = room_width  / 2
    half_rl  = room_length / 2
    z_ceil   = room_height - listener_height
    z_floor  = -listener_height

    _w_origin = st.selectbox("Coordinate Origin", _ORIGIN_OPTS, key="wall_origin")
    _w_ox, _w_oy = {
        "Center":      (0.0,      0.0),
        "Front Left":  (half_rl,  half_rw),
        "Front Right": (half_rl, -half_rw),
        "Rear Left":   (-half_rl,  half_rw),
        "Rear Right":  (-half_rl, -half_rw),
    }[_w_origin]

    SURFACE_NAMES = {
        'x+': 'Front wall', 'x-': 'Back wall',
        'y+': 'Left wall',  'y-': 'Right wall',
        'z+': 'Ceiling',    'z-': 'Floor',
    }
    SURFACE_COLORS = {
        'x+': '#e6194b', 'x-': '#4363d8',
        'y+': '#3cb44b', 'y-': '#f58231',
        'z+': '#911eb4', 'z-': '#808080',
    }

    # Compute mount positions for each speaker
    wall_data = []
    _eps = 1e-9

    for i, (theta, M, az_offset) in enumerate(zip(theta_vals, ring_point_counts, azimuth_offsets)):
        if M == 0:
            continue
        phi_offset = np.radians(az_offset)
        phi_vals = np.linspace(0, 2 * np.pi, M, endpoint=False) + phi_offset

        for j, phi in enumerate(phi_vals):
            _ch_wj = ring_channels[i][j]
            # Apply per-speaker position override if present
            if _ch_wj in _edited_positions:
                _az_ov, _el_ov = _edited_positions[_ch_wj]
                _theta_ov = np.radians(90 - _el_ov)
                _phi_ov = np.radians(_az_ov)
            else:
                _theta_ov, _phi_ov = theta, phi

            dx = float(np.sin(_theta_ov) * np.cos(_phi_ov))
            dy = float(np.sin(_theta_ov) * np.sin(_phi_ov))
            dz = float(np.cos(_theta_ov))

            candidates = []
            if abs(dx) > _eps:
                candidates.append((half_rl / abs(dx), 'x+' if dx > 0 else 'x-'))
            if abs(dy) > _eps:
                candidates.append((half_rw / abs(dy), 'y+' if dy > 0 else 'y-'))
            if dz > _eps:
                t = z_ceil / dz
                if t > 0:
                    candidates.append((t, 'z+'))
            elif dz < -_eps:
                t = z_floor / dz
                if t > 0:
                    candidates.append((t, 'z-'))

            if not candidates:
                continue

            t_min, surface = min(candidates, key=lambda c: c[0])
            px, py, pz = t_min * dx, t_min * dy, t_min * dz

            az_deg = float(np.degrees(_phi_ov))
            if az_deg > 180:
                az_deg -= 360

            wall_data.append({
                "channel":        _ch_wj,
                "ring_index":     i,
                "surface":        surface,
                "surface_name":   SURFACE_NAMES[surface],
                "color":          SURFACE_COLORS[surface],
                "x":              round(px, 3),
                "y":              round(py, 3),
                "z":              round(pz, 3),
                "h_above_floor":  round(pz + listener_height, 3),
                "azimuth":        round(az_deg, 2),
                "elevation":      round(float(90 - np.degrees(_theta_ov)), 2),
            })

    # Build wall mount table before columns
    import pandas as pd
    wall_df = pd.DataFrame([{
        "Ch":                     d["channel"],
        "Ring":                   d["ring_index"] + 1,
        "Surface":                d["surface_name"],
        "x (m)":                  round(d["x"] - _w_ox, 3),
        "y (m)":                  round(d["y"] - _w_oy, 3),
        "Height (m)":             d["h_above_floor"],
        "Az (°)":                 d["azimuth"],
        "Elev (°)":               d["elevation"],
    } for d in wall_data if wall_ring_visible[d["ring_index"]]])

    # 3D visualisation
    st.subheader("🏠 Wall Mount Projection")

    def _box_edges(x0, x1, y0, y1, z0, z1):
        bx, by, bz = [], [], []
        for ex, ey, ez in [
            ([x0,x1],[y0,y0],[z0,z0]), ([x1,x1],[y0,y1],[z0,z0]),
            ([x1,x0],[y1,y1],[z0,z0]), ([x0,x0],[y1,y0],[z0,z0]),
            ([x0,x1],[y0,y0],[z1,z1]), ([x1,x1],[y0,y1],[z1,z1]),
            ([x1,x0],[y1,y1],[z1,z1]), ([x0,x0],[y1,y0],[z1,z1]),
            ([x0,x0],[y0,y0],[z0,z1]), ([x1,x1],[y0,y0],[z0,z1]),
            ([x0,x0],[y1,y1],[z0,z1]), ([x1,x1],[y1,y1],[z0,z1]),
        ]:
            bx += ex + [None]; by += ey + [None]; bz += ez + [None]
        return bx, by, bz

    fig_wall = go.Figure()

    # Sphere mesh (reference)
    fig_wall.add_trace(go.Surface(
        x=xs, y=ys, z=zs + listener_height,
        showscale=False, opacity=0.08,
        colorscale='Greys', hoverinfo='skip', showlegend=False
    ))

    # Room box — z_floor/z_ceil are listener-relative; add listener_height for absolute coords
    bx, by, bz = _box_edges(-half_rl - _w_ox, half_rl - _w_ox, -half_rw - _w_oy, half_rw - _w_oy,
                             z_floor + listener_height, z_ceil + listener_height)
    fig_wall.add_trace(go.Scatter3d(
        x=bx, y=by, z=bz, mode='lines',
        line=dict(color='lightgrey', width=2),
        name='Room', showlegend=False, hoverinfo='skip'
    ))

    # Listening position marker
    fig_wall.add_trace(go.Scatter3d(
        x=[-_w_ox], y=[-_w_oy], z=[listener_height], mode='markers',
        marker=dict(size=6, color='black', symbol='cross'),
        name='Listening position'
    ))

    # Original sphere positions
    if len(points) > 0:
        fig_wall.add_trace(go.Scatter3d(
            x=points[:, 0] - _w_ox, y=points[:, 1] - _w_oy, z=points[:, 2] + listener_height,
            mode='markers',
            marker=dict(size=5, color='white', opacity=0.9,
                        line=dict(color='grey', width=2), symbol='circle'),
            name='Original (sphere)'
        ))

    # Per-surface: projection lines + speaker dots
    for surf_key in ['x+', 'x-', 'y+', 'y-', 'z+', 'z-']:
        pts = [d for d in wall_data if d['surface'] == surf_key and wall_ring_visible[d['ring_index']]]
        if not pts:
            continue
        color = SURFACE_COLORS[surf_key]

        lx, ly, lz = [], [], []
        for d in pts:
            lx += [-_w_ox, d['x'] - _w_ox, None]
            ly += [-_w_oy, d['y'] - _w_oy, None]
            lz += [listener_height, d['z'] + listener_height, None]
        fig_wall.add_trace(go.Scatter3d(
            x=lx, y=ly, z=lz, mode='lines',
            line=dict(color=color, width=1, dash='dot'),
            showlegend=False, hoverinfo='skip'
        ))

        fig_wall.add_trace(go.Scatter3d(
            x=[d['x'] - _w_ox for d in pts],
            y=[d['y'] - _w_oy for d in pts],
            z=[d['z'] + listener_height for d in pts],
            mode='markers+text',
            marker=dict(size=6, color=color),
            text=[str(d['channel']) for d in pts],
            textposition='top center',
            textfont=dict(color='#111111', size=13, family='Arial Black'),
            name=SURFACE_NAMES[surf_key]
        ))

    fig_wall.update_layout(
        scene=dict(
            aspectmode='data',
            xaxis=dict(title='X (m)  − back / + front'),
            yaxis=dict(title='Y (m)  − right / + left'),
            zaxis=dict(title='Z (m)'),
        ),
        margin=dict(l=0, r=0, b=0, t=30),
        title="Speaker Projection: Sphere → Room Walls",
        scene_camera=dict(eye=dict(x=1.8, y=0, z=0.5)),
        legend=dict(yanchor="top", y=0.85, xanchor="right", x=1.0)
    )

    col_wv, col_2d_wall = st.columns(2)
    with col_wv:
        _wv_cams = st.columns(6)
        for _vi, (_vn, _vx, _vy, _vz) in enumerate([
            ("3D", 1.8, 0, 0.5), ("Top", 0, 0, 2.5),
            ("Front", 2.5, 0, 0.3), ("Back", -2.5, 0, 0.3),
            ("Left", 0, 2.5, 0.3), ("Right", 0, -2.5, 0.3),
        ]):
            if _wv_cams[_vi].button(_vn, key=f"wall_cam_{_vn}", use_container_width=True):
                st.session_state["wall_3d_camera"] = dict(eye=dict(x=_vx, y=_vy, z=_vz))
        fig_wall.update_layout(
            scene_camera=st.session_state.get("wall_3d_camera", dict(eye=dict(x=1.8, y=0, z=0.5)))
        )
        st.plotly_chart(fig_wall, use_container_width=True)
    with col_2d_wall:
        _w2d_view = st.selectbox("2D View", ["Front", "Side", "Top"], index=2,
                                 key="wall_2d_view")
        fig_wall_2d = go.Figure()
        _wgrid = dict(showgrid=True, gridcolor='rgba(128,128,128,0.25)', gridwidth=1, dtick=1)

        def _wline(x0, x1, y0, y1, surf_key):
            c = SURFACE_COLORS[surf_key]
            return go.Scatter(
                x=[x0, x1], y=[y0, y1], mode='lines',
                line=dict(color=c, width=3),
                name=SURFACE_NAMES[surf_key], showlegend=False, hoverinfo='skip')

        # Room walls as coloured lines
        if _w2d_view == "Front":  # Y-Z plane
            fig_wall_2d.add_trace(_wline(half_rw - _w_oy, half_rw - _w_oy, 0, room_height, 'y+'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, -half_rw - _w_oy, 0, room_height, 'y-'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, half_rw - _w_oy, room_height, room_height, 'z+'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, half_rw - _w_oy, 0, 0, 'z-'))
        elif _w2d_view == "Side":  # X-Z plane
            fig_wall_2d.add_trace(_wline(half_rl - _w_ox, half_rl - _w_ox, 0, room_height, 'x+'))
            fig_wall_2d.add_trace(_wline(-half_rl - _w_ox, -half_rl - _w_ox, 0, room_height, 'x-'))
            fig_wall_2d.add_trace(_wline(-half_rl - _w_ox, half_rl - _w_ox, room_height, room_height, 'z+'))
            fig_wall_2d.add_trace(_wline(-half_rl - _w_ox, half_rl - _w_ox, 0, 0, 'z-'))
        else:  # Top — Y-X plane
            fig_wall_2d.add_trace(_wline(half_rw - _w_oy, half_rw - _w_oy, -half_rl - _w_ox, half_rl - _w_ox, 'y+'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, -half_rw - _w_oy, -half_rl - _w_ox, half_rl - _w_ox, 'y-'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, half_rw - _w_oy, half_rl - _w_ox, half_rl - _w_ox, 'x+'))
            fig_wall_2d.add_trace(_wline(-half_rw - _w_oy, half_rw - _w_oy, -half_rl - _w_ox, -half_rl - _w_ox, 'x-'))
        # Listener marker
        if _w2d_view == "Front":
            _w2d_lx, _w2d_ly = -_w_oy, listener_height
        elif _w2d_view == "Side":
            _w2d_lx, _w2d_ly = -_w_ox, listener_height
        else:
            _w2d_lx, _w2d_ly = -_w_oy, -_w_ox
        fig_wall_2d.add_trace(go.Scatter(
            x=[_w2d_lx], y=[_w2d_ly], mode='markers',
            marker=dict(size=10, color='white', symbol='cross',
                        line=dict(color='grey', width=2)),
            cliponaxis=False, name='Listener'))
        # Speakers per surface
        for _skey in ['x+', 'x-', 'y+', 'y-', 'z+', 'z-']:
            _spts = [d for d in wall_data
                     if d['surface'] == _skey and wall_ring_visible[d['ring_index']]]
            if not _spts:
                continue
            _sc = SURFACE_COLORS[_skey]
            _sn = SURFACE_NAMES[_skey]
            _spx = [d['x'] - _w_ox for d in _spts]
            _spy = [d['y'] - _w_oy for d in _spts]
            _spz = [d['z'] + listener_height for d in _spts]
            _spt = [str(d['channel']) for d in _spts]
            if _w2d_view == "Front":
                _wtpos = _altpos(_spy, invert=True)
                fig_wall_2d.add_trace(go.Scatter(
                    x=_spy, y=_spz, mode='markers+text',
                    text=_spt, textposition=_wtpos, textfont=_tfont,
                    marker=dict(size=7, color=_sc), cliponaxis=False, name=_sn))
            elif _w2d_view == "Side":
                _wtpos = _altpos(_spx, invert=False)
                fig_wall_2d.add_trace(go.Scatter(
                    x=_spx, y=_spz, mode='markers+text',
                    text=_spt, textposition=_wtpos, textfont=_tfont,
                    marker=dict(size=7, color=_sc), cliponaxis=False, name=_sn))
            else:  # Top
                _wtpos = [_tpos2d(-sy, sx) for sy, sx in zip(_spy, _spx)]
                fig_wall_2d.add_trace(go.Scatter(
                    x=_spy, y=_spx, mode='markers+text',
                    text=_spt, textposition=_wtpos, textfont=_tfont,
                    marker=dict(size=7, color=_sc), cliponaxis=False, name=_sn))
        if _w2d_view == "Front":
            fig_wall_2d.update_xaxes(title_text="Y (m) + left / − right",
                autorange='reversed', **_wgrid)
            fig_wall_2d.update_yaxes(title_text="Z (m, above floor)",
                scaleanchor="x", scaleratio=1, **_wgrid)
        elif _w2d_view == "Side":
            fig_wall_2d.update_xaxes(title_text="X (m) − back / + front",
                **_wgrid)
            fig_wall_2d.update_yaxes(title_text="Z (m, above floor)",
                scaleanchor="x", scaleratio=1, **_wgrid)
        else:  # Top
            fig_wall_2d.update_xaxes(title_text="Y (m) + left / − right",
                autorange='reversed', **_wgrid)
            fig_wall_2d.update_yaxes(title_text="X (m) − back / + front",
                scaleanchor="x", scaleratio=1, **_wgrid)
        fig_wall_2d.update_layout(
            height=500, margin=dict(l=0, r=10, b=0, t=10),
            legend=dict(yanchor="top", y=0.99, xanchor="right", x=1.0),
            uirevision=_w2d_view,
        )
        st.plotly_chart(fig_wall_2d, use_container_width=True)

        # CAD export of the selected 2D view (metres, origin as selected above)
        _hl, _hw, _H = half_rl, half_rw, room_height
        _w_segs = {
            "Top":   {'y+': [(-_hl, _hw, 0), (_hl, _hw, 0)], 'y-': [(-_hl, -_hw, 0), (_hl, -_hw, 0)],
                      'x+': [(_hl, -_hw, 0), (_hl, _hw, 0)], 'x-': [(-_hl, -_hw, 0), (-_hl, _hw, 0)]},
            "Front": {'y+': [(0, _hw, 0), (0, _hw, _H)], 'y-': [(0, -_hw, 0), (0, -_hw, _H)],
                      'z+': [(0, -_hw, _H), (0, _hw, _H)], 'z-': [(0, -_hw, 0), (0, _hw, 0)]},
            "Side":  {'x+': [(_hl, 0, 0), (_hl, 0, _H)], 'x-': [(-_hl, 0, 0), (-_hl, 0, _H)],
                      'z+': [(-_hl, 0, _H), (_hl, 0, _H)], 'z-': [(-_hl, 0, 0), (_hl, 0, 0)]},
        }[_w2d_view]
        _w_lines, _w_colors = [], {}
        for _skey, _seg in _w_segs.items():
            _w_colors[SURFACE_NAMES[_skey]] = SURFACE_COLORS[_skey]
            _w_lines.append((SURFACE_NAMES[_skey], [
                cad_export.project(_w2d_view, x - _w_ox, y - _w_oy, z) for x, y, z in _seg], False))
        _w_spks = []
        for d in wall_data:
            if not wall_ring_visible[d["ring_index"]]:
                continue
            _sl = f"Speakers {d['surface_name']}"
            _w_colors[_sl] = d["color"]
            _w_spks.append((_sl, cad_export.project(
                _w2d_view, d["x"] - _w_ox, d["y"] - _w_oy, d["h_above_floor"]), d["channel"]))
        _w_dxf = cad_export.build_dxf(
            _w_lines, _w_spks,
            cad_export.project(_w2d_view, -_w_ox, -_w_oy, listener_height), _w_colors)
        _wdl1, _wdl2 = st.columns(2)
        _wdl1.download_button(
            f"⬇️ DXF ({_w2d_view} view)", _w_dxf,
            file_name=f"wall_mount_{_w2d_view.lower()}.dxf", mime="application/dxf",
            use_container_width=True, key="wall_dxf",
            help="2D drawing in metres at 1:1 for overlaying onto a CAD plan. "
                 "Drawing origin = selected Coordinate Origin.")
        _wdl2.download_button(
            "⬇️ CSV (positions)", wall_df.to_csv(index=False).encode("utf-8"),
            file_name="wall_mount_positions.csv", mime="text/csv",
            use_container_width=True, key="wall_csv")
    st.markdown("**Mount Positions**")
    st.dataframe(wall_df, use_container_width=True, hide_index=True)


# --- 3D room view ---
st.markdown("---")
st.subheader("🎬 3D Room View")
st.markdown(
    "See the loudspeakers in a furnished room: cabinets aimed at the listener, trusses with "
    "hangers, cables and floor stands, or the wall mount positions. The room is centred on the "
    "listening position; its size is shared with the Wall Mount Planner and can be changed in "
    "either place."
)


def _apply_room_preset():
    _pw, _pl, _ph, _ = room3d.PRESETS[st.session_state["w_room_preset"]]
    if _pw is not None:
        st.session_state["w_room_w"] = _pw
        st.session_state["w_room_l"] = _pl
        st.session_state["w_room_h"] = _ph


def _copy_room_size(_src):
    st.session_state[_src] = st.session_state[f"v3_{_src}"]


_v3c1, _v3c2, _v3c3 = st.columns(3)
with _v3c1:
    _room_preset = st.selectbox("Room preset", list(room3d.PRESETS), key="w_room_preset",
                                on_change=_apply_room_preset,
                                help="Sets room width, length and height and the furnishing of the 3D view. "
                                     "Custom keeps your own dimensions in a plain room.")
with _v3c2:
    _view3d_mode = st.selectbox(
        "Speaker mounting",
        ["Truss planner", "Wall mount planner", "Ideal positions (ceiling cables)"],
        key="w_view3d_mode",
        help="Truss and wall mount show the results of the two planners. Ideal positions puts "
             "every speaker exactly on the dome, hung on a cable from the ceiling.")
with _v3c3:
    st.markdown("&nbsp;")
    _show_view3d = st.toggle("Show 3D room view", key="w_view3d")

# Room size, mirroring the Wall Mount Planner's inputs: these always show the
# planner's values, and an edit here is written back to the planner's widgets.
_v3r1, _v3r2, _v3r3 = st.columns(3)
for _col, _lbl, _src, _val, _max in (
        (_v3r1, "Room Width (m)", "w_room_w", room_width, 500.0),
        (_v3r2, "Room Length (m)", "w_room_l", room_length, 500.0),
        (_v3r3, "Room Height (m)", "w_room_h", room_height, 100.0)):
    st.session_state[f"v3_{_src}"] = _val
    _col.number_input(_lbl, min_value=0.1, max_value=_max, step=0.5, key=f"v3_{_src}",
                      on_change=_copy_room_size, args=(_src,))

if _show_view3d:
    if _view3d_mode == "Truss planner":
        _v3_spk, _v3_truss = room3d.truss_scene([
            {"ring": _i + 1, "color": ring_colors[_i % len(ring_colors)],
             "w": float(truss_widths[_i]), "d": float(truss_depths[_i]), "h": float(truss_heights[_i]),
             "cables": bool(truss_cables[_i]),
             "speakers": [(int(_c), _p[0], _p[1], _p[2])
                          for _p, _c in zip(ring_proj_pts[_i], ring_channels_list[_i])]}
            for _i in range(len(theta_vals)) if truss_ring_visible[_i]])
    elif _view3d_mode == "Wall mount planner":
        _v3_truss = []
        _v3_spk = room3d.wall_scene(
            [d for d in wall_data if wall_ring_visible[d["ring_index"]]], ring_colors)
    else:
        _v3_truss = []
        _v3_spk = room3d.ideal_scene([
            {"ring": _i + 1, "color": ring_colors[_i % len(ring_colors)],
             "speakers": [(int(_c), _p[0], _p[1], _p[2] + listener_height)
                          for _p, _c in zip(ring_orig_pts[_i], ring_channels_list[_i])]}
            for _i in range(len(theta_vals))], room_height)
    st.components.v1.html(
        room3d.render(room_width, room_length, room_height, _room_preset,
                      listener_height, dome_radius, _v3_spk, _v3_truss),
        height=620)
    st.caption(
        {"Truss planner":
             "Speakers up to 2.2 m stand on floor stands, higher ones hang from their truss "
             "(drawn just above the speakers); rings set to *Hang on cables* show the cables. ",
         "Wall mount planner":
             "Speakers sit on brackets at their wall mount positions, standing off the surface. ",
         }.get(_view3d_mode,
               "Every speaker sits at its ideal position on the dome, on a cable from the ceiling; "
               "hover a speaker for its cable length. ")
        + "Loudspeakers are generic 22 × 39 × 37 cm cabinets. Needs internet access to load three.js.")


# --- Decoder calculation & energy distribution ---
st.markdown("---")
st.subheader("🎚️ Decoder & Energy Distribution")
st.markdown(
    "Calculate an **AllRAD** decoder for this layout — the same All-Round Ambisonic "
    "Decoding approach used by the IEM AllRADecoder — and visualise the energy "
    "distribution of the decoded sound field. Brighter red means *more* energy than "
    "the average direction, so a smooth, even field indicates a well-behaved decoder "
    "while blotchy hot/cold spots reveal energy fluctuations. Once calculated, the "
    "decoder matrix is included in the JSON export."
)


def _ordinal(n):
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _layout_signature(coords):
    return hashlib.md5(json.dumps([
        (round(float(s["Azimuth"]), 3), round(float(s["Elevation"]), 3),
         int(s["Channel"]), bool(s["IsImaginary"]), round(float(s.get("Gain", 1.0)), 4))
        for s in coords
    ]).encode()).hexdigest()


_cur_layout_sig = _layout_signature(spherical_coords)

st.session_state.setdefault("w_dec_order", 5)
st.session_state.setdefault("w_dec_weights", "maxrE")

_dcol1, _dcol2, _dcol3 = st.columns([1, 1, 1])
with _dcol1:
    _dec_order = st.selectbox(
        "Decoder Order", list(range(1, allrad.MAX_ORDER + 1)),
        key="w_dec_order", format_func=lambda o: f"{_ordinal(o)} order",
        help="Ambisonic order of the decoder. A higher order needs enough "
             "loudspeakers to be supported — otherwise the energy fluctuates more.",
    )
with _dcol2:
    _dec_weights = st.selectbox(
        "Weights", ["maxrE", "inPhase", "none"], key="w_dec_weights",
        help="Ambisonic weighting. maxrE is the usual choice for playback.",
    )
with _dcol3:
    st.markdown("<div style='height:1.7em'></div>", unsafe_allow_html=True)
    _calc_decoder = st.button("🧮 Calculate Decoder", use_container_width=True)

if _calc_decoder:
    try:
        _real_els = [s["Elevation"] for s in spherical_coords if not s["IsImaginary"]]
        _dec_min_el = float(min(_real_els)) if _real_els else 0.0
        with st.spinner("Calculating AllRAD decoder…"):
            _res = allrad.calculate_allrad(spherical_coords, _dec_order, _dec_weights)
            _e_az, _e_el, _e_lvl, _e_mean = allrad.energy_distribution(_res)
            _quality = layout_tools.analyze_decoder(_res, _dec_min_el)
        st.session_state["_decoder"] = {
            "sig": _cur_layout_sig,
            "order": int(_dec_order),
            "weights": _dec_weights,
            "json": allrad.decoder_to_json(_res),
            "n_real": int(_res.matrix.shape[0]),
            "n_coeffs": int(_res.matrix.shape[1]),
            "az": _e_az, "el": _e_el, "lvl": _e_lvl, "mean": _e_mean,
            "quality": _quality, "min_el": _dec_min_el,
        }
        st.success("**Decoder created** — the decoder was calculated successfully.")
    except Exception as _exc:  # noqa: BLE001
        st.session_state.pop("_decoder", None)
        st.error(f"Could not calculate the decoder: {_exc}")

_dec = st.session_state.get("_decoder")
_dec_valid = _dec is not None and _dec["sig"] == _cur_layout_sig
if _dec is not None and not _dec_valid:
    st.info("The layout has changed since the decoder was calculated. "
            "Press **Calculate Decoder** to update the decoder and energy plot.")

if _dec_valid:
    st.caption(
        f"AllRAD decoder: {_ordinal(_dec['order'])} order · {_dec['n_coeffs']} "
        f"ambisonic channels → {_dec['n_real']} loudspeakers · weights: {_dec['weights']} · "
        "N3D / ACN. Included in the JSON export below."
    )

    _e_az, _e_el, _e_lvl, _e_mean = _dec["az"], _dec["el"], _dec["lvl"], _dec["mean"]
    fig_energy = hammer.energy_figure(_e_lvl, _e_mean, azimuths, elevations, labels,
                                      floor_deg=_map_floor)

    _ecol1, _ecol2 = st.columns([3, 2])
    with _ecol1:
        st.plotly_chart(fig_energy, use_container_width=True, config={"displayModeBar": False})
        st.caption("Decoded energy on the Hammer-Aitoff map, colour range ±1.5 dB around the mean.")
    with _ecol2:
        # Report the fluctuation over the region the loudspeakers actually cover
        # — the upper hemisphere, extended down to the lowest ring if one sits
        # below the horizon. Including the empty region further below would just
        # measure the unavoidable roll-off there, not the quality of the decode.
        _cov_floor = min(elevations) if elevations else 0.0
        _cov = _e_lvl[_e_el >= _cov_floor]
        _fluct = float(_cov.max() - _cov.min())
        st.metric("Energy fluctuation (peak-to-peak)", f"{_fluct:.2f} dB")
        st.caption(
            f"Measured over the loudspeaker-covered region (elevation ≥ {_cov_floor:.0f}°). "
            "Lower is better — fluctuations grow when the chosen order is too high "
            "for the number of loudspeakers. The roll-off below the lowest ring "
            "(no loudspeakers there) is excluded."
        )

    # --- Layout quality metrics ---
    _q = _dec.get("quality")
    if _q:
        st.markdown("**📊 Layout Quality** — over the covered region "
                    f"(elevation ≥ {_dec.get('min_el', 0.0):.0f}°)")
        _qc = st.columns(4)
        _qc[0].metric("Energy vector rE (mean)", f"{_q['rE_mean']:.3f}",
                      help="Localisation sharpness of the decoded field (0–1). "
                           "Higher and more uniform is better; ≈1 means tight, "
                           "stable phantom sources.")
        _qc[1].metric("Source spread (mean)", f"{_q['rE_spread_deg']:.0f}°",
                      help="Apparent width of a phantom source, 2·arccos(rE). "
                           "Smaller = more focused. Grows if the order is low for "
                           "the number of loudspeakers.")
        _qc[2].metric("Localisation error (max)", f"{_q['err_max_deg']:.1f}°",
                      help="Largest angle between the intended direction and the "
                           "rE direction. Should stay within a few degrees.")
        _qc[3].metric("Decoder condition number", f"{_q['condition_number']:.1f}",
                      help="Numerical robustness of the decoder matrix (σmax/σmin). "
                           "Lower is better; large values mean some ambisonic "
                           "components are decoded much louder than others.")
        st.caption(
            f"Minimum loudspeaker spacing: {_q['min_spacing_deg']:.0f}°. "
            f"rE ranges {_q['rE_min']:.3f}–{_q['rE_mean']:.3f}; "
            f"mean localisation error {_q['err_mean_deg']:.1f}°."
        )


# --- JSON download ---
_safe_title = re.sub(r'[^\w\-]', '_', layout_title)[:40] if layout_title else ""
json_data = {
    "Name": layout_title or "All-Round Ambisonic decoder loudspeaker layout, importable in IEM AllRAD Decoder Plugin.",
    "Description": (layout_description + " — " if layout_description else "") +
                   f"Created with the Dome Loudspeaker Layout Generator by Matthias Kronlachner. {datetime.now().strftime('%Y-%m-%d %H:%M')}",
}
if _dec_valid:
    json_data["Decoder"] = _dec["json"]
json_data["LoudspeakerLayout"] = {
    "Name": layout_title or "Generated loudspeaker layout",
    "Loudspeakers": spherical_coords,
}

json_str = json.dumps(json_data, indent=2)
json_bytes = json_str.encode("utf-8")
filename = f"{_safe_title + '_' if _safe_title else ''}AllRAD_speakerLayout_N{N_points}_R{N_rings}_VoG{int(Voice_of_God)}_RBH{int(Ring_below_horizon)}.json"

st.markdown("###")  # Adds vertical space before the download button

st.download_button(
    label="⬇️ Download IEM AllRAD Layout JSON",
    data=json_bytes,
    file_name=filename,
    mime="application/json"
)


st.markdown("* IMPORT the `.json` file in the [IEM AllRADecoder plugin](https://plugins.iem.at), and press `Calculate Decoder`.")
if _dec_valid:
    st.markdown("* The export also contains a ready-to-use **AllRAD decoder** "
                "(`Decoder` object) — importable directly in the IEM SimpleDecoder.")

# --- Share link ---
st.markdown("---")
if st.button("🔗 Generate Share Link"):
    _rings_data = []
    for _i in range(len(theta_vals)):
        _rings_data.append({
            "elev":  round(float(90 - np.degrees(theta_vals[_i])), 4),
            "count": int(ring_point_counts[_i]),
            "az":    float(azimuth_offsets[_i]),
            "tw":    float(truss_widths[_i]),
            "td":    float(truss_depths[_i]),
            "th":    float(truss_heights[_i]),
            "cab":   int(truss_cables[_i]),
        })
    _spk_offsets = [
        {"ch": ch, "daz": round(daz, 4), "del": round(del_, 4)}
        for ch, (daz, del_) in _delta_values.items()
        if abs(daz) > 1e-9 or abs(del_) > 1e-9
    ]
    _cfg = {
        "n":           N_points,
        "rings":       N_rings,
        "vog":         int(Voice_of_God),
        "rbh":         int(Ring_below_horizon),
        "r":           dome_radius,
        "lh":          listener_height,
        "title":       layout_title,
        "desc":        layout_description,
        "dir":         int(clockwise),
        "dec_order":   int(st.session_state.get("w_dec_order", 5)),
        "dec_weights": str(st.session_state.get("w_dec_weights", "maxrE")),
        "rings_data":  _rings_data,
        "spk_offsets": _spk_offsets,
        "truss_exp":   int(st.session_state.get("truss_expander", False)),
        "wall_exp":    int(st.session_state.get("wall_expander",  False)),
        "room":        [float(room_width), float(room_length), float(room_height)],
        "room_preset": _room_preset,
        "v3d":         int(_show_view3d),
        "v3d_mode":    {"Wall mount planner": "wall",
                        "Ideal positions (ceiling cables)": "ideal"}.get(_view3d_mode, "truss"),
    }
    st.query_params["cfg"] = share_link.encode_cfg(_cfg)
    st.success("URL updated — copy it from your browser's address bar or from the box below.")

if "cfg" in st.query_params:
    # Rebuild the full share URL server-side so it can be displayed and shortened.
    _page_url = getattr(st.context, "url", None) or "https://dome-loudspeaker-layout-generator.streamlit.app/"
    _u = urllib.parse.urlsplit(_page_url)
    _long_url = (urllib.parse.urlunsplit((_u.scheme, _u.netloc, _u.path or "/", "", ""))
                 + "?cfg=" + urllib.parse.quote(st.query_params["cfg"], safe=""))
    st.code(_long_url, language=None)

    # TinyURL's keyless api-create.php endpoint is deprecated: its links end up
    # behind an ad interstitial. The supported API needs a token, so the button
    # only appears when TINYURL_TOKEN is set in the app's secrets.
    try:
        _tinyurl_token = st.secrets.get("TINYURL_TOKEN")
    except Exception:  # no secrets.toml at all
        _tinyurl_token = None
    _short_key = "_short_" + hashlib.sha1(_long_url.encode()).hexdigest()
    if _tinyurl_token and st.button("✂️ Shorten with TinyURL",
                                    help="Creates a short redirect via TinyURL. "
                                         "The full link above keeps working on its own."):
        if _short_key not in st.session_state:
            try:
                _resp = requests.post("https://api.tinyurl.com/create",
                                      headers={"Authorization": f"Bearer {_tinyurl_token}"},
                                      json={"url": _long_url}, timeout=6)
                _tiny = _resp.json().get("data", {}).get("tiny_url") if _resp.ok else None
                if _tiny:
                    st.session_state[_short_key] = _tiny
                else:
                    st.warning(f"TinyURL did not return a link (HTTP {_resp.status_code}). "
                               "The full link above still works.")
            except (requests.RequestException, ValueError) as _exc:
                st.warning(f"Could not reach TinyURL ({_exc.__class__.__name__}). "
                           "The full link above still works.")
    if _short_key in st.session_state:
        st.code(st.session_state[_short_key], language=None)
        st.caption("Short link via TinyURL — it redirects to the full link above.")

st.markdown("---")
st.markdown("© 2025–2026 Matthias Kronlachner")
