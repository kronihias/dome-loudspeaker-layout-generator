"""3D room view of the truss / wall mount planner results.

``room3d.html`` is a self-contained three.js viewer (room shell, furnishing
presets, trusses, cables, stands, loudspeaker cabinets, orbit / walk
navigation). This module holds the room presets and fills the viewer with a
scene description computed by the planners, so the 3D view always shows the
same positions as the tables and CAD exports.

Scene coordinates are the planners' room coordinates in metres: x = front,
y = left, z = height above the floor, origin on the floor below the listener,
who sits at the centre of the room.
"""

import json
import pathlib

# name -> (width, length, height in m, furnishing style of the viewer)
PRESETS = {
    "Custom":                   (None, None, None, "plain"),
    "Studio / control room":    (5.0, 6.0, 3.0, "studio"),
    "Rehearsal / seminar room": (8.0, 10.0, 3.5, "rehearsal"),
    "Black box / small hall":   (12.0, 16.0, 7.0, "blackbox"),
    "Concert hall":             (20.0, 30.0, 12.0, "concert"),
}

STAND_MAX_HEIGHT = 2.2   # m; speakers up to this height stand on floor stands


def truss_scene(rings):
    """Speakers and trusses of the truss planner.

    rings: [{"ring": 1-based index, "color", "w", "d", "h" (truss), "cables": bool,
             "speakers": [(channel, x, y, z)]}]
    Returns (speakers, trusses) for ``render``.
    """
    speakers, trusses = [], []
    for q in rings:
        if not q["speakers"]:
            continue
        point = q["w"] < 1e-6 and q["d"] < 1e-6      # e.g. Voice of God
        hung = q["cables"] or q["h"] > STAND_MAX_HEIGHT
        if hung and not point:
            trusses.append({"w": q["w"], "d": q["d"], "h": q["h"]})
        for ch, x, y, z in q["speakers"]:
            cable = q["h"] - z
            if q["cables"] and cable > 1e-6 and not point:
                mount, note = "cable", f"on a {cable:.2f} m cable below the truss"
            elif q["cables"] and cable > 1e-6:
                mount, note = "ceiling", "hung from the ceiling"
            elif not hung:
                mount, note = "stand", "on a floor stand"
            elif point:
                mount, note = "ceiling", "hung from the ceiling"
            else:
                mount, note = "truss", "clamped under the truss"
            speakers.append({"ch": ch, "ring": q["ring"], "color": q["color"],
                             "x": x, "y": y, "z": z, "mount": mount,
                             "truss_z": q["h"], "note": note})
    return speakers, trusses


def ideal_scene(rings, room_h):
    """Speakers at their ideal dome positions, hung on cables from the ceiling.

    rings: [{"ring": 1-based index, "color", "speakers": [(channel, x, y, z)]}]
    """
    speakers = []
    for q in rings:
        for ch, x, y, z in q["speakers"]:
            cable = room_h - z
            note = (f"ideal position, on a {cable:.2f} m cable from the ceiling" if cable > 0
                    else f"ideal position, {-cable:.2f} m above the ceiling")
            speakers.append({"ch": ch, "ring": q["ring"], "color": q["color"],
                             "x": x, "y": y, "z": z, "mount": "ceiling_cable", "note": note})
    return speakers


def wall_scene(wall_data, ring_colors):
    """Speakers of the wall mount planner (its ``wall_data`` rows)."""
    return [{"ch": d["channel"], "ring": d["ring_index"] + 1,
             "color": ring_colors[d["ring_index"] % len(ring_colors)],
             "x": d["x"], "y": d["y"], "z": d["h_above_floor"],
             "mount": "wall", "surface": d["surface"],
             "note": f"on the {d['surface_name'].lower()}"} for d in wall_data]


def render(room_w, room_l, room_h, preset, listener_height, radius, speakers, trusses):
    """Return the viewer HTML for ``st.components.v1.html``."""
    scene = {
        "room": {"w": room_w, "l": room_l, "h": room_h,
                 "style": PRESETS.get(preset, PRESETS["Custom"])[3]},
        "lh": listener_height, "radius": radius,
        "speakers": speakers, "trusses": trusses,
    }
    html = (pathlib.Path(__file__).parent / "room3d.html").read_text(encoding="utf-8")
    # "</" must not appear inside the inline <script>
    return html.replace("__SCENE__", json.dumps(scene).replace("</", "<\\/"))
