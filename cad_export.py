"""2D DXF export of the truss and wall mount planner views.

The drawing is written in metres at 1:1 so it can be inserted into a CAD plan
(as an XREF or block) and aligned by its origin, which matches the planner's
"Coordinate Origin" selection.

Room coordinates (x = front, y = left, z = up) map to drawing coordinates the
same way the planner's 2D plots show them:

* Top   — plan view, front up:            (X, Y) = (−y, x)
* Front — looking towards the front wall: (X, Y) = (−y, z)
* Side  — front to the right:             (X, Y) = ( x, z)
"""

import io

import ezdxf
from ezdxf import units
from ezdxf.enums import TextEntityAlignment

SPEAKER_RADIUS = 0.08   # m, marker circle
TEXT_HEIGHT = 0.15      # m, channel labels
LISTENER_SIZE = 0.25    # m, half-length of the listener cross


def project(view, x, y, z):
    """Map room coordinates to 2D drawing coordinates for ``view``."""
    if view == "Top":
        return (-y, x)
    if view == "Front":
        return (-y, z)
    return (x, z)


def _layer_name(name):
    return name.upper().replace(" ", "_")


def build_dxf(lines, speakers, listener, layer_colors):
    """Return DXF file contents (bytes) for one 2D view.

    lines:        [(layer, [(X, Y), ...], closed)] — truss / wall outlines
    speakers:     [(layer, (X, Y), label)]          — markers with channel labels
    listener:     (X, Y)                            — listening position
    layer_colors: {layer: "#rrggbb"}
    """
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.M
    doc.header["$MEASUREMENT"] = 1
    for name, color in layer_colors.items():
        layer = doc.layers.add(_layer_name(name))
        layer.rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    doc.layers.add("LABELS", color=7)
    doc.layers.add("LISTENER", color=8)
    msp = doc.modelspace()

    for layer, pts, closed in lines:
        msp.add_lwpolyline(pts, close=closed, dxfattribs={"layer": _layer_name(layer)})

    # Speakers that coincide in this view (e.g. front and back wall in the
    # front view) share one combined label such as "3/4".
    labels = {}
    for layer, (px, py), label in speakers:
        msp.add_circle((px, py), SPEAKER_RADIUS, dxfattribs={"layer": _layer_name(layer)})
        msp.add_point((px, py), dxfattribs={"layer": _layer_name(layer)})
        labels.setdefault((round(px, 3), round(py, 3)), []).append(str(label))
    for (px, py), names in labels.items():
        msp.add_text("/".join(names), height=TEXT_HEIGHT, dxfattribs={"layer": "LABELS"}).set_placement(
            (px + SPEAKER_RADIUS * 1.5, py + SPEAKER_RADIUS * 1.5),
            align=TextEntityAlignment.BOTTOM_LEFT)

    lx, ly = listener
    msp.add_line((lx - LISTENER_SIZE, ly), (lx + LISTENER_SIZE, ly), dxfattribs={"layer": "LISTENER"})
    msp.add_line((lx, ly - LISTENER_SIZE), (lx, ly + LISTENER_SIZE), dxfattribs={"layer": "LISTENER"})

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")
