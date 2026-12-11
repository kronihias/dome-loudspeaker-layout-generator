# 🌐 Ambisonic Dome Loudspeaker Layout Generator

A Streamlit app to design and visualise loudspeaker layouts for ambisonic dome systems, with export support for the IEM AllRADecoder plugin.

**Use it online: [matthiaskronlachner.com/dome-layout](https://www.matthiaskronlachner.com/dome-layout/)** — runs entirely in your browser.
Fallback: [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://dome-loudspeaker-layout-generator.streamlit.app/)

## Features

- **Ring-based layout generation** — configure the number of elevation rings and total speaker count; speakers are distributed proportionally by ring area
- **Per-ring settings** — adjust elevation, speaker count, and azimuth offset for each ring individually; actual total speaker count is shown live
- **Voice of God & below-horizon rings** — optional top speaker and sub-horizon ring
- **Dome radius scaling** — set the physical dome radius in metres
- **Listener height** — global reference height used by both the truss and wall planners
- **3D sphere visualisation** — interactive Plotly view with correct ambisonics axis orientation (x = front, y = left, z = up)
- **Hammer-Aitoff projection** — 2D overview in the same equal-area projection as the IEM AllRADecoder, left/right labelled correctly; the unused lower hemisphere is cut off to save space
- **Loudspeaker coordinates table** — channel, azimuth, elevation, and Cartesian coordinates (x, y, z)
- **IEM AllRADecoder JSON export** — download a layout file ready to import into the [IEM AllRADecoder plugin](https://plugins.iem.at)
- **URL-based config sharing** — encode the full configuration in a shareable URL (zlib-compressed, URL-safe base64 query parameter), with an optional TinyURL short link when a `TINYURL_TOKEN` is set in the app's Streamlit secrets
- **Import an existing layout** — `iem_json_to_link.py` turns an IEM AllRADecoder JSON into a share link (see below)
- **🏗️ Truss Planner** — configure a per-ring rectangular truss (width, depth, height); speakers are projected outward onto the truss while preserving azimuth; optionally hang a ring's speakers on cables below a high truss (e.g. near the ceiling) so each sits at the height of its ideal elevation, with cable lengths listed per speaker; view 3D projection and an elevation-change table with heights above floor
- **🏠 Wall Mount Planner** — provide room dimensions (width, length, height) and project speakers onto the nearest wall, ceiling, or floor surface; 3D room visualisation with mount positions and a table of mounting coordinates per channel
- **🎬 3D room view** — optional three.js view of the truss or wall mount result, or of the ideal dome positions hung on cables from the ceiling, in a furnished room: loudspeaker cabinets aimed at the listener, trusses with hangers, cables, floor stands and wall brackets; room presets (studio, rehearsal room, black box, concert hall) set the room size and furnishing; orbit, walk-through, listener view, measuring and PNG export (loads three.js from a CDN)
- **📐 CAD export** — download the selected 2D view (top, front or side) of either planner as a DXF in metres at 1:1, ready to overlay onto a CAD plan (drawing origin = the selected coordinate origin; one layer per ring / surface), plus the positions as CSV

## How to run it on your own machine

1. Install the requirements

   ```
   pip install -r requirements.txt
   ```

2. Run the app

   ```
   streamlit run streamlit_app.py
   ```

## Static browser build (WebAssembly, no Python server)

The same app also runs entirely in the visitor's browser via
[stlite](https://github.com/whitphx/stlite) (Streamlit on Pyodide/WebAssembly),
so it can be hosted on any plain static web server (Apache, nginx, GitHub Pages,
S3, …).

```
./build_web.sh                          # assembles dist/
python3 -m http.server -d dist 8000     # local preview at http://localhost:8000
```

Upload the contents of `dist/` (`index.html` plus a content-hashed `app-*.zip`
holding the Python sources and data) to the web server; rebuild after every
code change. Packing the sources into a zip means the server never has to serve
`.py` files, which some hosts execute or block. The page must be served over HTTP(S) — opening it via `file://`
does not work. The stlite and Pyodide runtimes are loaded from the jsDelivr CDN.

Differences from the server version: the first load takes a few seconds while
the runtime boots, and the TinyURL button is not shown (a static site cannot
keep the API token secret). Share links work as usual.

## Import an existing IEM AllRADecoder layout

`iem_json_to_link.py` converts a loudspeaker layout `.json` (as exported by the
IEM AllRADecoder or this app) into a share link that opens the layout in the
app:

```
python iem_json_to_link.py my_layout.json --title "My Room"
```

Speakers are grouped into elevation rings; irregular spacing is preserved via
per-speaker offsets. The app supports one ring below the horizon and numbers
channels horizon-first, then upwards — the script warns if the file's channel
numbering differs.
