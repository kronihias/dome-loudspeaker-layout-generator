#!/bin/sh
# Assemble the static, in-browser (stlite / Pyodide WebAssembly) build into dist/.
# Upload the contents of dist/ to any static web server; no Python backend needed.
# Local preview:  ./build_web.sh && python3 -m http.server -d dist 8000
#
# The Python sources and data are packed into one app.zip (which stlite unpacks
# in the browser) so the web server never has to serve .py files, which some
# hosts execute or block. The archive name carries a content hash so browsers
# never keep using a stale copy after an update.
set -e
cd "$(dirname "$0")"
rm -rf dist
mkdir -p dist
python3 - <<'EOF'
import hashlib, io, pathlib, zipfile
files = ["streamlit_app.py", "allrad.py", "hammer.py", "layout_tools.py",
         "share_link.py", "cad_export.py", "room3d.py", "room3d.html",
         "tdesign5200.npy"]
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for name in files:
        # fixed timestamp -> identical sources give an identical archive and hash
        z.writestr(zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0)),
                   pathlib.Path(name).read_bytes(), zipfile.ZIP_DEFLATED)
data = buf.getvalue()
archive = f"app-{hashlib.sha256(data).hexdigest()[:10]}.zip"
pathlib.Path("dist", archive).write_bytes(data)
html = pathlib.Path("web/index.html").read_text()
assert "__APP_ARCHIVE__" in html
pathlib.Path("dist/index.html").write_text(html.replace("__APP_ARCHIVE__", archive))
print(f"Built dist/ with index.html and {archive} ({len(data) // 1024} KB)")
EOF
