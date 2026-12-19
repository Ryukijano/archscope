"""The architecture view as one self-contained HTML file: open it anywhere, share it, embed it.

The page's own modules (``api.js``, ``architecture.js``) are inlined, so the file
needs no server. Those two modules import only each other, one import per line.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

STATIC = Path(__file__).parent / "web" / "static"
MODULES = ("js/api.js", "js/architecture.js")
_IMPORT = re.compile(r'^import \{[^}]*\} from "\./[a-z]+\.js";\n', re.M)

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
{style}
body {{ padding-top: 12px; }}
</style>
</head>
<body>
<section class="arch" id="arch" hidden>
  <h2>Architecture <span class="hint" id="arch-sub"></span></h2>
  <div class="arch-grid">
    <div>
      <div id="spine"></div>
      <div class="kinds" id="kinds"></div>
      <p class="hint" id="heat-hint">{hint}</p>
    </div>
    <div id="inspector"><span class="hint">Select a stage or a layer to look inside it.</span></div>
  </div>
</section>
<script type="application/json" id="archscope-data">{data}</script>
<script type="module">
{modules}
const data = JSON.parse(document.getElementById("archscope-data").textContent);
const view = await createArchitecture({{
  graph: async () => data.graph,
  activations: async (seq) => {{
    if (!(seq in data.activations)) throw new Error("no activations");
    return data.activations[seq];
  }},
}});
if (data.step !== null) view.showStep(data.step);
</script>
</body>
</html>
"""


def _inline_modules() -> str:
    code = []
    for name in MODULES:
        source = _IMPORT.sub("", (STATIC / name).read_text())
        code.append(re.sub(r"^export ", "", source, flags=re.M))
    return "\n".join(code)


def standalone_html(
    graph: dict[str, Any], activations: dict[int, dict[str, Any]] | None = None, step: int | None = None
) -> str:
    """``activations`` maps a step number to its recorded overlay; ``step`` is the one coloured on open."""
    data = {"graph": graph, "activations": {str(k): v for k, v in (activations or {}).items()}, "step": step}
    hint = (
        "Colour shows how strongly each module responded."
        if activations
        else "Structure only: no forward pass was recorded."
    )
    return TEMPLATE.format(
        title=html.escape(f"{graph['name']} · archscope"),
        style=(STATIC / "style.css").read_text(),
        hint=hint,
        data=json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
        modules=_inline_modules(),
    )
