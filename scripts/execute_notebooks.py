"""Execute all notebooks cleanly (in-process when ZMQ kernel sockets are restricted).

Captures real stdout, pandas DataFrame HTML/plain tables, and embedded base64 PNG
images directly into each notebook's cell outputs so GitHub & VS Code render every
table and chart faithfully.
"""

from __future__ import annotations

import base64
import contextlib
import io
from pathlib import Path
from typing import Any

import nbformat as nbf
import pandas as pd
from IPython.display import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
NB_DIR = REPO_ROOT / "notebooks"


def execute_notebook(path: Path) -> None:
    nb = nbf.read(path, as_version=4)
    ns: dict[str, Any] = {"__name__": "__main__"}
    exec_count = 0

    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        exec_count += 1
        outputs: list[Any] = []
        stdout_buf = io.StringIO()

        def _display(*objs: Any) -> None:
            for obj in objs:
                if isinstance(obj, Image):
                    raw = Path(obj.filename).read_bytes() if obj.filename else obj.data
                    outputs.append(
                        nbf.v4.new_output(
                            "display_data",
                            data={
                                "image/png": base64.b64encode(raw).decode("ascii"),
                                "text/plain": f"<IPython.core.display.Image: {Path(obj.filename).name if obj.filename else 'image'}>",
                            },
                        )
                    )
                elif isinstance(obj, pd.DataFrame):
                    outputs.append(
                        nbf.v4.new_output(
                            "display_data",
                            data={
                                "text/html": obj.to_html(border=0, classes="dataframe"),
                                "text/plain": obj.to_string(),
                            },
                        )
                    )
                else:
                    outputs.append(
                        nbf.v4.new_output(
                            "display_data",
                            data={"text/plain": repr(obj)},
                        )
                    )

        ns["display"] = _display
        with contextlib.redirect_stdout(stdout_buf):
            exec(compile(cell.source, f"{path.name}:cell{exec_count}", "exec"), ns)

        text = stdout_buf.getvalue()
        if text:
            outputs.insert(0, nbf.v4.new_output("stream", name="stdout", text=text))
        cell.execution_count = exec_count
        cell.outputs = outputs

    nbf.write(nb, path)
    print(f"Executed {path.name}: {exec_count} code cells, "
          f"{sum(len(c.get('outputs', [])) for c in nb.cells if c.cell_type == 'code')} outputs.")


def main() -> None:
    for nb_path in sorted(NB_DIR.glob("*.ipynb")):
        execute_notebook(nb_path)


if __name__ == "__main__":
    main()
