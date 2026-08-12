from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path


class CommandImageGenerator:
    """Auditable image-generation adapter for local/provider CLIs.

    The command template receives {prompt_file}, {output}, and {reference_dir}. This avoids baking a
    vendor API into scientific state and makes image-generation runs replayable through the command,
    prompt, and referenced files captured by the host run manifest.
    """

    def __init__(
        self,
        command_template: Sequence[str],
        *,
        timeout: float = 180.0,
        environment_allowlist: Sequence[str] = (),
    ):
        if not command_template:
            raise ValueError("command template required")
        self.template = tuple(command_template)
        self.timeout = timeout
        self.environment_allowlist = tuple(environment_allowlist)

    async def generate(
        self, *, prompt: str, reference_images: Sequence[Path], output: Path
    ) -> Path:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="scientistos-figure-") as td:
            root = Path(td)
            pf = root / "prompt.txt"
            pf.write_text(prompt, encoding="utf-8")
            refs = root / "refs"
            refs.mkdir()
            for i, p in enumerate(reference_images):
                p = Path(p)
                shutil.copy2(p, refs / f"{i:03d}{p.suffix.lower()}")
            args = [
                x.format(prompt_file=str(pf), output=str(output), reference_dir=str(refs))
                for x in self.template
            ]
            env = {"PATH": os.environ.get("PATH", "")}
            for k in self.environment_allowlist:
                if k in os.environ:
                    env[k] = os.environ[k]
            proc = subprocess.run(
                args, capture_output=True, text=True, timeout=self.timeout, env=env, check=False
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"image generator failed ({proc.returncode}): {proc.stderr[-2000:]}"
                )
            if not output.exists() or output.stat().st_size < 100:
                raise RuntimeError("image generator produced no valid output artifact")
            return output
