import sys

import pytest

from scientistos.providers.image_generation_v06 import CommandImageGenerator


@pytest.mark.asyncio
async def test_command_image_generator(tmp_path):
    # Write >100 bytes to emulate an image artifact without network/provider dependency.
    code = "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'x'*200)"
    out = tmp_path / "o.png"
    g = CommandImageGenerator([sys.executable, "-c", code, "{output}"])
    p = await g.generate(prompt="x", reference_images=[], output=out)
    assert p.stat().st_size == 200
