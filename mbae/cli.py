"""Console entrypoints for the MBAE package."""
from __future__ import annotations

from typing import Optional

from . import MBAEConfig, main as package_main


def main(config: Optional[MBAEConfig] = None) -> None:
    """Run the MBAE workflow using the provided configuration."""
    package_main(config)


def console_script() -> None:
    """Entry point registered for ``python -m mbae`` and ``mbae``."""
    main()
