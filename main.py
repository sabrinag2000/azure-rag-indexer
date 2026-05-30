"""
Pipeline entrypoint — run the full indexer.

Usage:
    python main.py
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def run_pipeline():
    path = Path(__file__).parent / "01_read_blob.py"
    spec = spec_from_file_location("read_blob", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_pipeline()


if __name__ == "__main__":
    run_pipeline()
