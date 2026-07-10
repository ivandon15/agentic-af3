"""
config.py — Machine-specific paths for structllm_v2.

Override via environment variables:
  STRUCTLLM_AF3_PATH  — path to run_alphafold.py in alphafold3-epitope
  STRUCTLLM_AF3_ENV   — conda environment name for AF3
"""
import os

DEFAULT_AF3_PATH = os.environ.get(
    "STRUCTLLM_AF3_PATH",
    "/data/kelsey/code/alphafold3-epitope/run_alphafold.py",
)
DEFAULT_AF3_ENV = os.environ.get(
    "STRUCTLLM_AF3_ENV",
    "localaf3",
)
