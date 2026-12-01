"""Frontend: turn a Hugging Face checkpoint into a validated torch.export graph.

Run from the repo root with `uv run python -m frontend`. From Python:

    from frontend.model_specs import MODELS
    from frontend.pipeline import run

    result = run(MODELS["bitnet-b1.58-2b-4t"])
    result.program  # the validated ExportedProgram
"""

import os
import sys
from datetime import datetime

from loguru import logger
from platformdirs import user_log_dir
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "./models/bitnet-b1.58-2B-4T/"
MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"


def setup_logging(debug: bool):
    log_dir = user_log_dir("bitnet_compiler", ensure_exists=True)
    log_file_path = os.path.join(
        log_dir, f"bitnet_compiler_{datetime.now().strftime('%Y-%m-%d')}.log"
    )

    log_format = "<green>{time}</> <level>{level}</> {message}"
    log_level = "DEBUG" if debug else "INFO"

    logger.remove()  # Remove preconfigured handlers

    logger.add(
        log_file_path,
        format=log_format,
        level=log_level,
    )
    logger.add(
        sys.stderr,
        colorize=True,
        format=log_format,
        level=log_level,
    )


def main():
    """Orchestrate the entire compilation flow"""
    setup_logging(False)
    #
    # tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    #
    # model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True)
    # model.eval()

    # We have 30 layers, all are the same
    with safe_open(MODEL_DIR + "model.safetensors", framework="pt", device="cpu") as f:
        # first_tensor = f.get_tensor(f.keys()[0])
        # print(f.keys()[0], tuple(first_tensor.shape), first_tensor.dtype)
        # last_tensor = f.get_tensor(f.keys()[-1])
        # print(f.keys()[-1], tuple(last_tensor.shape), last_tensor.dtype)
        print(f.keys()[3])
        t = f.get_tensor(f.keys()[3])
        print(t, tuple(t.shape), t.dtype)
        # for k in list(f.keys()):
        #     t = f.get_tensor(k)
        #     print(k, tuple(t.shape), t.dtype)
