"""BitNet compiler CLI entry point."""

import sys
from pathlib import Path

import click
from loguru import logger
from safetensors import safe_open
from transformers import AutoModel

import bitnet_compiler.bitlinear as bitlinear

MODEL_DIR = Path("./models/bitnet-b1.58-2B-4T/")
MODEL_ID = "microsoft/bitnet-b1.58-2B-4T"

LOG_DIR = Path("./logs")
LOG_FORMAT = "<green>{time:YYYY-MM-DD HH:mm}</> <level>{level:<7}</> {message}"


def setup_logging(debug: bool) -> None:
    """Configure loguru for stderr and a per-run log under logs/."""
    # log_dir = user_log_dir("bitnet_compiler", ensure_exists=True)
    # log_file_path = os.path.join(
    #     log_dir, f"bitnet_compiler_{datetime.now().strftime('%Y-%m-%d')}.log"
    # )

    LOG_DIR.mkdir(exist_ok=True)
    latest = LOG_DIR / "latest.log"
    if latest.exists():
        n = sum(1 for _ in LOG_DIR.glob("run-*.log")) + 1
        latest.rename(LOG_DIR / f"run-{n:03d}.log")

    level = "DEBUG" if debug else "INFO"
    logger.remove()
    logger.add(latest, format=LOG_FORMAT, level=level)
    logger.add(sys.stderr, format=LOG_FORMAT, level=level, colorize=True)


@click.command()
@click.option("--debug", is_flag=True, help="Enable debug logging")
def main(debug: bool) -> None:
    """Run the BitNet compilation flow."""
    setup_logging(debug)
    logger.info("=============== Starting New Run ===============")

    # Eval() to switch to inference mode
    model = AutoModel.from_pretrained(MODEL_DIR).eval()

    # Run graph transformations
    model = bitlinear.graph_transform(model)

    # Pack weights
    weights_file = MODEL_DIR / "model.safetensors"
    with safe_open(str(weights_file), framework="pt", device="cpu") as weights:
        print("TODO: Pack weights")
        print(weights.keys()[0])
    #     for layer in weights.keys():
    #         # Pack projection weights
    #         tensor = weights.get_tensor(layer)
    #         if "proj" in layer:
    #             packer.pack_ternary(tensor)
    #         else:
    #             packer.pack_norm(tensor)
