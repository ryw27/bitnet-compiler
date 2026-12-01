"""BitNet compiler CLI entry point."""

import sys
from pathlib import Path

import click
from loguru import logger
from safetensors import safe_open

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

    weights = MODEL_DIR / "model.safetensors"
    with safe_open(str(weights), framework="pt", device="cpu") as model:
        # All 30 layers share the same structure
        # model.eval()
        # first_tensor = f.get_tensor(f.keys()[0])
        # print(f.keys()[0], tuple(first_tensor.shape), first_tensor.dtype)
        # last_tensor = f.get_tensor(f.keys()[-1])
        # print(f.keys()[-1], tuple(last_tensor.shape), last_tensor.dtype)
        # for k in list(f.keys()):
        #     t = f.get_tensor(k)
        #     print(k, tuple(t.shape), t.dtype)
        key = model.keys()[3]
        tensor = model.get_tensor(key)
        logger.info("{}  shape={}  dtype={}", key, tuple(tensor.shape), tensor.dtype)
