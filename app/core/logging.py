import logging


def configure_logging(level: str) -> None:
    """Configure the service logger without changing server/root handlers."""
    logger = logging.getLogger("sanad_ai")
    logger.setLevel(level)
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
