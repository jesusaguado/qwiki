import logging

from src.index.service import IndexService
from src.storage.reset import reset_all_storage

logger = logging.getLogger(__name__)


class ResetIndexPipeline:
    @staticmethod
    def run() -> None:
        if not IndexService.exists():
            logger.warning("Some index artifact missing. Trying reset anyway")
        reset_all_storage()
