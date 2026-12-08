"""アプリの組み立てと起動（DES-017、T-083）。

`python -m src.main` で起動する（リポジトリのいちばん上のフォルダで実行する）。

- YOLO のモデルを、ウィンドウを表示する前に読み込む（DES-017、NFR-001）。
- モデルを読み込めないときは、モデルファイルの場所を含むエラーメッセージを表示して終了する
  （6章、design.md 9章 D-09）。
- Camera・Extractor・PhysicsWorld・GameController・MainWindow を組み立て、最初の対戦を始める。

対応REQ: REQ-003（モデルの読み込み）、NFR-001
"""

import logging
import random
import sys

from PyQt5.QtWidgets import QApplication, QMessageBox

from src.game import config
from src.game.controller import GameController
from src.physics.world import PhysicsWorld
from src.ui.main_window import MainWindow
from src.vision.camera import Camera
from src.vision.extraction import Extractor, ModelLoadError

logger = logging.getLogger(__name__)

APP_TITLE = "〈アプリ名〉"  # 仮称（正式名は requirements.md TBD-22 で決める）
MODEL_ERROR_TITLE = "モデルの読み込みエラー"


def show_model_error(error: ModelLoadError) -> None:
    """モデルファイルを読み込めなかったことを表示する（6章、D-09）。

    ModelLoadError のメッセージにはモデルファイルの場所が含まれる（DES-003）。
    """
    QMessageBox.critical(None, MODEL_ERROR_TITLE, f"{error}\n\nアプリを終了します。")


def main(argv: list[str] | None = None) -> int:
    """アプリを起動し、終了コードを返す（0: 正常終了、1: モデルの読み込み失敗）。"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_TITLE)

    # モデルはウィンドウを表示する前に読み込む（DES-017、NFR-001）
    try:
        extractor = Extractor(
            config.MODEL_PATH, config.YOLO_SCORE_MIN, config.CLASSIC_MIN_AREA_RATIO,
            fastsam_model_path=config.FASTSAM_MODEL_PATH, fastsam_params=config.FASTSAM_PARAMS,
        )
    except ModelLoadError as e:
        logger.error("モデルを読み込めないため終了します: %s", e)
        show_model_error(e)
        return 1

    camera = Camera()
    controller = GameController(
        camera,
        extractor,
        lambda: PhysicsWorld(config.PHYSICS_CONFIG),
        random.Random(),  # 先攻は標準ライブラリの乱数で決める（AC-001-1, AC-001-4）
        config,
    )
    window = MainWindow(controller)
    window.setWindowTitle(APP_TITLE)
    app.aboutToQuit.connect(camera.close)

    controller.start()  # 先攻を決め、カメラを開く
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
