"""M4 game の GameController（DES-014）のテスト。

T-061: GameState（design.md 5章）・GameView（design.md 3.3）のデータ型と、
GameController 用の偽物（tests/fakes.py）の動作を確認する。
T-063: GameController 1: 対戦の開始とカメラの失敗・再試行。
T-065: GameController 2: 撮影・確認・撮り直し・候補の作成。
"""

import dataclasses
import importlib
import types
import unittest

import cv2
import numpy as np

from src.physics.world import Pose
from src.shape.piece_shape import PieceShape
from src.game import config
from src.vision.extraction import Candidate, ExtractionResult
from tests.fakes import FakeCamera, FakeExtractor, FakeWorld, FakeWorldFactory

GAME_STATES = {
    "CAMERA_ERROR", "CAMERA", "REVIEW", "SELECT",
    "SCROLLING", "AIMING", "SIMULATING", "RESULT",
}

GAME_VIEW_FIELDS = [
    "state", "turn_player", "wins", "preview_frame", "shot_image", "thumbnails",
    "message", "view_top_y", "held_piece", "placed_pieces", "remaining_seconds",
    "time_warning", "winner", "result_message",
]


def load_controller_module():
    """src.game.controller を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.game.controller")


def make_square_shape(size: float = 100.0) -> PieceShape:
    half = size / 2
    vertices = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64)
    cutout = np.zeros((int(size), int(size), 4), dtype=np.uint8)
    return PieceShape(vertices=vertices, area=size * size, length=float(np.hypot(size, size)),
                      scale=1.0, cutout=cutout, centroid_in_cutout=(half, half))


class TestGameState(unittest.TestCase):
    def test_req_001_game_state_has_eight_states(self):
        """REQ-001〜REQ-009（design.md 5章）: GameState は8つの状態を持つ。"""
        GameState = load_controller_module().GameState
        self.assertEqual({state.name for state in GameState}, GAME_STATES)
        self.assertEqual(len(list(GameState)), 8)


class TestGameView(unittest.TestCase):
    def test_req_001_game_view_has_fields_of_design_3_3(self):
        """REQ-001〜REQ-009（design.md 3.3）: GameView は 3.3 のフィールドを持つデータクラス。"""
        GameView = load_controller_module().GameView
        self.assertTrue(dataclasses.is_dataclass(GameView))
        self.assertEqual({field.name for field in dataclasses.fields(GameView)}, set(GAME_VIEW_FIELDS))

    def test_req_001_game_view_can_be_built_with_fields(self):
        """REQ-001, REQ-006, REQ-008, REQ-009: GameView を 3.3 のフィールドで作り、値を読み出せる。"""
        module = load_controller_module()
        shape = make_square_shape()
        held = (shape, Pose(640.0, 80.0, 0.0))
        placed = [(shape, Pose(640.0, 500.0, 15.0))]
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        thumbnail = np.zeros((50, 50, 4), dtype=np.uint8)
        values = {
            "state": module.GameState.AIMING,
            "turn_player": 2,
            "wins": (1, 0),
            "preview_frame": frame,
            "shot_image": frame,
            "thumbnails": [thumbnail],
            "message": "物体が見つかりません",
            "view_top_y": -80.0,
            "held_piece": held,
            "placed_pieces": placed,
            "remaining_seconds": 30,
            "time_warning": False,
            "winner": None,
            "result_message": None,
        }
        view = module.GameView(**values)
        for name, expected in values.items():
            with self.subTest(field=name):
                self.assertIs(getattr(view, name), expected)


class TestFakes(unittest.TestCase):
    """偽物そのものの動作の確認（GameController のテストの前提）。"""

    def test_req_002_fake_camera_open_and_read(self):
        """REQ-002: FakeCamera は open の成否と read の結果を指定できる。"""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        camera = FakeCamera(open_results=[False, True], frame=frame)
        self.assertFalse(camera.open())
        self.assertIsNone(camera.read())
        self.assertTrue(camera.open())
        self.assertIs(camera.read(), frame)
        camera.frame = None
        self.assertIsNone(camera.read())
        self.assertTrue(camera.open())  # 使い切った後は最後の値
        self.assertEqual(camera.open_calls, 3)
        camera.close()
        self.assertFalse(camera.is_opened())

    def test_req_003_fake_extractor_returns_result_or_raises(self):
        """REQ-003: FakeExtractor は返す結果や例外を指定でき、渡された画像を記録する。"""
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        result = object()
        extractor = FakeExtractor(result=result)
        self.assertIs(extractor.extract_candidates(image), result)
        extractor.error = RuntimeError("予期しない例外")
        with self.assertRaises(RuntimeError):
            extractor.extract_candidates(image)
        self.assertEqual(len(extractor.images), 2)

    def test_req_007_fake_world_records_calls_and_returns_flags(self):
        """REQ-007, REQ-008: FakeWorld は判定の値を指定でき、呼び出しを記録する。"""
        world = FakeWorld(floor_contact=True, settled=False)
        self.assertTrue(world.has_floor_contact())
        self.assertFalse(world.is_settled())
        world.settled = True
        self.assertTrue(world.is_settled())

        shape = make_square_shape()
        first = world.add_piece(shape, Pose(640.0, 80.0, 0.0))
        world.freeze()
        world.resume()
        second = world.add_piece(shape, Pose(600.0, 80.0, 10.0))
        self.assertNotEqual(first, second)
        self.assertEqual(set(world.poses()), {first, second})
        world.clear()
        self.assertEqual(world.poses(), {})
        self.assertEqual(world.call_names(), ["add_piece", "freeze", "resume", "add_piece", "clear"])

    def test_req_009_fake_world_factory_makes_new_world_each_time(self):
        """REQ-009: FakeWorldFactory は呼ばれるたびに新しい FakeWorld を作り、記録する。"""
        factory = FakeWorldFactory(settled=True)
        first = factory()
        second = factory()
        self.assertIsNot(first, second)
        self.assertIs(factory.last, second)
        self.assertTrue(second.is_settled())



class FakeRng:
    """random.Random の代わり。choice() は chosen を返し、渡された候補を記録する。"""

    def __init__(self, chosen: int):
        self.chosen = chosen
        self.choice_args = []

    def choice(self, seq):
        self.choice_args.append(list(seq))
        return self.chosen


def make_frame() -> np.ndarray:
    """カメラの1フレーム（BGR）。中身で区別できるよう一部に色を付ける。"""
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[100:200, 300:500] = (0, 128, 255)
    return frame


class ControllerTestCase(unittest.TestCase):
    def make_controller(self, open_results=True, frame=None, chosen=1):
        """偽物を注入した GameController を作る。偽物は属性 fakes から参照する。"""
        GameController = load_controller_module().GameController
        self.fakes = types.SimpleNamespace(
            camera=FakeCamera(open_results=open_results, frame=frame),
            extractor=FakeExtractor(),
            world_factory=FakeWorldFactory(),
            rng=FakeRng(chosen),
        )
        return GameController(self.fakes.camera, self.fakes.extractor,
                              self.fakes.world_factory, self.fakes.rng, config)

    def state(self, name: str):
        return getattr(load_controller_module().GameState, name)


class TestStartAndCamera(ControllerTestCase):
    """T-063: 対戦の開始とカメラの失敗・再試行。"""

    def test_req_001_start_opens_camera_and_turn_player_is_rng_choice(self):
        """REQ-001 AC-001-1, REQ-002 AC-002-5: start() でカメラが開けば CAMERA、turn_player は rng.choice([1, 2])。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.make_controller(frame=make_frame(), chosen=chosen)
                controller.start()
                view = controller.view()
                self.assertEqual(view.state, self.state("CAMERA"))
                self.assertEqual(view.turn_player, chosen)
                self.assertEqual(self.fakes.rng.choice_args, [[1, 2]])
                self.assertGreaterEqual(self.fakes.camera.open_calls, 1)

    def test_req_002_tick_in_camera_puts_frame_in_preview(self):
        """REQ-002 AC-002-1: CAMERA で tick すると view().preview_frame にカメラの画像が入る。"""
        frame = make_frame()
        controller = self.make_controller(frame=frame)
        controller.start()
        controller.tick(1 / 60)
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertIsNotNone(view.preview_frame)
        np.testing.assert_array_equal(view.preview_frame, frame)

        # 次のフレームに変われば表示も変わる（リアルタイムの表示）
        next_frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
        self.fakes.camera.frame = next_frame
        controller.tick(1 / 60)
        np.testing.assert_array_equal(controller.view().preview_frame, next_frame)

    def test_req_002_start_without_camera_goes_to_camera_error_with_message(self):
        """REQ-002 AC-002-4: カメラが開けなければ CAMERA_ERROR になり、message がある。"""
        controller = self.make_controller(open_results=False, frame=make_frame(), chosen=2)
        controller.start()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA_ERROR"))
        self.assertIsInstance(view.message, str)
        self.assertTrue(view.message)
        self.assertEqual(view.turn_player, 2)

    def test_req_002_read_none_in_camera_goes_to_camera_error(self):
        """REQ-002 AC-002-4: CAMERA 中に read() が None になったら CAMERA_ERROR になる。"""
        controller = self.make_controller(frame=make_frame())
        controller.start()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("CAMERA"))
        self.fakes.camera.frame = None
        controller.tick(1 / 60)
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA_ERROR"))
        self.assertTrue(view.message)

    def test_req_002_retry_camera_success_goes_to_camera(self):
        """REQ-002 AC-002-7: CAMERA_ERROR で retry_camera() が成功すれば CAMERA になる。"""
        frame = make_frame()
        controller = self.make_controller(open_results=[False, True], frame=frame)
        controller.start()
        self.assertEqual(controller.view().state, self.state("CAMERA_ERROR"))
        controller.retry_camera()
        self.assertEqual(controller.view().state, self.state("CAMERA"))
        controller.tick(1 / 60)
        np.testing.assert_array_equal(controller.view().preview_frame, frame)

    def test_req_002_retry_camera_failure_stays_camera_error(self):
        """REQ-002 AC-002-7: CAMERA_ERROR で retry_camera() が失敗すれば CAMERA_ERROR のまま。"""
        controller = self.make_controller(open_results=[False, False, False], frame=make_frame())
        controller.start()
        controller.retry_camera()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA_ERROR"))
        self.assertTrue(view.message)
        controller.retry_camera()
        self.assertEqual(controller.view().state, self.state("CAMERA_ERROR"))
        self.assertEqual(self.fakes.camera.open_calls, 3)


    def test_req_002_retry_camera_keeps_turn_player(self):
        """REQ-002 AC-002-8: CAMERA_ERROR の表示中と retry_camera() の前後で turn_player が変わらない（1ターン目）。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.make_controller(open_results=[False, False, True], frame=make_frame(),
                                                  chosen=chosen)
                controller.start()
                self.assertEqual(controller.view().turn_player, chosen)
                controller.tick(1 / 60)  # 表示中
                self.assertEqual(controller.view().turn_player, chosen)
                controller.retry_camera()  # 失敗
                self.assertEqual(controller.view().state, self.state("CAMERA_ERROR"))
                self.assertEqual(controller.view().turn_player, chosen)
                controller.retry_camera()  # 成功
                self.assertEqual(controller.view().state, self.state("CAMERA"))
                self.assertEqual(controller.view().turn_player, chosen)
                self.assertEqual(self.fakes.rng.choice_args, [[1, 2]])  # 先攻を決め直さない

    def test_req_001_view_has_turn_player_in_camera_and_camera_error(self):
        """REQ-001 AC-001-3: CAMERA・CAMERA_ERROR の view() に turn_player（1 または 2）が入っている。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.make_controller(frame=make_frame(), chosen=chosen)
                controller.start()
                controller.tick(1 / 60)
                view = controller.view()
                self.assertEqual(view.state, self.state("CAMERA"))
                self.assertEqual(view.turn_player, chosen)

                self.fakes.camera.frame = None
                controller.tick(1 / 60)
                view = controller.view()
                self.assertEqual(view.state, self.state("CAMERA_ERROR"))
                self.assertEqual(view.turn_player, chosen)



# --- T-065 ---

CAMERA_FRAME_SHAPE = (480, 640, 3)  # 正規化前のカメラの映像（長辺 640）
NORMALIZED_SHAPE = (960, 1280, 3)  # 長辺 1280 に正規化した撮影画像（design.md 9章 D-05）


def make_camera_frame() -> np.ndarray:
    frame = np.full(CAMERA_FRAME_SHAPE, 230, dtype=np.uint8)
    frame[150:330, 220:420] = (40, 160, 230)
    return frame


def make_candidate(cx: int, cy: int, radius: int, image_shape=NORMALIZED_SHAPE[:2]) -> Candidate:
    """撮影画像（正規化後）の (cx, cy) を中心とする、ひし形の物体の候補。

    切り抜き画像は外接長方形の大きさで、ひし形の外側は透明（背景除去済み）。
    """
    contour = np.array([[cx, cy - radius], [cx + radius, cy], [cx, cy + radius], [cx - radius, cy]],
                       dtype=np.float64)
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [contour.astype(np.int32)], 255)
    x, y, w, h = cx - radius, cy - radius, 2 * radius + 1, 2 * radius + 1
    cutout = np.zeros((h, w, 4), dtype=np.uint8)
    cutout[:, :, :3] = (40, 160, 230)
    cutout[:, :, 3] = mask[y:y + h, x:x + w]
    return Candidate(mask=mask, contour=contour, cutout=cutout, bbox=(x, y, w, h), source="yolo", score=0.9)


def make_result(count: int) -> ExtractionResult:
    """候補 count 個の抽出結果。0個なら method="none"。大きさの異なる候補を左から並べる。"""
    if count == 0:
        return ExtractionResult(candidates=[], method="none")
    candidates = [make_candidate(200 + 300 * i, 480, 60 + 40 * i) for i in range(count)]
    return ExtractionResult(candidates=candidates, method="yolo")


class ShootTestCase(ControllerTestCase):
    def make_reviewing(self, result=None, chosen=2):
        """撮影して REVIEW になった GameController。抽出結果は result（既定は候補2つ）。"""
        controller = self.make_controller(frame=make_camera_frame(), chosen=chosen)
        self.fakes.extractor.result = make_result(2) if result is None else result
        controller.start()
        controller.tick(1 / 60)
        controller.shoot()
        return controller


class TestShootAndReview(ShootTestCase):
    """T-065: 撮影・確認・撮り直し。"""

    def test_req_002_shoot_goes_to_review_with_normalized_image(self):
        """REQ-002 AC-002-2: shoot() で REVIEW になり、shot_image は長辺1280に正規化された画像。"""
        controller = self.make_reviewing()
        view = controller.view()
        self.assertEqual(view.state, self.state("REVIEW"))
        self.assertIsNotNone(view.shot_image)
        self.assertEqual(view.shot_image.shape, NORMALIZED_SHAPE)
        self.assertEqual(view.shot_image.dtype, np.uint8)

    def test_req_002_retake_in_review_goes_to_camera(self):
        """REQ-002 AC-002-3: REVIEW で retake() すると CAMERA に戻る。"""
        controller = self.make_reviewing()
        controller.retake()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertEqual(view.turn_player, 2)
        controller.tick(1 / 60)
        np.testing.assert_array_equal(controller.view().preview_frame, make_camera_frame())


class TestConfirmShot(ShootTestCase):
    """T-065: 確定・候補の作成・選択画面の撮り直し。"""

    def test_req_004_confirm_with_two_candidates_shows_two_bgra_thumbnails(self):
        """REQ-004 AC-004-1, REQ-003 AC-003-1: 候補2つで SELECT になり、thumbnails が2枚（BGRA、背景除去済み）。"""
        controller = self.make_reviewing(make_result(2))
        controller.confirm_shot()
        view = controller.view()
        self.assertEqual(view.state, self.state("SELECT"))
        self.assertEqual(len(view.thumbnails), 2)
        for thumbnail in view.thumbnails:
            self.assertEqual(thumbnail.ndim, 3)
            self.assertEqual(thumbnail.shape[2], 4)
            self.assertEqual(thumbnail.dtype, np.uint8)
            alpha = thumbnail[:, :, 3]
            self.assertTrue((alpha == 0).any())  # 背景（ひし形の外側）は透明
            self.assertTrue((alpha == 255).any())  # 物体は不透明
        # Extractor には正規化した撮影画像が渡される（DES-002, DES-003）
        self.assertEqual(len(self.fakes.extractor.images), 1)
        self.assertEqual(self.fakes.extractor.images[0].shape, NORMALIZED_SHAPE)

    def test_req_004_single_candidate_stays_in_select_until_chosen(self):
        """REQ-004 AC-004-3: 候補が1つでも SELECT になり、選択するまで AIMING にならない。"""
        controller = self.make_reviewing(make_result(1))
        controller.confirm_shot()
        self.assertEqual(controller.view().state, self.state("SELECT"))
        self.assertEqual(len(controller.view().thumbnails), 1)
        for _ in range(120):  # 2秒分
            controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SELECT"))

    def test_req_003_no_candidate_shows_message_and_returns_to_camera(self):
        """REQ-003 AC-003-3: 候補が0個（method == "none"）なら message があり CAMERA に戻る。対戦の状態は変えない。"""
        controller = self.make_reviewing(make_result(0), chosen=2)
        controller.confirm_shot()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertIsInstance(view.message, str)
        self.assertTrue(view.message)
        self.assertEqual(view.turn_player, 2)
        self.assertEqual(view.placed_pieces, [])
        self.assertEqual(view.thumbnails, [])

    def test_req_003_extractor_error_is_treated_as_no_candidate(self):
        """REQ-003 AC-003-3（6章）: Extractor が例外を出したら、候補0個と同じ扱い（message があり CAMERA）。"""
        controller = self.make_reviewing(chosen=1)
        self.fakes.extractor.error = RuntimeError("OpenCV の内部エラーのつもり")
        with self.assertLogs(level="ERROR"):  # 例外は握りつぶさずログに出す（6章）
            controller.confirm_shot()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertTrue(view.message)
        self.assertEqual(view.turn_player, 1)
        self.assertEqual(view.placed_pieces, [])
        self.assertEqual(view.thumbnails, [])

    def test_req_004_retake_in_select_discards_candidates(self):
        """REQ-004 AC-004-4: SELECT で retake() すると候補が破棄されて CAMERA になり、turn_player は変わらない。"""
        controller = self.make_reviewing(make_result(2), chosen=2)
        controller.confirm_shot()
        controller.retake()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertEqual(view.thumbnails, [])
        self.assertEqual(view.turn_player, 2)
        # 撮り直して1つだけ見つかれば、前の2つは残っていない
        self.fakes.extractor.result = make_result(1)
        controller.tick(1 / 60)
        controller.shoot()
        controller.confirm_shot()
        self.assertEqual(len(controller.view().thumbnails), 1)

    def test_req_006_remaining_seconds_is_none_before_aiming(self):
        """REQ-006 AC-006-16: CAMERA・REVIEW・SELECT・CAMERA_ERROR の間、remaining_seconds が None。"""
        controller = self.make_controller(frame=make_camera_frame())
        self.fakes.extractor.result = make_result(2)
        controller.start()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("CAMERA"))
        self.assertIsNone(controller.view().remaining_seconds)
        controller.shoot()
        self.assertEqual(controller.view().state, self.state("REVIEW"))
        self.assertIsNone(controller.view().remaining_seconds)
        controller.confirm_shot()
        self.assertEqual(controller.view().state, self.state("SELECT"))
        for _ in range(60):
            controller.tick(1 / 60)
        self.assertIsNone(controller.view().remaining_seconds)
        controller.retake()
        self.fakes.camera.frame = None
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("CAMERA_ERROR"))
        self.assertIsNone(controller.view().remaining_seconds)

    def test_req_001_view_has_turn_player_in_review_and_select(self):
        """REQ-001 AC-001-3: REVIEW・SELECT の view() に turn_player が入っている。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.make_reviewing(make_result(2), chosen=chosen)
                self.assertEqual(controller.view().state, self.state("REVIEW"))
                self.assertEqual(controller.view().turn_player, chosen)
                controller.confirm_shot()
                self.assertEqual(controller.view().state, self.state("SELECT"))
                self.assertEqual(controller.view().turn_player, chosen)


if __name__ == "__main__":
    unittest.main()
