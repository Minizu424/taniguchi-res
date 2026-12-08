"""M4 game の GameController（DES-014）のテスト。

T-061: GameState（design.md 5章）・GameView（design.md 3.3）のデータ型と、
GameController 用の偽物（tests/fakes.py）の動作を確認する。
T-063: GameController 1: 対戦の開始とカメラの失敗・再試行。
T-065: GameController 2: 撮影・確認・撮り直し・候補の作成。
T-067: GameController 3: 選択・スクロール・落下前の操作。
T-069: GameController 4: 落下・静止・ターン交代。
T-071: GameController 5: 崩壊と勝敗。
T-073: GameController 6: 再対戦。
T-091: GameView の placed_players（CR-001）。
"""

import dataclasses
import importlib
import types
import unittest

import cv2
import numpy as np

from src.physics.world import Pose
from src.shape.piece_shape import PieceShape, SizeParams
from src.game import config
from src.shape.piece_shape import build_piece_shape, make_thumbnail
from src.vision.extraction import Candidate, ExtractionResult
from tests.fakes import FakeCamera, FakeExtractor, FakeWorld, FakeWorldFactory

# テスト用の大きさのパラメータ。config.SIZE_PARAMS は試遊で見直す暫定値（TBD-27、CR-002）のため、
# その値に依存しないよう、テストではこの固定の値を使う。偽の候補（半径 60px・100px の円など）が
# 面積・長さの上限・下限に張り付かず、候補ごとに違う大きさになる値にしてある。
TEST_SIZE_PARAMS = SizeParams(
    base_scale=0.5,
    area_min=2500.0,
    area_max=37500.0,
    length_min=50.0,
    length_max=250.0,
    max_vertices=config.MAX_VERTICES,
)
# GameController に渡す config。SIZE_PARAMS だけを TEST_SIZE_PARAMS に差し替え、ほかは config と同じ値にする。
TEST_CONFIG = types.SimpleNamespace(
    **{name: getattr(config, name) for name in dir(config) if name.isupper()},
)
TEST_CONFIG.SIZE_PARAMS = TEST_SIZE_PARAMS

GAME_STATES = {
    "CAMERA_ERROR", "CAMERA", "REVIEW", "SELECT",
    "SCROLLING", "AIMING", "SIMULATING", "RESULT",
}

GAME_VIEW_FIELDS = [
    "state", "turn_player", "wins", "preview_frame", "shot_image", "thumbnails",
    "message", "view_top_y", "held_piece", "placed_pieces", "remaining_seconds",
    "time_warning", "winner", "result_message",
    "placed_players",  # design.md v0.6（CR-001、T-091）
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
    def make_controller(self, open_results=True, frame=None, chosen=1, world_kwargs=None):
        """偽物を注入した GameController を作る。偽物は属性 fakes から参照する。

        world_kwargs は FakeWorld に渡す値（例: {"top_y": 200.0} でタワーの最上部を指定する）。
        """
        GameController = load_controller_module().GameController
        self.fakes = types.SimpleNamespace(
            camera=FakeCamera(open_results=open_results, frame=frame),
            extractor=FakeExtractor(),
            world_factory=FakeWorldFactory(**(world_kwargs or {})),
            rng=FakeRng(chosen),
        )
        return GameController(self.fakes.camera, self.fakes.extractor,
                              self.fakes.world_factory, self.fakes.rng, TEST_CONFIG)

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



# --- T-067 ---

DROP_SCREEN_Y = float(config.DROP_CENTROID_SCREEN_Y)  # 80
TOWER_TOP_NO_SCROLL = 550.0  # 土台の上面。余白は十分（150px 以上）
TOWER_TOP_SCROLL = 200.0  # 落下開始の高さに近い。余白が 150px 未満になる
WORLD_CHANGING_CALLS = {"add_piece", "step", "resume", "clear"}  # 位置・速度を変えうる呼び出し


def expected_shape(index: int, count: int = 2):
    """make_result(count) の index 番目の候補から作られるゲーム内形状。"""
    return build_piece_shape(make_result(count).candidates[index], TEST_SIZE_PARAMS)


def bottom_offset(shape) -> float:
    """角度0の形状の、重心から下端までの距離（下向きが正。DES-013 の piece_bottom_offset）。"""
    return float(np.max(shape.vertices[:, 1]))


class AimingTestCase(ControllerTestCase):
    def make_selecting(self, tower_top_y=TOWER_TOP_NO_SCROLL, chosen=1, count=2):
        """候補 count 個の SELECT になった GameController。タワーの最上部は tower_top_y。"""
        controller = self.make_controller(frame=make_camera_frame(), chosen=chosen,
                                          world_kwargs={"top_y": tower_top_y})
        self.fakes.extractor.result = make_result(count)
        controller.start()
        controller.tick(1 / 60)
        controller.shoot()
        controller.confirm_shot()
        self.assertEqual(controller.view().state, self.state("SELECT"))
        return controller

    def world_calls_since(self, start: int) -> list:
        calls = []
        for world in self.fakes.world_factory.worlds:
            calls.extend(world.call_names())
        return calls[start:]

    def world_call_count(self) -> int:
        return sum(len(world.calls) for world in self.fakes.world_factory.worlds)

    def assertPoseEqual(self, actual, expected):
        self.assertAlmostEqual(actual.x, expected.x, delta=1e-9)
        self.assertAlmostEqual(actual.y, expected.y, delta=1e-9)
        self.assertAlmostEqual(actual.angle_deg, expected.angle_deg, delta=1e-9)


class TestSelectCandidate(AimingTestCase):
    """T-067: 候補の選択。"""

    def test_req_004_select_candidate_uses_chosen_shape(self):
        """REQ-004 AC-004-2, REQ-005 AC-005-1: select_candidate(1) で2番目の候補の形状が held_piece になる。"""
        controller = self.make_selecting()
        controller.select_candidate(1)
        view = controller.view()
        self.assertIsNotNone(view.held_piece)
        shape, pose = view.held_piece
        np.testing.assert_allclose(shape.vertices, expected_shape(1).vertices)
        self.assertNotAlmostEqual(expected_shape(0).length, expected_shape(1).length)  # 2つの候補は大きさが違う
        # 初期位置は画面中央・角度0、重心の画面 y は落下開始の高さ（D-08, AC-006-7）
        self.assertAlmostEqual(pose.x, 640.0, delta=1e-9)
        self.assertAlmostEqual(pose.y - view.view_top_y, DROP_SCREEN_Y, delta=1e-9)
        self.assertAlmostEqual(pose.angle_deg, 0.0, delta=1e-9)


class TestAimingWithoutScroll(AimingTestCase):
    """T-067: 余白が十分なとき（スクロールなし）。"""

    def test_req_006_enough_gap_goes_to_aiming_with_30_seconds(self):
        """REQ-006 AC-006-13: 余白が150px 以上なら AIMING になり、remaining_seconds が30。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_NO_SCROLL)
        controller.select_candidate(0)
        view = controller.view()
        self.assertEqual(view.state, self.state("AIMING"))
        self.assertEqual(view.remaining_seconds, 30)
        self.assertAlmostEqual(view.view_top_y, 0.0, delta=1e-9)

    def test_req_006_held_piece_is_not_added_to_world_while_aiming(self):
        """REQ-006 AC-006-3: AIMING 中は held_piece が add_piece されていない（重力が働かない）。"""
        controller = self.make_selecting()
        controller.select_candidate(0)
        before = controller.view().held_piece[1]
        for _ in range(60):
            controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("AIMING"))
        self.assertNotIn("add_piece", self.world_calls_since(0))
        self.assertPoseEqual(controller.view().held_piece[1], before)  # 落ちていない

    def test_req_006_view_top_y_does_not_change_while_aiming(self):
        """REQ-006 AC-006-23: AIMING 中は view_top_y が変わらない（操作・時間の経過があっても）。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL)
        controller.select_candidate(0)
        for _ in range(30):  # スクロールを終える
            controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("AIMING"))
        top = controller.view().view_top_y
        controller.key_move(+1, False)
        controller.rotate_key(+1, True, False)
        for _ in range(30):
            controller.tick(1 / 60)
        controller.rotate_key(+1, False, False)
        controller.wheel(120)
        self.assertEqual(controller.view().state, self.state("AIMING"))
        self.assertEqual(controller.view().view_top_y, top)


class TestScrolling(AimingTestCase):
    """T-067: 余白が足りないとき（ターン開始時のスクロール）。"""

    def test_req_006_small_gap_scrolls_up_for_half_second_then_aiming(self):
        """REQ-006 AC-006-9, AC-006-24: 余白が150px 未満なら SCROLLING になり、0.5秒かけて上へ連続的に動き、AIMING になる。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL)
        controller.select_candidate(0)
        view = controller.view()
        self.assertEqual(view.state, self.state("SCROLLING"))
        tops = [view.view_top_y]
        for _ in range(4):  # 0.1 秒 × 4（まだスクロール中）
            controller.tick(0.1)
            self.assertEqual(controller.view().state, self.state("SCROLLING"))
            tops.append(controller.view().view_top_y)
        controller.tick(0.1)  # 計0.5秒
        view = controller.view()
        self.assertEqual(view.state, self.state("AIMING"))
        tops.append(view.view_top_y)
        # 上方向（view_top_y が減る向き）に、少しずつ動く
        steps = np.diff(tops)
        self.assertTrue(np.all(steps < 0), tops)
        self.assertLess(np.max(np.abs(steps)), abs(tops[-1] - tops[0]))  # 一度に切り替えない
        # スクロール後は余白が150px 以上（AC-006-9）
        shape = expected_shape(0)
        gap = (TOWER_TOP_SCROLL - view.view_top_y) - (DROP_SCREEN_Y + bottom_offset(shape))
        self.assertGreaterEqual(gap, config.MIN_GAP - 1e-6)

    def test_req_006_operations_are_ignored_while_scrolling(self):
        """REQ-006 AC-006-28: SCROLLING 中の移動・回転・落下の操作で held_piece の位置・角度が変わらず、remaining_seconds が None。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL)
        controller.select_candidate(0)
        self.assertEqual(controller.view().state, self.state("SCROLLING"))
        start_pose = controller.view().held_piece[1]
        start_screen_y = start_pose.y - controller.view().view_top_y
        self.assertIsNone(controller.view().remaining_seconds)
        controller.drag_start(640.0, DROP_SCREEN_Y)
        controller.drag_move(900.0, DROP_SCREEN_Y)
        controller.drag_end()
        controller.key_move(+1, False)
        controller.rotate_key(+1, True, False)
        controller.wheel(120)
        controller.drop()
        controller.tick(0.2)
        view = controller.view()
        self.assertEqual(view.state, self.state("SCROLLING"))
        self.assertIsNone(view.remaining_seconds)
        pose = view.held_piece[1]
        self.assertAlmostEqual(pose.x, start_pose.x, delta=1e-9)
        self.assertAlmostEqual(pose.angle_deg, start_pose.angle_deg, delta=1e-9)
        self.assertAlmostEqual(pose.y - view.view_top_y, start_screen_y, delta=1e-9)  # 画面上の高さは固定
        controller.rotate_key(+1, False, False)
        controller.tick(0.3)  # スクロール終了。回転キーは離してあるので回らない
        view = controller.view()
        self.assertEqual(view.state, self.state("AIMING"))
        self.assertAlmostEqual(view.held_piece[1].angle_deg, 0.0, delta=1e-9)
        self.assertNotIn("add_piece", self.world_calls_since(0))  # 落下していない

    def test_req_006_timer_starts_when_aiming_starts(self):
        """REQ-006 AC-006-13: 計時はスクロールが終わって AIMING になってから始まる。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL)
        controller.select_candidate(0)
        controller.tick(0.25)
        controller.tick(0.25)  # 計0.5秒でスクロール終了
        self.assertEqual(controller.view().state, self.state("AIMING"))
        self.assertEqual(controller.view().remaining_seconds, 30)
        controller.tick(0.5)
        self.assertEqual(controller.view().remaining_seconds, 30)  # 29.5 秒（切り上げ）
        controller.tick(0.5)
        self.assertEqual(controller.view().remaining_seconds, 29)  # AIMING になってから1秒

    def test_req_006_scroll_does_not_touch_physics(self):
        """REQ-006 AC-006-10: スクロールの前後で FakeWorld の位置・速度を変える呼び出しがない。"""
        controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL)
        start = len(self.world_calls_since(0))
        controller.select_candidate(0)
        for _ in range(40):
            controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("AIMING"))
        changed = [name for name in self.world_calls_since(start) if name in WORLD_CHANGING_CALLS]
        self.assertEqual(changed, [])

    def test_req_001_view_has_turn_player_in_scrolling_and_aiming(self):
        """REQ-001 AC-001-3: SCROLLING・AIMING の view() に turn_player が入っている。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.make_selecting(tower_top_y=TOWER_TOP_SCROLL, chosen=chosen)
                controller.select_candidate(0)
                self.assertEqual(controller.view().state, self.state("SCROLLING"))
                self.assertEqual(controller.view().turn_player, chosen)
                controller.tick(0.5)
                self.assertEqual(controller.view().state, self.state("AIMING"))
                self.assertEqual(controller.view().turn_player, chosen)



# --- T-069 ---

def pose_tuple(pose) -> tuple[float, float, float]:
    return (pose.x, pose.y, pose.angle_deg)


def placed_snapshot(view) -> list[tuple[float, float, float, float]]:
    """placed_pieces を比べやすい形（形状の面積と Pose）にする。"""
    return [(shape.area, *pose_tuple(pose)) for shape, pose in view.placed_pieces]


class TurnTestCase(AimingTestCase):
    @property
    def world(self):
        return self.fakes.world_factory.last

    def aim_ready(self, controller, result=None, index=0):
        """CAMERA から撮影・確定・選択して AIMING にする（スクロールがあれば終える）。"""
        self.assertEqual(controller.view().state, self.state("CAMERA"))
        self.fakes.extractor.result = make_result(2) if result is None else result
        controller.tick(1 / 60)
        controller.shoot()
        controller.confirm_shot()
        controller.select_candidate(index)
        if controller.view().state == self.state("SCROLLING"):
            controller.tick(config.SCROLL_SECONDS)
        self.assertEqual(controller.view().state, self.state("AIMING"))

    def drop_and_settle(self, controller):
        """AIMING から落下させ、静止させてターンを終える（崩壊なし）。"""
        controller.drop()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        self.world.settled = True
        controller.tick(1 / 60)
        self.world.settled = False

    def play_turn(self, controller, result=None):
        self.aim_ready(controller, result)
        self.drop_and_settle(controller)

    def collapse(self, controller):
        """AIMING から落下させ、床に触れさせて崩壊させる（静止はしていない）。"""
        controller.drop()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        self.world.floor_contact = True
        controller.tick(1 / 60)

    def start_match(self, chosen=1, tower_top_y=TOWER_TOP_NO_SCROLL):
        controller = self.make_controller(frame=make_camera_frame(), chosen=chosen,
                                          world_kwargs={"top_y": tower_top_y})
        controller.start()
        return controller


class TestDrop(TurnTestCase):
    """T-069: 落下。"""

    def test_req_006_drop_goes_to_simulating_and_adds_piece_at_current_pose(self):
        """REQ-006 AC-006-4: AIMING で drop() すると SIMULATING になり、その時点の位置・角度（ワールド座標）で add_piece が呼ばれる。"""
        controller = self.start_match(tower_top_y=TOWER_TOP_SCROLL)  # view_top_y ≠ 0 で換算を確かめる
        self.aim_ready(controller)
        self.assertNotEqual(controller.view().view_top_y, 0.0)
        controller.key_move(+1, False)
        controller.wheel(120 * 2)
        held_shape, held_pose = controller.view().held_piece  # ワールド座標
        controller.drop()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        self.assertEqual(self.world.call_names().count("add_piece"), 1)
        (added_shape, added_pose), = self.world.pieces.values()
        self.assertIs(added_shape, held_shape)
        self.assertAlmostEqual(added_pose.x, 640.0 + config.KEY_MOVE_PX, delta=1e-9)
        self.assertAlmostEqual(added_pose.y, DROP_SCREEN_Y + controller.view().view_top_y, delta=1e-9)
        self.assertAlmostEqual(added_pose.angle_deg, 2 * config.WHEEL_DEG_PER_NOTCH, delta=1e-9)
        for got, expected in zip(pose_tuple(added_pose), pose_tuple(held_pose)):
            self.assertAlmostEqual(got, expected, delta=1e-9)

    def test_req_006_time_out_drops_like_drop(self):
        """REQ-006 AC-006-14: 落下操作なしで制限時間が過ぎても、その時点の位置・角度で SIMULATING になる。"""
        controller = self.start_match()
        self.aim_ready(controller)
        controller.key_move(-1, False)
        held_pose = controller.view().held_piece[1]
        for _ in range(int(config.TIME_LIMIT_SECONDS / 0.5) - 1):  # 29.5 秒
            controller.tick(0.5)
        self.assertEqual(controller.view().state, self.state("AIMING"))
        self.assertNotIn("add_piece", self.world.call_names())
        controller.tick(0.5)  # 計30秒
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        (_, added_pose), = self.world.pieces.values()
        for got, expected in zip(pose_tuple(added_pose), pose_tuple(held_pose)):
            self.assertAlmostEqual(got, expected, delta=1e-9)

    def test_req_007_resume_before_add_piece_from_second_turn(self):
        """REQ-007 AC-007-6: 2ターン目以降の落下では add_piece の前に resume() が呼ばれる。"""
        controller = self.start_match()
        self.play_turn(controller)
        self.aim_ready(controller)
        start = len(self.world.calls)
        controller.drop()
        controller.tick(1 / 60)
        names = self.world.call_names()[start:]
        self.assertIn("resume", names)
        self.assertIn("add_piece", names)
        self.assertLess(names.index("resume"), names.index("add_piece"))

    def test_req_006_view_top_y_does_not_change_while_simulating(self):
        """REQ-006 AC-006-23: SIMULATING 中は、タワーが高くなっても view_top_y が変わらない。"""
        controller = self.start_match(tower_top_y=TOWER_TOP_SCROLL)
        self.aim_ready(controller)
        top = controller.view().view_top_y
        controller.drop()
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        self.world.top_y = 50.0  # 落下開始の高さのすぐ下まで積み上がった
        for _ in range(60):
            controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))
        self.assertEqual(controller.view().view_top_y, top)

    def test_req_001_view_has_turn_player_in_simulating(self):
        """REQ-001 AC-001-3: SIMULATING の view() に turn_player が入っている。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.start_match(chosen=chosen)
                self.aim_ready(controller)
                controller.drop()
                controller.tick(1 / 60)
                self.assertEqual(controller.view().state, self.state("SIMULATING"))
                self.assertEqual(controller.view().turn_player, chosen)


class TestTurnChange(TurnTestCase):
    """T-069: 静止とターン交代。"""

    def test_req_001_settled_freezes_and_changes_turn_to_camera(self):
        """REQ-001 AC-001-2, REQ-002 AC-002-5, REQ-007 AC-007-6: is_settled() が True で freeze()、ターン交代、CAMERA。"""
        controller = self.start_match(chosen=1)
        self.aim_ready(controller)
        controller.drop()
        controller.tick(1 / 60)
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("SIMULATING"))  # 静止するまで待つ
        self.assertNotIn("freeze", self.world.call_names())
        self.world.settled = True
        controller.tick(1 / 60)
        view = controller.view()
        self.assertIn("freeze", self.world.call_names())
        self.assertEqual(view.turn_player, 2)
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertIsNone(view.held_piece)
        self.assertEqual(len(view.placed_pieces), 1)  # 積まれたオブジェクトは残る

    def test_req_008_twenty_turns_without_collapse_do_not_end_match(self):
        """REQ-008 AC-008-9: 崩壊しない限り、ターン交代を20回続けても RESULT にならない。"""
        controller = self.start_match(chosen=2)
        expected_player = 2
        for turn in range(20):
            self.assertEqual(controller.view().turn_player, expected_player)
            self.play_turn(controller)
            expected_player = 3 - expected_player
            self.assertEqual(controller.view().state, self.state("CAMERA"), f"{turn + 1} ターン目の後")
        self.assertEqual(controller.view().turn_player, expected_player)
        self.assertEqual(len(controller.view().placed_pieces), 20)
        self.assertEqual(controller.view().wins, (0, 0))

    def test_req_002_camera_error_on_second_turn_keeps_match_state(self):
        """REQ-002 AC-002-8: 2ターン目にカメラの映像が取れず CAMERA_ERROR になっても、表示中と再試行の前後で turn_player と placed_pieces が変わらない。"""
        controller = self.start_match(chosen=1)
        self.play_turn(controller)
        self.assertEqual(controller.view().turn_player, 2)
        before = placed_snapshot(controller.view())
        self.assertEqual(len(before), 1)

        self.fakes.camera.frame = None  # カメラの映像が取れなくなる
        controller.tick(1 / 60)
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA_ERROR"))
        self.assertEqual(view.turn_player, 2)
        self.assertEqual(placed_snapshot(view), before)
        for _ in range(30):  # 表示中
            controller.tick(1 / 60)
        self.assertEqual(controller.view().turn_player, 2)
        self.assertEqual(placed_snapshot(controller.view()), before)

        self.fakes.camera.open_results = [False]  # 再試行に失敗
        controller.retry_camera()
        self.assertEqual(controller.view().state, self.state("CAMERA_ERROR"))
        self.assertEqual(controller.view().turn_player, 2)
        self.assertEqual(placed_snapshot(controller.view()), before)

        self.fakes.camera.open_results = [True]  # 再試行に成功
        self.fakes.camera.frame = make_camera_frame()
        controller.retry_camera()
        controller.tick(1 / 60)
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertEqual(view.turn_player, 2)
        self.assertEqual(placed_snapshot(view), before)
        self.assertNotIn("clear", self.world.call_names())

    def test_req_002_second_turn_candidates_exclude_first_turn(self):
        """REQ-002 AC-002-6: 2ターン目の SELECT の候補に1ターン目の候補が含まれない。"""
        controller = self.start_match()
        self.play_turn(controller, make_result(2))
        second = ExtractionResult(candidates=[make_candidate(640, 480, 150)], method="yolo")
        self.fakes.extractor.result = second
        controller.tick(1 / 60)
        controller.shoot()
        controller.confirm_shot()
        view = controller.view()
        self.assertEqual(view.state, self.state("SELECT"))
        self.assertEqual(len(view.thumbnails), 1)
        expected = make_thumbnail(build_piece_shape(second.candidates[0], TEST_SIZE_PARAMS))
        np.testing.assert_array_equal(view.thumbnails[0], expected)



# --- T-071 ---

COLLAPSE_MESSAGE = "オブジェクトが床に落ちたため崩壊しました"  # AC-008-10（tasks.md T-071 の文言）


class TestCollapse(TurnTestCase):
    """T-071: 崩壊と勝敗。"""

    def test_req_008_floor_contact_goes_to_result_without_waiting_for_settle(self):
        """REQ-008 AC-008-1, AC-008-8: SIMULATING で has_floor_contact() が True なら、is_settled() が False でも RESULT。"""
        controller = self.start_match()
        self.aim_ready(controller)
        self.collapse(controller)
        self.assertFalse(self.world.is_settled())
        self.assertEqual(controller.view().state, self.state("RESULT"))
        self.assertNotIn("freeze", self.world.call_names())  # 静止によるターン交代はしていない

    def test_req_008_floor_contact_wins_over_settle_in_same_tick(self):
        """REQ-008 AC-008-8: 同じ tick で床との接触と静止が両方成り立てば、崩壊（RESULT）を優先する。"""
        controller = self.start_match()
        self.aim_ready(controller)
        controller.drop()
        controller.tick(1 / 60)
        self.world.floor_contact = True
        self.world.settled = True
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("RESULT"))

    def test_req_008_winner_is_other_player_and_only_winner_gets_a_win(self):
        """REQ-008 AC-008-3, REQ-009 AC-009-4: winner はターンプレイヤーでない方で、勝者の勝利数だけが1増える。"""
        for loser, winner, expected_wins in ((1, 2, (0, 1)), (2, 1, (1, 0))):
            with self.subTest(loser=loser):
                controller = self.start_match(chosen=loser)
                self.aim_ready(controller)
                self.collapse(controller)
                view = controller.view()
                self.assertEqual(view.winner, winner)
                self.assertEqual(view.wins, expected_wins)
                for _ in range(60):  # 勝敗の表示中に何度 tick しても1回だけ
                    controller.tick(1 / 60)
                self.assertEqual(controller.view().wins, expected_wins)

    def test_req_008_loser_is_the_player_who_dropped_on_later_turn(self):
        """REQ-008 AC-008-3: 2ターン目に崩壊したら、2ターン目のターンプレイヤーが敗者になる。"""
        controller = self.start_match(chosen=1)
        self.play_turn(controller)  # プレイヤー1は崩壊なし
        self.aim_ready(controller)  # プレイヤー2のターン
        self.collapse(controller)
        view = controller.view()
        self.assertEqual(view.state, self.state("RESULT"))
        self.assertEqual(view.winner, 1)
        self.assertEqual(view.wins, (1, 0))

    def test_req_008_result_message_says_collapsed_by_floor(self):
        """REQ-008 AC-008-10: result_message が「オブジェクトが床に落ちたため崩壊しました」。"""
        controller = self.start_match()
        self.aim_ready(controller)
        self.assertIsNone(controller.view().result_message)
        self.collapse(controller)
        self.assertEqual(controller.view().result_message, COLLAPSE_MESSAGE)

    def test_req_008_view_top_y_does_not_change_on_collapse(self):
        """REQ-008 AC-008-10: 崩壊の判定の前後で view_top_y が変わらない（スクロールしない）。"""
        controller = self.start_match(tower_top_y=TOWER_TOP_SCROLL)
        self.aim_ready(controller)
        top = controller.view().view_top_y
        self.assertNotEqual(top, 0.0)
        self.collapse(controller)
        self.assertEqual(controller.view().state, self.state("RESULT"))
        self.assertEqual(controller.view().view_top_y, top)
        self.world.top_y = 50.0
        for _ in range(30):
            controller.tick(1 / 60)
        self.assertEqual(controller.view().view_top_y, top)

    def test_req_008_operations_are_ignored_in_result(self):
        """REQ-008 AC-008-4: RESULT で落下前の操作・撮影の操作をしても状態・placed_pieces が変わらず、add_piece が呼ばれない。"""
        controller = self.start_match()
        self.aim_ready(controller)
        self.collapse(controller)
        before = placed_snapshot(controller.view())
        add_count = self.world.call_names().count("add_piece")
        controller.drag_start(640.0, DROP_SCREEN_Y)
        controller.drag_move(800.0, DROP_SCREEN_Y)
        controller.drag_end()
        controller.key_move(+1, False)
        controller.rotate_key(+1, True, False)
        controller.wheel(120)
        controller.drop()
        controller.shoot()
        controller.retake()
        controller.confirm_shot()
        controller.select_candidate(0)
        controller.retry_camera()
        for _ in range(60):
            controller.tick(1 / 60)
        view = controller.view()
        self.assertEqual(view.state, self.state("RESULT"))
        self.assertEqual(placed_snapshot(view), before)
        self.assertIsNone(view.held_piece)
        self.assertEqual(self.world.call_names().count("add_piece"), add_count)

    def test_req_001_view_has_turn_player_in_result(self):
        """REQ-001 AC-001-3: RESULT の view() に turn_player が入っている。"""
        for chosen in (1, 2):
            with self.subTest(chosen=chosen):
                controller = self.start_match(chosen=chosen)
                self.aim_ready(controller)
                self.collapse(controller)
                self.assertEqual(controller.view().state, self.state("RESULT"))
                self.assertEqual(controller.view().turn_player, chosen)



# --- T-073 ---

class TestRematch(TurnTestCase):
    """T-073: 再対戦。"""

    def finish_match(self, chosen=1, tower_top_y=TOWER_TOP_NO_SCROLL, turns_before=1):
        """turns_before ターン崩壊なしで続けた後、次のターンで崩壊させて RESULT にする。"""
        controller = self.start_match(chosen=chosen, tower_top_y=tower_top_y)
        for _ in range(turns_before):
            self.play_turn(controller)
        self.aim_ready(controller)
        self.collapse(controller)
        self.assertEqual(controller.view().state, self.state("RESULT"))
        return controller

    def placed_count(self) -> int:
        """今のワールドに積まれたオブジェクトの数（新しく作られたワールドなら0）。"""
        return len(self.fakes.world_factory.last.poses())

    def test_req_009_rematch_clears_tower_and_goes_to_camera(self):
        """REQ-009 AC-009-1: RESULT で rematch() すると placed_pieces が空になり、ワールドが新しく作られるか clear() され、CAMERA になる。"""
        controller = self.finish_match(turns_before=2)
        self.assertEqual(len(controller.view().placed_pieces), 3)
        first_world = self.fakes.world_factory.worlds[0]
        controller.rematch()
        view = controller.view()
        self.assertEqual(view.state, self.state("CAMERA"))
        self.assertEqual(view.placed_pieces, [])
        new_world = len(self.fakes.world_factory.worlds) == 2
        cleared = "clear" in first_world.call_names()
        self.assertTrue(new_world or cleared)
        self.assertEqual(self.placed_count(), 0)
        controller.tick(1 / 60)
        self.assertEqual(controller.view().state, self.state("CAMERA"))
        self.assertIsNone(controller.view().winner)
        self.assertIsNone(controller.view().result_message)

    def test_req_009_rematch_resets_view_range(self):
        """REQ-009 AC-009-1（design.md 3.2）: 新しい対戦は、表示範囲を初期値（view_top_y = 0）に戻して始める。"""
        controller = self.finish_match(tower_top_y=TOWER_TOP_SCROLL, turns_before=0)
        self.assertNotEqual(controller.view().view_top_y, 0.0)
        controller.rematch()
        self.assertEqual(controller.view().view_top_y, 0.0)

    def test_req_009_rematch_discards_previous_objects(self):
        """REQ-009 AC-009-2: 前回の候補・サムネイル・撮影画像が view() に残らず、新しく撮影したものだけが候補になる。"""
        controller = self.finish_match()
        controller.rematch()
        view = controller.view()
        self.assertIsNone(view.shot_image)
        self.assertEqual(view.thumbnails, [])
        self.assertIsNone(view.held_piece)
        self.assertIsNone(view.message)
        second = ExtractionResult(candidates=[make_candidate(640, 480, 150)], method="yolo")
        self.fakes.extractor.result = second
        controller.tick(1 / 60)
        controller.shoot()
        controller.confirm_shot()
        view = controller.view()
        self.assertEqual(view.state, self.state("SELECT"))
        self.assertEqual(len(view.thumbnails), 1)
        expected = make_thumbnail(build_piece_shape(second.candidates[0], TEST_SIZE_PARAMS))
        np.testing.assert_array_equal(view.thumbnails[0], expected)

    def test_req_001_rematch_decides_first_player_again_with_rng(self):
        """REQ-001 AC-001-1: 再対戦の先攻は rng.choice([1, 2]) で新しく決まる。"""
        for first, second in ((1, 1), (1, 2), (2, 1), (2, 2)):
            with self.subTest(first=first, second=second):
                controller = self.finish_match(chosen=first, turns_before=0)
                self.fakes.rng.chosen = second
                controller.rematch()
                self.assertEqual(self.fakes.rng.choice_args, [[1, 2], [1, 2]])
                self.assertEqual(controller.view().turn_player, second)

    def test_req_009_wins_are_kept_across_rematch(self):
        """REQ-009 AC-009-3, AC-009-5: 勝利数は0に戻らず、RESULT・対戦中の view().wins に入っている。"""
        controller = self.finish_match(chosen=1, turns_before=0)  # プレイヤー1が崩壊 → 2の勝ち
        self.assertEqual(controller.view().wins, (0, 1))
        self.fakes.rng.chosen = 2
        controller.rematch()
        self.assertEqual(controller.view().wins, (0, 1))  # 対戦中（CAMERA）
        self.aim_ready(controller)
        self.assertEqual(controller.view().wins, (0, 1))  # 対戦中（AIMING）
        self.collapse(controller)  # プレイヤー2が崩壊 → 1の勝ち
        view = controller.view()
        self.assertEqual(view.state, self.state("RESULT"))
        self.assertEqual(view.wins, (1, 1))

    def test_req_009_rematch_is_ignored_outside_result(self):
        """REQ-009（DES-014）: RESULT 以外の状態の rematch() は無視される。"""
        controller = self.start_match(chosen=1)
        self.play_turn(controller)
        self.fakes.extractor.result = make_result(2)

        def check_ignored(expected_state):
            before_view = controller.view()
            before_worlds = len(self.fakes.world_factory.worlds)
            before_calls = list(self.world.call_names())
            controller.rematch()
            view = controller.view()
            self.assertEqual(view.state, self.state(expected_state))
            self.assertEqual(view.turn_player, before_view.turn_player)
            self.assertEqual(placed_snapshot(view), placed_snapshot(before_view))
            self.assertEqual(len(self.fakes.world_factory.worlds), before_worlds)
            self.assertNotIn("clear", self.world.call_names()[len(before_calls):])
            self.assertEqual(self.fakes.rng.choice_args, [[1, 2]])  # 先攻を決め直さない

        controller.tick(1 / 60)
        check_ignored("CAMERA")
        controller.shoot()
        check_ignored("REVIEW")
        controller.confirm_shot()
        check_ignored("SELECT")
        controller.select_candidate(0)
        check_ignored("AIMING")
        controller.drop()
        controller.tick(1 / 60)
        check_ignored("SIMULATING")
        self.world.settled = True
        controller.tick(1 / 60)
        self.fakes.camera.frame = None
        controller.tick(1 / 60)
        check_ignored("CAMERA_ERROR")



# --- T-091 ---

class TestPlacedPlayers(TurnTestCase):
    """T-091: view().placed_players（各オブジェクトを落としたプレイヤー。CR-001）。"""

    def test_req_001_placed_players_follow_turn_player_on_each_drop(self):
        """REQ-001 AC-001-6: 落下するたびに placed_players が placed_pieces と同じ長さになり、最後の要素がそのターンのターンプレイヤーになる。"""
        for first in (1, 2):
            with self.subTest(first=first):
                controller = self.start_match(chosen=first)
                expected = []
                for _ in range(4):
                    self.aim_ready(controller)
                    player = controller.view().turn_player
                    controller.drop()
                    controller.tick(1 / 60)
                    view = controller.view()
                    self.assertEqual(view.state, self.state("SIMULATING"))
                    expected.append(player)
                    self.assertEqual(len(view.placed_players), len(view.placed_pieces))
                    self.assertEqual(view.placed_players, expected)  # 落下中
                    self.world.settled = True
                    controller.tick(1 / 60)
                    self.world.settled = False
                    self.assertEqual(controller.view().placed_players, expected)  # ターン交代の後も変わらない
                self.assertEqual(expected, [first, 3 - first, first, 3 - first])

    def test_req_001_placed_players_keep_collapsing_player_in_result(self):
        """REQ-001 AC-001-6: 崩壊して RESULT になっても、崩したプレイヤーが最後の要素に入っている。"""
        controller = self.start_match(chosen=2)
        self.play_turn(controller)  # プレイヤー2
        self.aim_ready(controller)  # プレイヤー1
        self.collapse(controller)
        view = controller.view()
        self.assertEqual(view.state, self.state("RESULT"))
        self.assertEqual(view.placed_players, [2, 1])
        self.assertEqual(len(view.placed_players), len(view.placed_pieces))

    def test_req_001_placed_players_are_empty_after_rematch(self):
        """REQ-001 AC-001-6, REQ-009 AC-009-1: 再対戦で placed_players が空になる。"""
        controller = self.start_match()
        self.play_turn(controller)
        self.aim_ready(controller)
        self.collapse(controller)
        self.assertEqual(len(controller.view().placed_players), 2)
        controller.rematch()
        self.assertEqual(controller.view().placed_players, [])
        self.assertEqual(controller.view().placed_pieces, [])

    def test_req_001_placed_players_exclude_held_piece(self):
        """REQ-001 AC-001-6: 落下前（AIMING）のオブジェクトの分は placed_players に入らない。"""
        controller = self.start_match(chosen=1)
        self.assertEqual(controller.view().placed_players, [])  # CAMERA
        self.aim_ready(controller)
        view = controller.view()
        self.assertIsNotNone(view.held_piece)
        self.assertEqual(view.placed_players, [])
        self.drop_and_settle(controller)
        self.aim_ready(controller)  # プレイヤー2が落下前
        self.assertEqual(controller.view().placed_players, [1])


if __name__ == "__main__":
    unittest.main()
