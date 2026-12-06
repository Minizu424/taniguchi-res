"""M4 game の GameController（DES-014）のテスト。

T-061: GameState（design.md 5章）・GameView（design.md 3.3）のデータ型と、
GameController 用の偽物（tests/fakes.py）の動作を確認する。
"""

import dataclasses
import importlib
import unittest

import numpy as np

from src.physics.world import Pose
from src.shape.piece_shape import PieceShape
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


if __name__ == "__main__":
    unittest.main()
