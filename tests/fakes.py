"""GameController のテスト用の偽物（design.md 9章 D-04、T-061）。

GameController には Camera・Extractor・world_factory を注入する。ここの偽物は
DES-001（Camera）・DES-003（Extractor）・DES-009（PhysicsWorld）と同じ名前のメソッドを持ち、
戻り値をテストから指定でき、呼び出しを記録する。

M1 の src.vision は cv2 を import するため、ここでは import しない
（ExtractionResult はテスト側で作って FakeExtractor に渡す）。
"""

from src.physics.world import Pose


class FakeCamera:
    """DES-001 Camera の偽物。

    open_results: open() が順に返す値。使い切った後は最後の値を返し続ける。
    frame: read() が返す値（ndarray または None）。テストの途中で書き換えてよい。
    """

    def __init__(self, open_results=True, frame=None):
        if isinstance(open_results, bool):
            open_results = [open_results]
        if not open_results:
            raise ValueError("open_results は1つ以上必要")
        self.open_results = list(open_results)
        self.frame = frame
        self.open_calls = 0
        self.read_calls = 0
        self.close_calls = 0
        self._opened = False

    def open(self) -> bool:
        index = min(self.open_calls, len(self.open_results) - 1)
        self.open_calls += 1
        self._opened = self.open_results[index]
        return self._opened

    def read(self):
        self.read_calls += 1
        if not self._opened:
            return None
        return self.frame

    def close(self) -> None:
        self.close_calls += 1
        self._opened = False

    def is_opened(self) -> bool:
        return self._opened


class FakeExtractor:
    """DES-003 Extractor の偽物。

    result: extract_candidates() が返す ExtractionResult。
    error: None 以外なら、extract_candidates() でこの例外を送出する（result より優先）。
    images: extract_candidates() に渡された画像の記録。
    """

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.images = []

    def extract_candidates(self, image):
        self.images.append(image)
        if self.error is not None:
            raise self.error
        return self.result


class FakeWorld:
    """DES-009 PhysicsWorld の偽物。物理演算は行わない。

    floor_contact: has_floor_contact() が返す値。
    settled: is_settled() が返す値。
    top_y: tower_top_y() が返す値（既定は土台の上面 550）。
    calls: add_piece・step・freeze・resume・clear の呼び出しを順に記録する
           （例: ("add_piece", id), ("step", dt), ("freeze",)）。
    pieces: add_piece された (shape, pose) を ID ごとに持つ。
    """

    def __init__(self, config=None, floor_contact=False, settled=False, top_y=550.0):
        self.config = config
        self.floor_contact = floor_contact
        self.settled = settled
        self.top_y = top_y
        self.calls = []
        self.pieces = {}
        self.frozen = False
        self._next_id = 1

    def add_piece(self, shape, pose: Pose) -> int:
        piece_id = self._next_id
        self._next_id += 1
        self.pieces[piece_id] = (shape, pose)
        self.calls.append(("add_piece", piece_id))
        return piece_id

    def step(self, dt: float) -> None:
        self.calls.append(("step", dt))

    def freeze(self) -> None:
        self.frozen = True
        self.calls.append(("freeze",))

    def resume(self) -> None:
        self.frozen = False
        self.calls.append(("resume",))

    def has_floor_contact(self) -> bool:
        return self.floor_contact

    def is_settled(self) -> bool:
        return self.settled

    def poses(self) -> dict:
        return {piece_id: pose for piece_id, (_, pose) in self.pieces.items()}

    def tower_top_y(self) -> float:
        return self.top_y

    def clear(self) -> None:
        self.pieces.clear()
        self.calls.append(("clear",))

    def call_names(self) -> list:
        """記録した呼び出しの名前だけを順に返す。"""
        return [call[0] for call in self.calls]


class FakeWorldFactory:
    """world_factory の偽物。呼ばれるたびに新しい FakeWorld を作り、worlds に記録する。"""

    def __init__(self, **world_kwargs):
        self.world_kwargs = world_kwargs
        self.worlds = []

    def __call__(self) -> FakeWorld:
        world = FakeWorld(**self.world_kwargs)
        self.worlds.append(world)
        return world

    @property
    def last(self) -> FakeWorld:
        return self.worlds[-1]
