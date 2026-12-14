"""M3 physics: 重力・衝突の2D物理演算（design.md 3.2・3.3、DES-009）。

- T-031: データ型 Pose と PhysicsConfig
- T-033: PhysicsWorld のコンストラクタ（床と土台）、add_piece、step、poses
- T-035: 凹形状の凸多角形への分解、めり込みの許容量（collision_slop）
- T-037: 床との接触の判定（has_floor_contact）
- T-039: 静止の判定（is_settled）と休止（スリープ）
- T-041: 物理演算の停止・再開（freeze, resume）、高さ（tower_top_y）、全消去（clear）
- T-107: 繰り返し回数（SOLVER_ITERATIONS）と接触中の減衰（CONTACT_DAMPING）（CR-004 の B・D）

座標はワールド座標（y 下向き、重力は +y 方向）。角度は度で、正が右回り。
y 下向きの座標系では、pymunk の角度（ラジアン、数学的に正の回転）と向きが一致する。
"""

import math
from dataclasses import dataclass

import pymunk
from pymunk.autogeometry import convex_decomposition

from src.shape.piece_shape import PieceShape


@dataclass
class Pose:
    """オブジェクトの位置・角度（REQ-007）。

    x, y: 重心のワールド座標（px）
    angle_deg: 角度（度）。右回りが正
    """

    x: float
    y: float
    angle_deg: float


@dataclass
class PhysicsConfig:
    """物理演算の設定値（REQ-007, REQ-008）。M4 の config が持ち、M3 に渡す。"""

    gravity: float = 900.0  # px/秒²（AC-007-1）
    density: float = 1.0  # AC-007-4
    friction: float = 0.7  # AC-007-5
    elasticity: float = 0.1  # AC-007-5
    settle_speed: float = 2.0  # px/秒（AC-008-2）
    settle_angular_speed_deg: float = 1.0  # 度/秒（AC-008-2）
    settle_duration: float = 2.0  # 秒（AC-008-2）
    floor_y: float = 700.0  # 床の上面のワールド y（AC-008-5）
    base_rect: tuple[float, float, float, float] = (390.0, 550.0, 500.0, 150.0)  # x, y(上面), 幅, 高さ（AC-008-11）
    step_dt: float = 1 / 120  # 物理演算の固定時間刻み（秒、NFR-002）


# 床の左右の端（ワールド x）。画面（0〜1280）の外側まで十分に延ばす（D-07）
FLOOR_X_MIN = -100000.0
FLOOR_X_MAX = 100000.0
# 床の厚さ（px）。上面が floor_y で、下向き（+y）に厚みを持たせる
FLOOR_THICKNESS = 1000.0
# step で「step_dt 以上たまったか」を比べるときの許容誤差（秒）
STEP_EPS = 1e-9
# 衝突形状どうしのめり込みの許容量（px）。静止後の重なり面積はおよそ「接触の幅 × この値」になる。
# pymunk の既定値 0.1 では幅 50px の接触で約 5px² 重なり、T-034 (2) の 1px² を超えるため小さくする。
# 小さすぎると物体が細かく震え、静止判定（AC-008-2）に影響するため、T-034 のテストが通る範囲で
# 大きめの値にする（0.02 では幅 50px で約 1.0px² となり通らない）
COLLISION_SLOP = 0.015
# 凸多角形への分解の許容誤差（px）。0 は凹みを近似せず、正確に分解する
DECOMPOSITION_TOLERANCE = 0.0
# 分解した凸多角形の面積の合計と元の多角形の面積の差の許容値（相対誤差）。
# これを超えたら分解に失敗した（自己交差した輪郭など）とみなす
DECOMPOSITION_AREA_RTOL = 1e-6
# これより面積の小さい凸多角形（ほぼ一直線上の点）は衝突形状にしない（px²）
MIN_PART_AREA = 1e-9
# 休止（スリープ）するまでの時間（秒、AC-007-7）。pymunk の既定値は無限大（休止しない）。
# 1.0 秒未満にすると、積み重ねた物体がめり込みを解消しきる前に休止し、
# T-034 の重なりのテスト（静止後の重なり面積）が通らなくなるため、1.0 秒以上にする。
# 静止の継続時間（settle_duration = 2 秒）より短くし、休止が静止の確定を助けるようにする。
SLEEP_TIME_THRESHOLD = 1.0
# 物理演算の繰り返し回数（Space.iterations、DES-009、CR-004 の B）。pymunk の既定値は 10。
# 積み重ねた物体どうしの接触の力を解ききり、ずれ・押し出しを減らす
SOLVER_ITERATIONS = 50
# 接触中の減衰（DES-009、AC-007-7、CR-004 の D）。土台・床・他のオブジェクトのいずれかと接触点のある
# オブジェクトだけ、step_dt 刻みごとに速度・角速度に CONTACT_DAMPING ** step_dt を掛ける
# （1秒あたり 0.2 を残す）。空中を落ちているオブジェクトには掛けない（AC-007-1）
CONTACT_DAMPING = 0.2


def _has_contact(body) -> bool:
    """body が他の形状（土台・床・他のオブジェクト）と接触点を持っているか（CR-004 の D）。"""
    touching = False

    def check(arbiter):
        nonlocal touching
        if not touching and arbiter.contact_point_set.points:
            touching = True

    body.each_arbiter(check)
    return touching


def _contact_damped_velocity(body, gravity, damping, dt):
    """Body の速度の更新（velocity_func）。重力による更新はこれまでどおり行い、
    そのうえで接触点があれば速度・角速度に CONTACT_DAMPING ** dt を掛ける（DES-009、CR-004 の D）。

    pymunk はこの関数を step_dt 刻みごとに、休止（スリープ）していない物体についてだけ呼ぶ。
    衝突の検出は速度の更新より前に行われるので、arbiter はその刻みの接触を表す。

    標準の更新は v' = v × damping + (gravity + force / m) × dt、ω' = ω × damping + torque / I × dt。
    減衰を掛けた後の値 (v × damping + gravity × dt) × keep は、damping と gravity にそれぞれ keep を
    掛けて標準の更新に渡せば同じになる（このモジュールは force・torque を使わず、常に0）。
    更新の後で body.velocity に代入しないのは、pymunk の速度の代入が物体を起こし（activate）、
    休止までの時間を毎刻み0に戻してしまい、休止（AC-007-7）しなくなるため。
    """
    if _has_contact(body):
        keep = CONTACT_DAMPING ** dt
        gravity = gravity * keep
        damping = damping * keep
    pymunk.Body.update_velocity(body, gravity, damping, dt)


def _signed_area(points) -> float:
    """多角形の符号付き面積（座標から面積を求める公式）。"""
    total = 0.0
    n = len(points)
    for i in range(n):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % n]
        total += x0 * y1 - x1 * y0
    return total / 2.0


def _convex_parts(vertices, density: float) -> list[tuple[list, float]]:
    """頂点列を凸多角形に分解し、(凸多角形の頂点列, 密度) のリストを返す（T-035、AC-005-9, AC-007-4）。

    - pymunk の convex_decomposition は、閉じた点列（始点を末尾に重複させる）で、
      符号付き面積が正の向き（y 下向きの座標系では画面上の右回り）を要求するため、
      逆向きなら頂点の並びを反転する。
    - 分解は形状の座標（重心が原点、3.3）のまま行うので、各凸多角形を面積×密度で
      足し合わせた重心は元の多角形の重心（原点）と一致し、Body の位置が重心になる。
    - 失敗した場合（例外が出た、または凸多角形の面積の合計が元の面積と一致しない。
      自己交差した輪郭など）は、凸包1つを衝突形状にし、質量が「元の多角形の面積 × density」
      になるよう密度を調整する。この場合は凹みが埋まり、重心は凸包の重心になるため
      Body の位置（形状の原点）と一致しない。描画は形状の原点を Pose に合わせるので、
      見た目と衝突形状の位置はずれない。
    """
    points = [(float(x), float(y)) for x, y in vertices]
    area = _signed_area(points)
    if area < 0.0:
        points.reverse()
        area = -area

    if area > 0.0:
        try:
            parts = convex_decomposition(points + [points[0]], DECOMPOSITION_TOLERANCE)
        except AssertionError:
            parts = []
        # 閉じた点列で返るので末尾の重複点を除き、面積がほぼ0のものは捨てる
        polygons = [[(p.x, p.y) for p in part[:-1]] for part in parts]
        polygons = [poly for poly in polygons if abs(_signed_area(poly)) > MIN_PART_AREA]
        total = sum(abs(_signed_area(poly)) for poly in polygons)
        if polygons and abs(total - area) <= DECOMPOSITION_AREA_RTOL * area:
            return [(poly, density) for poly in polygons]

    # 分解に失敗した: 凸包にし、質量が元の多角形の面積 × density になるよう密度を調整する
    hull_poly = pymunk.Poly(None, points)  # pymunk.Poly は頂点列の凸包を作る
    hull = [(v.x, v.y) for v in hull_poly.get_vertices()]
    hull_area = hull_poly.area
    if area > 0.0 and hull_area > 0.0:
        density = density * area / hull_area
    return [(hull, density)]


class PhysicsWorld:
    """重力・衝突の2D物理演算の世界（DES-009、REQ-007, REQ-008）。"""

    def __init__(self, config: PhysicsConfig):
        self._config = config
        self._space = pymunk.Space()
        self._space.gravity = (0.0, config.gravity)  # y 下向きなので +y が下（3.2）
        self._space.collision_slop = COLLISION_SLOP  # めり込みを減らす（AC-007-2）
        self._space.sleep_time_threshold = SLEEP_TIME_THRESHOLD  # 休止を有効にする（AC-007-7）
        # 休止する速度の基準を静止の基準（settle_speed、AC-008-2）に合わせる。pymunk の既定値（0）は
        # 「重力 × 時間刻み」（約 7.5px/秒）を使うため、静止の基準より甘くなり、
        # 静止の条件を満たしていない物体が休止して速度0として扱われてしまう
        self._space.idle_speed_threshold = config.settle_speed
        self._space.iterations = SOLVER_ITERATIONS  # 接触の力を解き直す回数（CR-004 の B）
        self._bodies: dict[int, pymunk.Body] = {}
        self._next_id = 0
        self._pending_time = 0.0  # まだ進めていない時間（秒）。step で持ち越す
        self._settle_time = 0.0  # 静止の条件を満たし続けている時間（秒、AC-008-2）
        self._frozen = False  # freeze 中か（AC-007-6）
        self._add_floor()
        self._add_base()

    # ---- 床と土台（静的な物体） ----

    def _add_static_box(self, left, top, right, bottom):
        static = self._space.static_body
        box = pymunk.Poly(
            static, [(left, top), (right, top), (right, bottom), (left, bottom)]
        )
        box.friction = self._config.friction  # AC-007-5
        box.elasticity = self._config.elasticity  # AC-007-5
        self._space.add(box)
        return box

    def _add_floor(self):
        """床（上面 y = floor_y）を画面の左右の外側まで延ばして作る（AC-008-5, D-07）。"""
        top = self._config.floor_y
        self._floor = self._add_static_box(
            FLOOR_X_MIN, top, FLOOR_X_MAX, top + FLOOR_THICKNESS
        )

    def _add_base(self):
        """土台を base_rect = (x, 上面 y, 幅, 高さ) から作る（AC-008-11）。"""
        x, top, width, height = self._config.base_rect
        self._base = self._add_static_box(x, top, x + width, top + height)

    # ---- 公開インタフェース ----

    def add_piece(self, shape: PieceShape, pose: Pose) -> int:
        """落下させるオブジェクトを加え、ID を返す（DES-009）。

        頂点数が3未満なら ValueError。
        """
        vertices = shape.vertices
        if vertices is None or len(vertices) < 3:
            raise ValueError("add_piece には頂点数が3以上の形状が必要です")

        body = pymunk.Body()  # 質量・慣性モーメント・重心は衝突形状の密度から計算される
        body.position = (float(pose.x), float(pose.y))
        body.angle = math.radians(pose.angle_deg)
        body.velocity_func = _contact_damped_velocity  # 接触中の減衰（CR-004 の D）

        # 凹形状を凸多角形に分解して衝突形状を作る（T-035、AC-005-9）
        polys = []
        for part, density in _convex_parts(vertices, self._config.density):
            poly = pymunk.Poly(body, part)
            poly.density = density  # 質量 = 面積 × density（AC-007-4）
            poly.friction = self._config.friction  # AC-007-5
            poly.elasticity = self._config.elasticity  # AC-007-5
            polys.append(poly)
        self._space.add(body, *polys)

        piece_id = self._next_id
        self._next_id += 1
        self._bodies[piece_id] = body
        # 新しいオブジェクトはまだ静止の状態を続けていないので、継続時間を0からやり直す（AC-008-2）
        self._settle_time = 0.0
        return piece_id

    def step(self, dt: float) -> None:
        """dt 秒進める。内部では config.step_dt 刻みで繰り返す（D-11）。

        まだ進めていない時間に dt を足し、step_dt 以上ある分だけ step_dt ずつ進めて、
        残り（端数）は次の呼び出しに持ち越す。浮動小数点の誤差で回数が1回少なく
        ならないよう、比較には許容誤差 STEP_EPS を入れる。
        step_dt 刻みで1回進めるごとに、静止の継続時間を数える（AC-008-2, AC-008-7）。
        freeze 中は何もしない。持ち越す時間に dt を足さず、静止の継続時間も変えないので、
        resume の後に freeze 中の時間がまとめて進むことはない（AC-007-6）。
        """
        if self._frozen:
            return
        step_dt = self._config.step_dt
        self._pending_time += dt
        while self._pending_time >= step_dt - STEP_EPS:
            self._space.step(step_dt)
            self._pending_time -= step_dt
            if self._all_still():
                self._settle_time += step_dt
            else:
                self._settle_time = 0.0  # 条件を外れたら計時を0からやり直す（AC-008-7）
        # 許容誤差の分だけ早めに進めたときに残るごく小さな負の値は 0 にする
        if self._pending_time < 0.0:
            self._pending_time = 0.0

    def has_floor_contact(self) -> bool:
        """add_piece したオブジェクトのいずれかが床に接触しているか（DES-009、AC-008-1, AC-008-6, AC-008-8）。

        pymunk の接触情報（arbiter）で、オブジェクトの衝突形状と床の衝突形状の接触を調べる。
        - 床と土台はどちらも space.static_body に付いているため、物体ではなく衝突形状
          （self._floor）で床を見分ける。土台・他のオブジェクトとの接触は含めない。
        - 直前の step で床と触れていれば True になる（静止を待たない。AC-008-8）。
        - 休止（スリープ）中の物体も接触情報を保持しているため、正しく判定できる（AC-007-7）。
        - add_piece していない形状は世界にないので対象にならない（AC-008-6）。
        """
        floor = self._floor
        touching = False

        def check(arbiter):
            nonlocal touching
            if floor in arbiter.shapes and arbiter.contact_point_set.points:
                touching = True

        for body in self._bodies.values():
            body.each_arbiter(check)
            if touching:
                return True
        return False

    def _all_still(self) -> bool:
        """全オブジェクトが並進速度 ≤ settle_speed かつ角速度 ≤ settle_angular_speed_deg か（AC-008-2）。

        - 角速度は pymunk のラジアン/秒を度/秒に変換して比べる。
        - 休止（スリープ）中の物体は速度0として扱う（AC-007-7）。
        - オブジェクトが1つもなければ True（「全オブジェクトが条件を満たす」が成り立つ）。
        """
        speed_limit = self._config.settle_speed
        angular_limit = self._config.settle_angular_speed_deg
        for body in self._bodies.values():
            if body.is_sleeping:
                continue
            if body.velocity.length > speed_limit:
                return False
            if abs(math.degrees(body.angular_velocity)) > angular_limit:
                return False
        return True

    def is_settled(self) -> bool:
        """静止の条件を満たした状態が settle_duration 秒以上続いたか（DES-009、AC-008-2, AC-008-7）。

        継続時間は step の中で step_dt 刻みごとに数える（D-06, D-11）。浮動小数点の誤差で
        step_dt の和が settle_duration にわずかに届かないことがあるため、許容誤差 STEP_EPS を入れる。
        """
        return self._settle_time >= self._config.settle_duration - STEP_EPS

    def poses(self) -> dict[int, Pose]:
        """全オブジェクトの位置・角度を ID ごとに返す（DES-009）。"""
        return {
            piece_id: Pose(
                x=float(body.position.x),
                y=float(body.position.y),
                angle_deg=math.degrees(body.angle),
            )
            for piece_id, body in self._bodies.items()
        }

    def freeze(self) -> None:
        """物理演算を停止する（DES-009、AC-007-6）。freeze 中は step を呼んでも位置・角度が変わらない。"""
        self._frozen = True

    def resume(self) -> None:
        """全オブジェクトの速度・角速度を0にしてから物理演算を再開する（DES-009、AC-007-6）。

        休止（スリープ）中の物体も速度を0にしたうえで起こす。起こさないと、
        支えが変わっても休止したまま動かないことがあるため（AC-007-7）。
        """
        for body in self._bodies.values():
            body.velocity = (0.0, 0.0)
            body.angular_velocity = 0.0
            body.activate()
        self._frozen = False

    def tower_top_y(self) -> float:
        """土台より上の全オブジェクトのうち最も高い点のワールド y を返す（DES-009、AC-006-9 の前提）。

        回転を考えるため、各衝突形状の頂点をワールド座標に移して比べる。凸多角形に分解した
        衝突形状の頂点の最小値は、元の形状（凹形状も含む）の最も高い点と一致する。
        分解に失敗して凸包にした場合も、凸包の最も高い点は元の形状と一致する。
        最も高い点の y と土台の上面（base_rect の y）のうち小さいほうを返すので、
        戻り値は土台の上面を超えない（床の上にしかオブジェクトがないときも土台の上面）。
        オブジェクトがなければ土台の上面を返す。
        """
        top = float(self._config.base_rect[1])
        for body in self._bodies.values():
            for shape in body.shapes:
                for v in shape.get_vertices():
                    y = body.local_to_world(v).y
                    if y < top:
                        top = y
        return float(top)

    def clear(self) -> None:
        """全オブジェクトを取り除く（DES-009、AC-009-1）。土台と床は残す。

        静止の継続時間と持ち越した時間を0に戻し、freeze も解除する。
        ID は0から振り直さず、続きの番号を使う（取り除いたオブジェクトの ID が
        新しいオブジェクトを指すことがないようにするため）。
        """
        for body in self._bodies.values():
            self._space.remove(body, *body.shapes)
        self._bodies.clear()
        self._settle_time = 0.0
        self._pending_time = 0.0
        self._frozen = False
