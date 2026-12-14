"""M3 physics のテスト（design.md 3.2・3.3、DES-009, DES-010）。

- T-030: データ型 Pose・PhysicsConfig
- T-032: 重力・土台・床・オブジェクトの追加（PhysicsWorld）
- T-034: 凹形状の衝突・押されたオブジェクトの移動・質量と材質
- T-036: 床との接触の判定（has_floor_contact）
- T-038: 静止の判定（is_settled）と休止
- T-040: 物理演算の停止・再開（freeze, resume）と、位置（poses）・高さ（tower_top_y）・全消去（clear）
- T-042: テスト用の配置ファイルの読み込み（load_layout）
- T-044: テスト用の配置ファイル5種類（tests/data/layouts/）が読めること
- T-045: 判定確定までの時間（NFR-003-1、シミュレーション時間）
- T-106: 繰り返し回数と接触中の減衰（CR-004 の B・D、REQ-007 AC-007-1, AC-007-3, AC-007-5, AC-007-7、NFR-003）
"""

import importlib
import json
import math
import os
import random
import tempfile
import unittest

import numpy as np

from src.shape.piece_shape import PieceShape


def load_world():
    """src.physics.world を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.physics.world")


def load_layout_module():
    """src.physics.layout を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.physics.layout")


# ---- T-032 のテスト用の補助 ----

SQUARE_SIDE = 50.0  # テスト用の正方形の一辺（px）
HALF = SQUARE_SIDE / 2
SETTLE_SECONDS = 3.0  # 落下・着地して止まるまで進める時間（秒）
REST_TOL_PX = 1.0  # 静止位置の許容誤差（px）
STILL_TOL_PX = 0.5  # 「止まっている」とみなす、追加の 0.5 秒間の移動量の上限（px）


def make_polygon_shape(vertices):
    """頂点列から PieceShape を作る（重心を原点とした頂点列をそのまま使う）。"""
    vertices = np.asarray(vertices, dtype=np.float64)
    size = int(SQUARE_SIDE)
    return PieceShape(
        vertices=vertices,
        area=SQUARE_SIDE * SQUARE_SIDE,
        length=float(np.hypot(SQUARE_SIDE, SQUARE_SIDE)),
        scale=1.0,
        cutout=np.zeros((size, size, 4), dtype=np.uint8),
        centroid_in_cutout=(HALF, HALF),
    )


def make_square_shape():
    """一辺 50px・重心が原点の正方形の PieceShape（ワールド座標は y 下向き）。"""
    return make_polygon_shape(
        [[-HALF, -HALF], [HALF, -HALF], [HALF, HALF], [-HALF, HALF]]
    )


class TestPose(unittest.TestCase):
    def test_req_007_pose_can_be_created_with_x_y_angle_deg(self):
        """REQ-007: Pose を (x, y, angle_deg) の順で作れる。"""
        world = load_world()
        pose = world.Pose(640.0, 500.0, 15.0)
        self.assertEqual(pose.x, 640.0)
        self.assertEqual(pose.y, 500.0)
        self.assertEqual(pose.angle_deg, 15.0)

    def test_req_007_pose_can_be_created_with_keywords(self):
        """REQ-007: Pose を x, y, angle_deg のキーワード引数で作れる。"""
        world = load_world()
        pose = world.Pose(x=100.0, y=200.0, angle_deg=-30.0)
        self.assertEqual(pose.x, 100.0)
        self.assertEqual(pose.y, 200.0)
        self.assertEqual(pose.angle_deg, -30.0)


class TestPhysicsConfigDefaults(unittest.TestCase):
    def setUp(self):
        self.config = load_world().PhysicsConfig()

    def test_req_007_default_gravity_is_900(self):
        """REQ-007 AC-007-1: 重力加速度の既定値は 900.0 px/秒²。"""
        self.assertAlmostEqual(self.config.gravity, 900.0)

    def test_req_007_default_density_is_1_0(self):
        """REQ-007 AC-007-4: 密度の既定値は 1.0。"""
        self.assertAlmostEqual(self.config.density, 1.0)

    def test_req_007_default_friction_is_0_7(self):
        """REQ-007 AC-007-5: 摩擦係数の既定値は 0.7。"""
        self.assertAlmostEqual(self.config.friction, 0.7)

    def test_req_007_default_elasticity_is_0_1(self):
        """REQ-007 AC-007-5: 反発係数の既定値は 0.1。"""
        self.assertAlmostEqual(self.config.elasticity, 0.1)

    def test_req_008_default_settle_speed_is_2_0(self):
        """REQ-008 AC-008-2: 静止とみなす並進速度の既定値は 2.0 px/秒。"""
        self.assertAlmostEqual(self.config.settle_speed, 2.0)

    def test_req_008_default_settle_angular_speed_deg_is_1_0(self):
        """REQ-008 AC-008-2: 静止とみなす角速度の既定値は 1.0 度/秒。"""
        self.assertAlmostEqual(self.config.settle_angular_speed_deg, 1.0)

    def test_req_008_default_settle_duration_is_2_0(self):
        """REQ-008 AC-008-2: 静止の継続時間の既定値は 2.0 秒。"""
        self.assertAlmostEqual(self.config.settle_duration, 2.0)

    def test_req_008_default_floor_y_is_700(self):
        """REQ-008 AC-008-5: 床の上面の既定値は y = 700.0。"""
        self.assertAlmostEqual(self.config.floor_y, 700.0)

    def test_req_008_default_base_rect_is_390_550_500_150(self):
        """REQ-008 AC-008-11: 土台の既定値は (x, 上面 y, 幅, 高さ) = (390, 550, 500, 150)。"""
        self.assertEqual(tuple(self.config.base_rect), (390.0, 550.0, 500.0, 150.0))

    def test_req_007_default_step_dt_is_1_over_120(self):
        """REQ-007（NFR-002）: 物理演算の固定時間刻みの既定値は 1/120 秒。"""
        self.assertAlmostEqual(self.config.step_dt, 1 / 120)


class TestPhysicsWorldBasic(unittest.TestCase):
    """T-032: PhysicsWorld の重力・土台・床・オブジェクトの追加（DES-009）。"""

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def drop_square(self, x, y):
        """正方形を重心 (x, y)・角度 0 で add_piece し、ID を返す。"""
        return self.world.add_piece(make_square_shape(), self.world_mod.Pose(x, y, 0.0))

    def assert_rests_at(self, piece_id, x, rest_y):
        """SETTLE_SECONDS 進めた後、重心が (x, rest_y) 付近で止まっていることを確認する。"""
        self.world.step(SETTLE_SECONDS)
        pose = self.world.poses()[piece_id]
        self.assertAlmostEqual(pose.y, rest_y, delta=REST_TOL_PX)
        self.assertAlmostEqual(pose.x, x, delta=REST_TOL_PX)
        # さらに 0.5 秒進めても位置がほとんど変わらない（止まっている）
        self.world.step(0.5)
        later = self.world.poses()[piece_id]
        self.assertLessEqual(abs(later.x - pose.x), STILL_TOL_PX)
        self.assertLessEqual(abs(later.y - pose.y), STILL_TOL_PX)

    # (1) AC-007-1
    def test_req_007_free_fall_distance_is_half_g_t_squared(self):
        """REQ-007 AC-007-1: 空中の正方形を t 秒進めると落下距離が ½×900×t²（衝突前、誤差5%以内）。"""
        t = 0.5
        start_y = 100.0  # 下端 125。0.5 秒で約 112.5px 落ちても土台（上面 550）に届かない
        piece_id = self.drop_square(640.0, start_y)
        self.world.step(t)
        fallen = self.world.poses()[piece_id].y - start_y
        expected = 0.5 * 900.0 * t * t
        self.assertAlmostEqual(fallen, expected, delta=expected * 0.05)

    # (2) AC-008-11
    def test_req_008_square_dropped_on_base_rests_on_base_top(self):
        """REQ-008 AC-008-11: 土台（x 390〜890、上面 y 550）の上に落とした正方形が土台の上面で止まる。"""
        piece_id = self.drop_square(640.0, 400.0)
        self.assert_rests_at(piece_id, 640.0, 550.0 - HALF)

    # (3) AC-008-5, D-07
    def test_req_008_square_dropped_left_of_base_falls_to_floor(self):
        """REQ-008 AC-008-5: 土台の左の外（x = 100）に落とした正方形が床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(100.0, 400.0)
        self.assert_rests_at(piece_id, 100.0, 700.0 - HALF)

    def test_req_008_square_dropped_right_of_base_falls_to_floor(self):
        """REQ-008 AC-008-5: 土台の右の外（x = 1200）に落とした正方形が床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(1200.0, 400.0)
        self.assert_rests_at(piece_id, 1200.0, 700.0 - HALF)

    def test_req_008_square_dropped_off_screen_falls_to_floor(self):
        """REQ-008 AC-008-5, D-07: 画面外（x = −200）に落とした正方形も床（y 700）まで落ちて止まる。"""
        piece_id = self.drop_square(-200.0, 400.0)
        self.assert_rests_at(piece_id, -200.0, 700.0 - HALF)

    # (4) AC-006-3
    def test_req_006_nothing_moves_before_add_piece(self):
        """REQ-006 AC-006-3: add_piece する前は世界にオブジェクトがなく、step しても何も現れない。"""
        self.assertEqual(self.world.poses(), {})
        self.world.step(1.0)
        self.assertEqual(self.world.poses(), {})

    # (5) DES-009 例外
    def test_req_007_add_piece_with_two_vertices_raises_value_error(self):
        """REQ-007（DES-009）: 頂点数2の形状を add_piece すると ValueError。"""
        shape = make_polygon_shape([[-HALF, 0.0], [HALF, 0.0]])
        with self.assertRaises(ValueError):
            self.world.add_piece(shape, self.world_mod.Pose(640.0, 100.0, 0.0))

    # (6) D-11
    def test_req_007_step_1_30_equals_four_steps_of_1_120(self):
        """REQ-007（NFR-002, D-11）: step(1/30) と step(1/120)×4 の結果が一致する。"""
        world_mod = self.world_mod
        world_a = world_mod.PhysicsWorld(world_mod.PhysicsConfig())
        world_b = world_mod.PhysicsWorld(world_mod.PhysicsConfig())
        id_a = world_a.add_piece(make_square_shape(), world_mod.Pose(640.0, 100.0, 0.0))
        id_b = world_b.add_piece(make_square_shape(), world_mod.Pose(640.0, 100.0, 0.0))
        for _ in range(10):  # 1/30 秒 × 10 回 = 1/3 秒分を比べる
            world_a.step(1 / 30)
            for _ in range(4):
                world_b.step(1 / 120)
            pose_a = world_a.poses()[id_a]
            pose_b = world_b.poses()[id_b]
            self.assertAlmostEqual(pose_a.x, pose_b.x, places=9)
            self.assertAlmostEqual(pose_a.y, pose_b.y, places=9)
            self.assertAlmostEqual(pose_a.angle_deg, pose_b.angle_deg, places=9)


# ---- T-034 のテスト用の補助 ----

OVERLAP_TOL_PX2 = 1.0  # 重なり面積の許容値（px²、AC-007-2）
MOVED_MIN_PX = 2.0  # 「押されて位置が変わった」とみなす移動量の下限（px、AC-007-3）
INSIDE_TOL_PX = 1.0  # 凸包の内側の判定の許容誤差（px、AC-005-9）

# AC-007-3 の横からぶつける板の配置（T-106 で見直し）。
# 以前の配置（30×300、傾き −25度、すき間 120px）では、板が倒れる間ずっと土台に触れていて
# 接触中の減衰（CR-004 の D）を受け、上の正方形が動く距離が 2.2px（基準 2.0px）しかなかった。
# 板を近づけて重くし、倒れた板が上の正方形の右上の角に当たって押しのけるようにした。
# 値を少し変えても（幅 ±5px、高さ ±10px、傾き ±1度、すき間 ±3px の 81 通り）、動く距離は
# 減衰なしで 126px 以上、接触中の減衰 0.2 で 51px 以上になることを確かめた中央の値
SIDE_HIT_PLANK_W = 42.0
SIDE_HIT_PLANK_H = 290.0
SIDE_HIT_LEAN_DEG = -13.0  # 左回りに傾けて、左（積まれたオブジェクトの側）へ倒す
SIDE_HIT_GAP = 3.0  # 上の正方形の右の面と、傾ける前の板の左の面（板の重心の x − 幅/2）の x の差（px）


def polygon_centroid(vertices):
    """多角形（凹形状も可）の面積重心を返す。"""
    v = np.asarray(vertices, dtype=np.float64)
    x, y = v[:, 0], v[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    cx = ((x + x1) * cross).sum() / (6 * area)
    cy = ((y + y1) * cross).sum() / (6 * area)
    return np.array([cx, cy])


def centered_vertices(vertices):
    """頂点列を重心が原点になるよう平行移動する（PieceShape.vertices の約束、3.3）。"""
    v = np.asarray(vertices, dtype=np.float64)
    return v - polygon_centroid(v)


def signed_area(vertices):
    v = np.asarray(vertices, dtype=np.float64)
    x, y = v[:, 0], v[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2)


def to_world(local_vertices, pose):
    """形状の頂点（重心原点）を Pose でワールド座標へ移す（角度は右回り正、3.2）。"""
    a = np.radians(pose.angle_deg)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, -s], [s, c]])
    return np.asarray(local_vertices, dtype=np.float64) @ rot.T + [pose.x, pose.y]


def to_local(world_point, pose):
    """ワールド座標の点を、Pose の物体の重心原点の座標へ移す（to_world の逆）。"""
    a = np.radians(pose.angle_deg)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, -s], [s, c]])
    return (np.asarray(world_point, dtype=np.float64) - [pose.x, pose.y]) @ rot


def convex_overlap_area(poly_a, poly_b):
    """凸多角形どうしの重なり面積（Sutherland–Hodgman で切り抜く）。"""
    clip = np.asarray(poly_b, dtype=np.float64)
    if signed_area(clip) < 0:
        clip = clip[::-1]  # 反時計回り（数学的な正の向き）にそろえる
    output = [tuple(p) for p in np.asarray(poly_a, dtype=np.float64)]
    n = len(clip)
    for i in range(n):
        if not output:
            break
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % n]

        def inside(p):
            return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) >= 0

        def intersect(p, q):
            # 直線 ab と線分 pq の交点
            dx, dy = q[0] - p[0], q[1] - p[1]
            ex, ey = bx - ax, by - ay
            denom = ex * dy - ey * dx
            t = (ex * (ay - p[1]) - ey * (ax - p[0])) / denom
            return (p[0] + t * dx, p[1] + t * dy)

        inp = output
        output = []
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur):
                if not inside(prev):
                    output.append(intersect(prev, cur))
                output.append(cur)
            elif inside(prev):
                output.append(intersect(prev, cur))
    if len(output) < 3:
        return 0.0
    return abs(signed_area(output))


def point_in_polygon(point, polygon):
    """点が多角形（凹形状も可）の内部にあるか（レイキャスト法）。"""
    px, py = point
    v = np.asarray(polygon, dtype=np.float64)
    inside = False
    n = len(v)
    for i in range(n):
        x1, y1 = v[i]
        x2, y2 = v[(i + 1) % n]
        if (y1 > py) != (y2 > py):
            x_cross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_cross:
                inside = not inside
    return inside


def convex_hull(points):
    """凸包の頂点列（Andrew の単調鎖法）。"""
    pts = sorted(map(tuple, np.asarray(points, dtype=np.float64)))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def distance_inside_convex(point, hull):
    """点から凸多角形の各辺までの符号付き距離の最小値（正なら内側）。"""
    h = np.asarray(hull, dtype=np.float64)
    if signed_area(h) < 0:
        h = h[::-1]
    best = np.inf
    for i in range(len(h)):
        a, b = h[i], h[(i + 1) % len(h)]
        edge = b - a
        d = (edge[0] * (point[1] - a[1]) - edge[1] * (point[0] - a[0])) / np.hypot(*edge)
        best = min(best, d)
    return best


def rect_vertices(width, height):
    """幅 width・高さ height・重心が原点の長方形の頂点列。"""
    hw, hh = width / 2, height / 2
    return [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]


# U字形（上が開いた形。y 下向き）: 外形 120×80、壁の厚さ 20、底の厚さ 20、凹み 80×60
U_WIDTH = 120.0
U_HEIGHT = 80.0
U_WALL = 20.0
U_BOTTOM = 20.0
U_RAW = [
    [0.0, 0.0], [U_WALL, 0.0], [U_WALL, U_HEIGHT - U_BOTTOM],
    [U_WIDTH - U_WALL, U_HEIGHT - U_BOTTOM], [U_WIDTH - U_WALL, 0.0],
    [U_WIDTH, 0.0], [U_WIDTH, U_HEIGHT], [0.0, U_HEIGHT],
]
SMALL_SIDE = 30.0  # 凹みに落とす小さな正方形の一辺（凹みの幅 80 より小さい）

MASS_PER_AREA_TOL = 1e-6  # 質量÷面積の許容誤差（AC-007-4）
MATERIAL_TOL = 1e-9  # 摩擦係数・反発係数の比較の許容誤差（AC-007-5）
POSITION_MATCH_TOL = 1e-6  # 内部の物体と poses() の ID を位置で対応づけるときの許容誤差（px）


def inspect_physics_internals(world):
    """PhysicsWorld の内部の pymunk オブジェクトを読み出す（T-034 (4)(5)、T-038 (3)、T-040 (2)、T-106、案B）。

    DES-009 の公開インタフェースには質量・摩擦係数・反発係数・休止（スリープ）の
    有無・速度・角速度・繰り返し回数を読み出す方法がないため、テストで内部（pymunk の空間）を参照するのは
    この関数1か所だけにする。内部の実装が変わったときは、この関数だけを直す。

    戻り値:
      pieces: 動く物体ごとの dict のリスト
        - position: (x, y) 重心のワールド座標（poses() と対応づけるため）
        - mass: 質量
        - materials: 物体が持つ全衝突形状の (摩擦係数, 反発係数) のリスト
        - sleeping: 休止中かどうか（T-038）
        - speed: 並進速度の大きさ（px/秒、T-040）
        - angular_speed_deg: 角速度の大きさ（度/秒、T-040）
      static_shapes: 静的な衝突形状（土台・床）ごとの dict のリスト
        - bbox: (x_min, y_min, x_max, y_max) ワールド座標
        - material: (摩擦係数, 反発係数)
      sleep_time_threshold: 休止するまでの時間（秒）。pymunk の既定値は無限大（休止しない）（T-038）
      iterations: 物理演算の繰り返し回数（Space.iterations）。pymunk の既定値は 10（T-106、CR-004 の B）
    """
    import pymunk

    space = world._space
    pieces = []
    for body in space.bodies:
        if body.body_type != pymunk.Body.DYNAMIC:
            continue
        pieces.append(
            {
                "position": (float(body.position.x), float(body.position.y)),
                "mass": float(body.mass),
                "materials": [
                    (float(s.friction), float(s.elasticity)) for s in body.shapes
                ],
                "sleeping": bool(body.is_sleeping),
                "speed": float(body.velocity.length),
                "angular_speed_deg": abs(float(np.degrees(body.angular_velocity))),
            }
        )
    static_shapes = []
    for shape in space.shapes:
        if shape.body.body_type != pymunk.Body.STATIC:
            continue
        bb = shape.cache_bb()  # pymunk の bottom/top は y の小さい側/大きい側
        static_shapes.append(
            {
                "bbox": (float(bb.left), float(bb.bottom), float(bb.right), float(bb.top)),
                "material": (float(shape.friction), float(shape.elasticity)),
            }
        )
    return {
        "pieces": pieces,
        "static_shapes": static_shapes,
        "sleep_time_threshold": float(space.sleep_time_threshold),
        "iterations": int(space.iterations),
    }


class TestPhysicsWorldCollision(unittest.TestCase):
    """T-034: 凹形状の衝突・押されたオブジェクトの移動（DES-009）。"""

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def add(self, vertices, x, y, angle_deg=0.0):
        return self.world.add_piece(
            make_polygon_shape(vertices), self.world_mod.Pose(x, y, angle_deg)
        )

    # (1) AC-005-9
    def test_req_005_small_square_rests_inside_u_shape_concavity(self):
        """REQ-005 AC-005-9: 土台上の U字形の凹みの真上から小さな正方形を落とすと、
        凹みの中（凸包の内側かつ U字形の外側）で止まる（凹みを埋めない）。"""
        u_local = centered_vertices(U_RAW)
        u_centroid_from_top = polygon_centroid(U_RAW)[1]
        # U字形の下端が土台の上面（y 550）のわずか上になるように置く
        u_id = self.add(u_local, 640.0, 550.0 - 1.0 - (U_HEIGHT - u_centroid_from_top))
        self.world.step(SETTLE_SECONDS)
        u_pose = self.world.poses()[u_id]

        # 凹みの中心の真上（U字形の上端より 60px 上）から正方形を落とす
        notch_center_local = np.array([U_WIDTH / 2, (U_HEIGHT - U_BOTTOM) / 2]) - polygon_centroid(U_RAW)
        drop_x = to_world([notch_center_local], u_pose)[0][0]
        u_top_y = to_world(u_local, u_pose)[:, 1].min()
        sq_id = self.add(rect_vertices(SMALL_SIDE, SMALL_SIDE), drop_x, u_top_y - 60.0)
        self.world.step(SETTLE_SECONDS)

        poses = self.world.poses()
        u_pose, sq_pose = poses[u_id], poses[sq_id]
        hull = convex_hull(u_local)
        sq_world = to_world(rect_vertices(SMALL_SIDE, SMALL_SIDE), sq_pose)
        sq_center_local = to_local([sq_pose.x, sq_pose.y], u_pose)
        # 正方形の全頂点が U字形の凸包の内側にある
        for corner in sq_world:
            self.assertGreaterEqual(
                distance_inside_convex(to_local(corner, u_pose), hull), -INSIDE_TOL_PX
            )
        # 正方形の重心は U字形の外側（凹みの空間）にある
        self.assertFalse(point_in_polygon(sq_center_local, u_local))

    # (2) AC-007-2
    def test_req_007_stacked_pieces_do_not_overlap_after_settling(self):
        """REQ-007 AC-007-2: 2つのオブジェクトを重ねて落としても、静止後に重なり面積が 1px² 未満。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        plank = rect_vertices(120.0, 30.0)
        bottom_id = self.add(plank, 640.0, 550.0 - 15.0 - 1.0)
        self.world.step(1.0)
        # 横に 10px ずらし、下のオブジェクトの真上から落とす
        top_id = self.add(square, 650.0, 400.0)
        self.world.step(SETTLE_SECONDS)

        poses = self.world.poses()
        bottom_world = to_world(plank, poses[bottom_id])
        top_world = to_world(square, poses[top_id])
        # 上のオブジェクトが下のオブジェクトの上に載っている（床・土台に直接落ちていない）
        self.assertLess(poses[top_id].y, poses[bottom_id].y)
        self.assertLess(convex_overlap_area(bottom_world, top_world), OVERLAP_TOL_PX2)

    # (3) AC-007-3
    def test_req_007_stacked_piece_moves_when_hit_from_side(self):
        """REQ-007 AC-007-3: 積まれたオブジェクトに横から別のオブジェクト（倒れる板）を
        ぶつけると、積まれたオブジェクトの位置が変わる。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        self.add(square, 640.0, 550.0 - HALF - 1.0)
        self.world.step(1.0)
        top_id = self.add(square, 640.0, 550.0 - SQUARE_SIDE - HALF - 1.0)
        self.world.step(2.0)
        before = self.world.poses()[top_id]
        # 積まれた状態で止まっている（ぶつける前は動かない）
        self.world.step(0.5)
        still = self.world.poses()[top_id]
        self.assertLessEqual(abs(still.x - before.x), STILL_TOL_PX)

        # 積まれたオブジェクトのすぐ右に、左へ傾けた板を立てる。
        # 板は倒れて、上の正方形の右上の角に横から当たり、正方形を左へ押しのける
        plank_x = 640.0 + HALF + SIDE_HIT_GAP + SIDE_HIT_PLANK_W / 2
        plank_y = 550.0 - (SIDE_HIT_PLANK_H / 2) * np.cos(np.radians(SIDE_HIT_LEAN_DEG)) - 12.0
        self.add(
            rect_vertices(SIDE_HIT_PLANK_W, SIDE_HIT_PLANK_H), plank_x, plank_y, SIDE_HIT_LEAN_DEG
        )
        self.world.step(SETTLE_SECONDS)

        after = self.world.poses()[top_id]
        moved = np.hypot(after.x - still.x, after.y - still.y)
        self.assertGreaterEqual(moved, MOVED_MIN_PX)


class TestPhysicsWorldMassAndMaterial(unittest.TestCase):
    """T-034 (4)(5): 質量と材質（DES-009、REQ-007 AC-007-4, AC-007-5）。

    内部の確認は inspect_physics_internals だけで行う（案B）。
    凹形状（U字形）を含め、凸多角形に分解した後の全衝突形状を確認する。
    """

    # 空中の離れた位置に置く（step しないので動かない）
    SHAPES = {
        "square": (rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 300.0, 100.0),
        "rect": (rect_vertices(120.0, 30.0), 640.0, 100.0),
        "u_shape": (centered_vertices(U_RAW), 1000.0, 100.0),
    }

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)
        self.ids = {}
        for name, (vertices, x, y) in self.SHAPES.items():
            self.ids[name] = self.world.add_piece(
                make_polygon_shape(vertices), self.world_mod.Pose(x, y, 0.0)
            )
        self.internals = inspect_physics_internals(self.world)

    def piece_internal(self, piece_id):
        """poses() の位置と一致する内部の物体を1つ返す。"""
        pose = self.world.poses()[piece_id]
        matches = [
            p
            for p in self.internals["pieces"]
            if abs(p["position"][0] - pose.x) <= POSITION_MATCH_TOL
            and abs(p["position"][1] - pose.y) <= POSITION_MATCH_TOL
        ]
        self.assertEqual(len(matches), 1, f"ID {piece_id} に対応する内部の物体が1つではない")
        return matches[0]

    def base_shapes(self):
        """bbox が base_rect と一致する静的形状（土台）を返す。"""
        x, top, width, height = self.config.base_rect
        expected = (x, top, x + width, top + height)
        found = [
            s
            for s in self.internals["static_shapes"]
            if all(abs(a - b) <= POSITION_MATCH_TOL for a, b in zip(s["bbox"], expected))
        ]
        self.assertGreaterEqual(len(found), 1, "土台の衝突形状が見つからない")
        return found

    # (4) AC-007-4
    def test_req_007_mass_divided_by_area_is_density_1_0(self):
        """REQ-007 AC-007-4: 各オブジェクト（凹形状を含む）の質量÷面積が 1.0（誤差1e-6）。"""
        for name, (vertices, _, _) in self.SHAPES.items():
            with self.subTest(shape=name):
                area = abs(signed_area(vertices))
                mass = self.piece_internal(self.ids[name])["mass"]
                self.assertAlmostEqual(mass / area, 1.0, delta=MASS_PER_AREA_TOL)

    def test_req_007_mass_divided_by_area_is_equal_for_any_two_pieces(self):
        """REQ-007 AC-007-4: 任意の2つのオブジェクトで質量÷面積が等しい（誤差1e-6）。"""
        ratios = {
            name: self.piece_internal(self.ids[name])["mass"] / abs(signed_area(vertices))
            for name, (vertices, _, _) in self.SHAPES.items()
        }
        names = list(ratios)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                with self.subTest(pair=(names[i], names[j])):
                    self.assertAlmostEqual(
                        ratios[names[i]], ratios[names[j]], delta=MASS_PER_AREA_TOL
                    )

    # (5) AC-007-5
    def test_req_007_all_piece_shapes_have_friction_0_7_and_elasticity_0_1(self):
        """REQ-007 AC-007-5: 全オブジェクトの全衝突形状の摩擦係数が 0.7、反発係数が 0.1。"""
        for name in self.SHAPES:
            materials = self.piece_internal(self.ids[name])["materials"]
            self.assertGreaterEqual(len(materials), 1)
            for k, (friction, elasticity) in enumerate(materials):
                with self.subTest(shape=name, part=k):
                    self.assertAlmostEqual(friction, 0.7, delta=MATERIAL_TOL)
                    self.assertAlmostEqual(elasticity, 0.1, delta=MATERIAL_TOL)

    def test_req_007_base_has_friction_0_7_and_elasticity_0_1(self):
        """REQ-007 AC-007-5: 土台の摩擦係数が 0.7、反発係数が 0.1。"""
        for k, shape in enumerate(self.base_shapes()):
            friction, elasticity = shape["material"]
            with self.subTest(part=k):
                self.assertAlmostEqual(friction, 0.7, delta=MATERIAL_TOL)
                self.assertAlmostEqual(elasticity, 0.1, delta=MATERIAL_TOL)


# ---- T-036 のテスト用の補助 ----

FLOOR_Y = 700.0  # 床の上面（3.2）
BASE_LEFT_X = 390.0  # 土台の左の側面（3.2）
BASE_RIGHT_X = 890.0  # 土台の右の側面（3.2）
CHECK_DT = 1 / 30  # 床との接触を調べながら進めるときの刻み（秒。画面の1フレーム相当）
FLOOR_TOUCH_TOL_PX = 3.0  # 「床に触れている」とみなす、最も低い点と床の上面の差の許容値（px）
FAR_FROM_FLOOR_PX = 40.0  # 「床から離れている」とみなす、最も低い点と床の上面の距離の下限（px）
SIDE_TOUCH_TOL_PX = 1.0  # 「土台の側面に接している」とみなす x の差の許容値（px）

# 逆L字形（フック）: 横棒を土台の上面に載せ、脚を土台の左の側面に沿って垂らす（y 下向き）。
# 横棒 60×20、脚 20×120（横棒の下に 100 垂れる）。重心は脚の内側の面より 2.5px 外側にあるため、
# 土台の角を支点に脚の下端が土台の側面へ押し付けられて止まる。脚の下端は床より約 50px 上
HOOK_BAR_LEN = 60.0
HOOK_BAR_T = 20.0
HOOK_LEG_T = 20.0
HOOK_LEG_LEN = 100.0
HOOK_RAW = [
    [0.0, 0.0], [HOOK_BAR_LEN, 0.0], [HOOK_BAR_LEN, HOOK_BAR_T],
    [HOOK_LEG_T, HOOK_BAR_T], [HOOK_LEG_T, HOOK_BAR_T + HOOK_LEG_LEN],
    [0.0, HOOK_BAR_T + HOOK_LEG_LEN],
]
HOOK_LEG_INNER_BOTTOM = 4  # HOOK_RAW のうち、脚の内側の面の下端の頂点の番号

# (3) 積まれたオブジェクトを倒れる板で土台の右の外へ押し出す配置。
# 値を少し変えても（土台上の位置 ±5px、傾き ±1度、板の寸法 ±5〜15px など）
# 押し出された正方形が最初に床に触れることを確かめた中央の値
PUSH_STACK_X = 855.0  # 下の正方形の重心 x（右端 880 は土台の右の側面 890 の内側）
PUSH_TOP_DX = 8.0  # 上の正方形を下の正方形より右へずらす量（px）
PUSH_PLANK_W = 55.0
PUSH_PLANK_H = 285.0
PUSH_PLANK_LEAN_DEG = 14.0  # 右回りに傾けて、右（積まれたオブジェクトの側）へ倒す
PUSH_PLANK_GAP = 17.0  # 下の正方形の左の面と板の右の面の距離（px）
PUSH_MAX_SECONDS = 4.0  # 床に触れるまで待つ上限（秒）


def lowest_y(local_vertices, pose):
    """オブジェクトの最も低い点（ワールド y の最大値）。"""
    return float(to_world(local_vertices, pose)[:, 1].max())


class TestPhysicsWorldFloorContact(unittest.TestCase):
    """T-036: 床との接触の判定 has_floor_contact（DES-009、REQ-008 AC-008-1, AC-008-6）。

    「床との接触」は床（上面 y = 700）に触れたことで、土台に触れていることではない。
    """

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def add(self, vertices, x, y, angle_deg=0.0):
        return self.world.add_piece(
            make_polygon_shape(vertices), self.world_mod.Pose(x, y, angle_deg)
        )

    def assert_no_floor_contact_while_stepping(self, seconds):
        """CHECK_DT 刻みで seconds 秒進め、その間ずっと has_floor_contact が False であることを確認する。"""
        for _ in range(round(seconds / CHECK_DT)):
            self.world.step(CHECK_DT)
            self.assertFalse(self.world.has_floor_contact())

    def settle_square_on_base(self):
        """土台の上に正方形を落として止め、ID を返す。"""
        piece_id = self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 640.0, 400.0)
        self.world.step(SETTLE_SECONDS)
        return piece_id

    # (1) AC-008-1: 土台の上で止まった正方形だけのとき False
    def test_req_008_square_resting_on_base_has_no_floor_contact(self):
        """REQ-008 AC-008-1: 土台の上に落として止まった正方形だけのとき、落下中も静止後も False。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        piece_id = self.add(square, 640.0, 400.0)
        self.assert_no_floor_contact_while_stepping(SETTLE_SECONDS)
        # 土台の上面で止まっている（土台には触れている）
        self.assertAlmostEqual(
            lowest_y(square, self.world.poses()[piece_id]), 550.0, delta=REST_TOL_PX
        )
        self.assertFalse(self.world.has_floor_contact())

    def test_req_008_square_stacked_on_square_on_base_has_no_floor_contact(self):
        """REQ-008 AC-008-1: 土台の上に積んだ2つの正方形（上の正方形は土台の上の物体に載る）だけのとき False。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        self.settle_square_on_base()
        top_id = self.add(square, 640.0, 300.0)
        self.assert_no_floor_contact_while_stepping(SETTLE_SECONDS)
        # 上の正方形は下の正方形の上に載っている
        self.assertAlmostEqual(
            lowest_y(square, self.world.poses()[top_id]), 550.0 - SQUARE_SIDE, delta=REST_TOL_PX
        )
        self.assertFalse(self.world.has_floor_contact())

    def test_req_008_piece_touching_base_side_has_no_floor_contact(self):
        """REQ-008 AC-008-1: 土台の側面に触れている（床には触れていない）オブジェクトだけのとき False。"""
        hook_local = centered_vertices(HOOK_RAW)
        centroid = polygon_centroid(HOOK_RAW)
        # 脚の内側の面を土台の左の側面 x = 390 に合わせ、横棒の下面を土台の上面の 1px 上に置く
        x = BASE_LEFT_X - HOOK_LEG_T + centroid[0]
        y = 550.0 - 1.0 - HOOK_BAR_T + centroid[1]
        hook_id = self.add(hook_local, x, y)
        self.assert_no_floor_contact_while_stepping(SETTLE_SECONDS)

        pose = self.world.poses()[hook_id]
        hook_world = to_world(hook_local, pose)
        # 脚の内側の下端が土台の左の側面に接している
        leg_x, leg_y = hook_world[HOOK_LEG_INNER_BOTTOM]
        self.assertAlmostEqual(leg_x, BASE_LEFT_X, delta=SIDE_TOUCH_TOL_PX)
        self.assertGreater(leg_y, 550.0)  # 土台の上面より下（側面の高さ）
        # 床からは離れている
        self.assertLess(hook_world[:, 1].max(), FLOOR_Y - FAR_FROM_FLOOR_PX)
        self.assertFalse(self.world.has_floor_contact())

    # (2) AC-008-1, D-07: 土台の外に落とした正方形が床に触れたら True
    def test_req_008_square_dropped_outside_base_touches_floor(self):
        """REQ-008 AC-008-1: 土台の上にオブジェクトがある状態で、そのターンに土台の外
        （x = 100、1200、画面外の −200。D-07）に落とした正方形が床に触れたら True。
        床に届く前は False。"""
        for drop_x in (100.0, 1200.0, -200.0):
            with self.subTest(x=drop_x):
                self.setUp()
                self.settle_square_on_base()
                self.assertFalse(self.world.has_floor_contact())
                square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
                piece_id = self.add(square, drop_x, 400.0)
                # 0.5 秒後（下端は約 537）はまだ床に届いていない
                self.assert_no_floor_contact_while_stepping(0.5)
                self.world.step(SETTLE_SECONDS)
                # 床の上に載っている
                self.assertAlmostEqual(
                    lowest_y(square, self.world.poses()[piece_id]), FLOOR_Y,
                    delta=FLOOR_TOUCH_TOL_PX,
                )
                self.assertTrue(self.world.has_floor_contact())

    def test_req_008_floor_contact_becomes_true_when_falling_square_reaches_floor(self):
        """REQ-008 AC-008-1, AC-008-8: 土台の外に落とした正方形は、床に触れた時点で
        （静止を待たずに）True になる。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        piece_id = self.add(square, 100.0, 400.0)
        for _ in range(round(SETTLE_SECONDS / CHECK_DT)):
            self.world.step(CHECK_DT)
            if self.world.has_floor_contact():
                break
        else:
            self.fail("床に触れても has_floor_contact が True にならない")
        # True になった時点で正方形の下端が床の上面に達している
        self.assertGreaterEqual(
            lowest_y(square, self.world.poses()[piece_id]), FLOOR_Y - FLOOR_TOUCH_TOL_PX
        )

    # (3) AC-008-1: 積まれたオブジェクトが押し出されて床に触れたら True
    def test_req_008_stacked_piece_pushed_off_base_touches_floor(self):
        """REQ-008 AC-008-1: 土台の上に積まれたオブジェクトが、倒れる板に押し出されて
        土台の外の床に触れたら True。最初に床に触れるのは押し出されたオブジェクトで、
        倒した板・土台の上の正方形は床に触れていない。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        bottom_id = self.add(square, PUSH_STACK_X, 550.0 - HALF - 1.0)
        self.world.step(1.0)
        top_id = self.add(square, PUSH_STACK_X + PUSH_TOP_DX, 550.0 - SQUARE_SIDE - HALF - 1.0)
        self.world.step(2.0)
        # 積まれた状態では床に触れていない
        self.assertFalse(self.world.has_floor_contact())
        self.assertLess(self.world.poses()[top_id].x, BASE_RIGHT_X)

        # 積まれたオブジェクトの左に、右へ傾けた板を立てる。板は右へ倒れて上の正方形を押し出す
        plank = rect_vertices(PUSH_PLANK_W, PUSH_PLANK_H)
        plank_x = PUSH_STACK_X - HALF - PUSH_PLANK_GAP - PUSH_PLANK_W / 2
        plank_y = 550.0 - (PUSH_PLANK_H / 2) * np.cos(np.radians(PUSH_PLANK_LEAN_DEG)) - 12.0
        plank_id = self.add(plank, plank_x, plank_y, PUSH_PLANK_LEAN_DEG)

        for _ in range(round(PUSH_MAX_SECONDS / CHECK_DT)):
            self.world.step(CHECK_DT)
            if self.world.has_floor_contact():
                break
        else:
            self.fail("押し出されたオブジェクトが床に触れても has_floor_contact が True にならない")

        poses = self.world.poses()
        # 上の正方形が土台の外へ押し出され、床に触れている
        self.assertGreater(poses[top_id].x, BASE_RIGHT_X)
        self.assertGreaterEqual(lowest_y(square, poses[top_id]), FLOOR_Y - FLOOR_TOUCH_TOL_PX)
        # 板と下の正方形は床から離れている（True の原因は押し出されたオブジェクト）
        self.assertLess(lowest_y(plank, poses[plank_id]), FLOOR_Y - FAR_FROM_FLOOR_PX)
        self.assertLess(lowest_y(square, poses[bottom_id]), FLOOR_Y - FAR_FROM_FLOOR_PX)

    # (4) AC-008-6: add_piece していない（落下前の）形状は判定の対象外
    def test_req_008_empty_world_has_no_floor_contact(self):
        """REQ-008 AC-008-6: add_piece する前（オブジェクトがない）は、step しても False。"""
        self.assertFalse(self.world.has_floor_contact())
        self.world.step(1.0)
        self.assertFalse(self.world.has_floor_contact())

    def test_req_008_shape_not_added_is_not_checked_for_floor_contact(self):
        """REQ-008 AC-008-6: 落下前の形状（PhysicsWorld に add_piece していない）は、
        床の上の位置にあるとしても判定の対象外で False のまま。add_piece して床に置くと True。"""
        self.settle_square_on_base()
        pending_shape = make_square_shape()  # 落下前のオブジェクト（まだ世界に入っていない）
        pending_pose = self.world_mod.Pose(100.0, FLOOR_Y - HALF, 0.0)  # 床の上の位置
        self.assertFalse(self.world.has_floor_contact())
        self.assert_no_floor_contact_while_stepping(1.0)
        self.assertEqual(len(self.world.poses()), 1)  # 世界には土台の上の正方形だけ

        # 同じ形状を add_piece すると判定の対象になる
        self.world.add_piece(pending_shape, pending_pose)
        self.world.step(0.5)
        self.assertTrue(self.world.has_floor_contact())


# ---- T-038 のテスト用の補助 ----

SETTLE_DT = 1 / 60  # 静止の判定を調べながら進めるときの刻み（秒。画面の1フレーム相当）
SETTLE_DURATION = 2.0  # 静止の継続時間（AC-008-2）
BEFORE_DURATION = 1.9  # 継続時間の直前（この時点ではまだ False）
AFTER_DURATION = 2.1  # 継続時間の直後（この時点では True）
BUMP_AT = 1.5  # 計時中に別のオブジェクトをぶつける時点（継続時間、AC-008-7）
BUMP_DROP_GAP_PX = 20.0  # ぶつけるオブジェクトを、止まっている正方形の上面からどれだけ上で放すか（px）
SETTLE_WAIT_MAX = 5.0  # ぶつけた後、再び静止して True になるまで待つ上限（秒）
DROP_SETTLE_WAIT_MAX = 5.0  # 高い所から落とした正方形が静止して True になるまで待つ上限（秒）
SLEEP_WAIT_MAX = 10.0  # 静止した正方形が休止するまで待つ上限（秒。NFR-003-1 の10秒）
RESTING_Y = 550.0 - HALF  # 土台の上面に載った正方形の重心 y


def steps_for(seconds):
    """seconds 秒を SETTLE_DT 刻みで進めるときの回数。"""
    return round(seconds / SETTLE_DT)


def sleeping_states(world):
    """動く物体ごとの休止中かどうか（bool）のリスト。内部の参照は inspect_physics_internals に任せる。"""
    return [p["sleeping"] for p in inspect_physics_internals(world)["pieces"]]


class TestPhysicsWorldSettle(unittest.TestCase):
    """T-038: 静止の判定 is_settled と休止（DES-009、REQ-008 AC-008-2, AC-008-7、REQ-007 AC-007-7）。

    時間はシミュレーション時間（step に渡した dt の合計）で数える。
    「土台の上で止まった正方形」は、重心を土台の上面にちょうど載る位置（下端 y 550）に置いて作る。
    置いた直後から速度・角速度が閾値以下になるので、継続時間の計時は時刻0付近から始まる。
    """

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def add_square(self, x, y):
        return self.world.add_piece(
            make_polygon_shape(rect_vertices(SQUARE_SIDE, SQUARE_SIDE)),
            self.world_mod.Pose(x, y, 0.0),
        )

    def step_and_assert_not_settled(self, seconds):
        """SETTLE_DT 刻みで seconds 秒進め、その間ずっと is_settled が False であることを確認する。"""
        for i in range(steps_for(seconds)):
            self.world.step(SETTLE_DT)
            self.assertFalse(
                self.world.is_settled(), f"{(i + 1) * SETTLE_DT:.3f} 秒進めた時点で True になった"
            )

    def step_until_settled(self, max_seconds):
        """SETTLE_DT 刻みで最大 max_seconds 秒進め、is_settled が True になったら進めた秒数を返す。"""
        for i in range(steps_for(max_seconds)):
            self.world.step(SETTLE_DT)
            if self.world.is_settled():
                return (i + 1) * SETTLE_DT
        self.fail(f"{max_seconds} 秒進めても is_settled が True にならない")

    # (1) AC-008-2
    def test_req_008_resting_square_is_not_settled_before_2_seconds(self):
        """REQ-008 AC-008-2: 土台の上で止まった正方形は、静止の状態が2秒続く前（1.9秒まで）は False。"""
        self.add_square(640.0, RESTING_Y)
        self.assertFalse(self.world.is_settled())  # step する前（継続時間0）
        self.step_and_assert_not_settled(BEFORE_DURATION)

    def test_req_008_resting_square_is_settled_after_2_seconds(self):
        """REQ-008 AC-008-2: 土台の上で止まった正方形は、静止の状態が2秒続いた後（2.1秒）は True。
        その間、正方形は土台の上面から動いていない（静止の状態が続いている）。"""
        piece_id = self.add_square(640.0, RESTING_Y)
        self.step_and_assert_not_settled(BEFORE_DURATION)
        for _ in range(steps_for(AFTER_DURATION - BEFORE_DURATION)):
            self.world.step(SETTLE_DT)
        self.assertTrue(self.world.is_settled())
        pose = self.world.poses()[piece_id]
        self.assertAlmostEqual(pose.x, 640.0, delta=STILL_TOL_PX)
        self.assertAlmostEqual(pose.y, RESTING_Y, delta=STILL_TOL_PX)

    def test_req_008_dropped_square_is_not_settled_while_falling_and_settles_later(self):
        """REQ-008 AC-008-2: 高い所から落とした正方形は、落下中・着地直後（落とした後2秒まで）は False で、
        土台の上で止まって2秒経つと True になる。"""
        piece_id = self.add_square(640.0, 400.0)
        # 落下・着地に0.5秒ほどかかるので、落とした後2秒の時点では静止の状態がまだ2秒続いていない
        self.step_and_assert_not_settled(SETTLE_DURATION)
        self.step_until_settled(DROP_SETTLE_WAIT_MAX)
        self.assertAlmostEqual(self.world.poses()[piece_id].y, RESTING_Y, delta=REST_TOL_PX)

    # (2) AC-008-7
    def test_req_008_bump_during_settle_count_restarts_timer(self):
        """REQ-008 AC-008-7: 継続時間が1.5秒の時点で、止まっている正方形の上に別の正方形を落として
        ぶつけると、計時が0からやり直しになり、ぶつけてから2秒経つまで False。その後、再び静止すると True。"""
        bottom_id = self.add_square(640.0, RESTING_Y)
        self.step_and_assert_not_settled(BUMP_AT)

        # 止まっている正方形の上面から 20px 上で別の正方形を放す（落下してぶつかる）
        top_y = RESTING_Y - SQUARE_SIDE - BUMP_DROP_GAP_PX
        top_id = self.add_square(640.0, top_y)
        # 計時がやり直しにならなければ、ぶつけてから 0.5 秒後（継続時間2.0秒）に True になってしまう
        self.step_and_assert_not_settled(SETTLE_DURATION)

        # 再び静止すれば True になる（いつまでも False のままではない）
        self.step_until_settled(SETTLE_WAIT_MAX)
        poses = self.world.poses()
        # ぶつけた正方形は下の正方形の上に載っている（ぶつかった）
        self.assertAlmostEqual(poses[top_id].y, RESTING_Y - SQUARE_SIDE, delta=REST_TOL_PX)
        self.assertAlmostEqual(poses[bottom_id].y, RESTING_Y, delta=REST_TOL_PX)

    # (3) AC-007-7
    def test_req_007_sleep_is_enabled(self):
        """REQ-007 AC-007-7: 休止（スリープ）機能が有効（休止するまでの時間が有限の正の値）。"""
        threshold = inspect_physics_internals(self.world)["sleep_time_threshold"]
        self.assertGreater(threshold, 0.0)
        self.assertLess(threshold, float("inf"))

    def test_req_007_resting_square_falls_asleep(self):
        """REQ-007 AC-007-7: 土台の上で止まった正方形は、10秒以内に休止する。"""
        self.add_square(640.0, RESTING_Y)
        for _ in range(steps_for(SLEEP_WAIT_MAX)):
            self.world.step(SETTLE_DT)
            if all(sleeping_states(self.world)):
                break
        sleeping = sleeping_states(self.world)
        self.assertEqual(len(sleeping), 1)
        self.assertTrue(all(sleeping), f"{SLEEP_WAIT_MAX} 秒進めても休止しない")


# ---- T-040 のテスト用の補助 ----

MOVING_SECONDS = 0.375  # freeze する前に進める時間（秒）。落下中・回転中のオブジェクトがある時点
TILT_DEG = 20.0  # 土台の角に当たって回転させるため、傾けて落とす正方形の角度（度）
TILTED_DROP_Y = 480.0  # 傾けた正方形を放す重心 y（約 0.3 秒で土台に当たり、その後回転する）
FREE_FALL_START_Y = 100.0  # 土台の外（x = 200）で自由落下させる正方形の重心 y
FROZEN_STEP_DTS = (1 / 120, 1 / 60, 1 / 30, 0.1, 0.5, 1.0)  # freeze 中に step に渡す dt（秒）
FROZEN_STEP_REPEAT = 10  # freeze 中に FROZEN_STEP_DTS を繰り返す回数
MOVING_SPEED_MIN = 10.0  # 「動いている」とみなす並進速度の下限（px/秒。settle_speed 2.0 より十分大きい）
MOVING_ANGULAR_SPEED_MIN = 10.0  # 「回転している」とみなす角速度の下限（度/秒。1.0 より十分大きい）
RESUMED_FALL_SECONDS = 0.2  # resume 後に進めて、落下距離を確かめる時間（秒）
TOWER_TOL_PX = 1.0  # tower_top_y の許容誤差（px、T-040 (4)）
BIG_SIDE = 100.0  # 高さ 100 の正方形の一辺（px）
BASE_TOP_Y = 550.0  # 土台の上面（3.2）


class TestPhysicsWorldFreezePosesTowerClear(unittest.TestCase):
    """T-040: 物理演算の停止・再開と、位置・高さ・全消去
    （DES-009、REQ-007 AC-007-6、REQ-006 AC-006-9 の前提、REQ-009 AC-009-1）。

    5章の状態遷移: SIMULATING で is_settled が True → freeze（撮影画面の間は止める）→
    次のターンの落下操作で resume → add_piece。再対戦では clear で全オブジェクトを取り除く。
    """

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    def add(self, vertices, x, y, angle_deg=0.0):
        return self.world.add_piece(
            make_polygon_shape(vertices), self.world_mod.Pose(x, y, angle_deg)
        )

    def add_moving_pieces(self):
        """落下中の正方形（土台の外）と、土台の角に当たって回転中の正方形を作り、
        MOVING_SECONDS 進めた状態にする。(落下中の ID, 回転中の ID) を返す。"""
        square = rect_vertices(SQUARE_SIDE, SQUARE_SIDE)
        falling_id = self.add(square, 200.0, FREE_FALL_START_Y)
        tilted_id = self.add(square, 640.0, TILTED_DROP_Y, TILT_DEG)
        self.world.step(MOVING_SECONDS)
        return falling_id, tilted_id

    def assert_poses_equal(self, actual, expected):
        """poses() の結果が ID・位置・角度とも完全に一致することを確認する。"""
        self.assertEqual(set(actual), set(expected))
        for piece_id, pose in expected.items():
            with self.subTest(piece_id=piece_id):
                self.assertEqual(actual[piece_id].x, pose.x)
                self.assertEqual(actual[piece_id].y, pose.y)
                self.assertEqual(actual[piece_id].angle_deg, pose.angle_deg)

    # (1) AC-007-6
    def test_req_007_poses_do_not_change_while_frozen(self):
        """REQ-007 AC-007-6: 動いているオブジェクトがあっても、freeze 中は step を何回
        （いろいろな dt で）呼んでも poses() が変わらない。"""
        self.add_moving_pieces()
        # 前提: freeze する直前は動いている（止まっているから変わらないのではない）
        speeds = [p["speed"] for p in inspect_physics_internals(self.world)["pieces"]]
        self.assertGreater(max(speeds), MOVING_SPEED_MIN)

        self.world.freeze()
        frozen = self.world.poses()
        for _ in range(FROZEN_STEP_REPEAT):
            for dt in FROZEN_STEP_DTS:
                self.world.step(dt)
                self.assert_poses_equal(self.world.poses(), frozen)

    def test_req_007_resting_tower_does_not_change_while_frozen(self):
        """REQ-007 AC-007-6: 静止の確定後（5章: is_settled が True → freeze）、撮影画面の間
        step を呼び続けても、積まれたオブジェクトの poses() が変わらない。"""
        self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 640.0, BASE_TOP_Y - HALF)
        self.add(rect_vertices(120.0, 30.0), 650.0, BASE_TOP_Y - SQUARE_SIDE - 15.0 - 1.0)
        self.world.step(SETTLE_SECONDS)
        self.world.freeze()
        frozen = self.world.poses()
        for _ in range(steps_for(SETTLE_SECONDS)):
            self.world.step(SETTLE_DT)
        self.assert_poses_equal(self.world.poses(), frozen)

    # (2) AC-007-6
    def test_req_007_resume_sets_all_velocities_to_zero(self):
        """REQ-007 AC-007-6: 動いているオブジェクト（落下中・回転中）を freeze → resume すると、
        再開した時点で全オブジェクトの速度・角速度が0になっている。"""
        self.add_moving_pieces()
        before = inspect_physics_internals(self.world)["pieces"]
        # 前提: freeze する直前は、落下している物体と回転している物体がある
        self.assertGreater(max(p["speed"] for p in before), MOVING_SPEED_MIN)
        self.assertGreater(max(p["angular_speed_deg"] for p in before), MOVING_ANGULAR_SPEED_MIN)

        self.world.freeze()
        self.world.resume()
        after = inspect_physics_internals(self.world)["pieces"]
        self.assertEqual(len(after), 2)
        for k, piece in enumerate(after):
            with self.subTest(piece=k):
                self.assertEqual(piece["speed"], 0.0)
                self.assertEqual(piece["angular_speed_deg"], 0.0)

    def test_req_007_resumed_piece_falls_again_from_rest(self):
        """REQ-007 AC-007-6: 落下中の正方形を freeze → resume した後、step すると再び動き出し、
        落下距離は静止から落とした場合の ½×900×t²（誤差5%以内）になる
        （freeze 前の速度を持ち越していない）。"""
        falling_id, _ = self.add_moving_pieces()
        self.world.freeze()
        self.world.resume()
        start_y = self.world.poses()[falling_id].y
        self.world.step(RESUMED_FALL_SECONDS)
        fallen = self.world.poses()[falling_id].y - start_y
        expected = 0.5 * 900.0 * RESUMED_FALL_SECONDS ** 2  # 18px（速度を持ち越すと約 85px）
        self.assertAlmostEqual(fallen, expected, delta=expected * 0.05)

    # (3) DES-009 poses
    def test_req_007_poses_returns_pose_for_each_id_from_add_piece(self):
        """REQ-007（DES-009）: poses() が add_piece で返した ID ごとに、その位置・角度を返す
        （step する前は add_piece に渡した Pose のまま）。"""
        placements = [
            (rect_vertices(SQUARE_SIDE, SQUARE_SIDE), self.world_mod.Pose(300.0, 100.0, 0.0)),
            (rect_vertices(120.0, 30.0), self.world_mod.Pose(640.0, 150.0, 30.0)),
            (centered_vertices(U_RAW), self.world_mod.Pose(1000.0, 200.0, -45.0)),
        ]
        expected = {}
        for vertices, pose in placements:
            piece_id = self.world.add_piece(make_polygon_shape(vertices), pose)
            expected[piece_id] = pose
        self.assertEqual(len(expected), len(placements))  # ID がすべて異なる

        poses = self.world.poses()
        self.assertEqual(set(poses), set(expected))
        for piece_id, pose in expected.items():
            with self.subTest(piece_id=piece_id):
                self.assertAlmostEqual(poses[piece_id].x, pose.x, delta=POSITION_MATCH_TOL)
                self.assertAlmostEqual(poses[piece_id].y, pose.y, delta=POSITION_MATCH_TOL)
                self.assertAlmostEqual(
                    poses[piece_id].angle_deg, pose.angle_deg, delta=POSITION_MATCH_TOL
                )

    # (4) AC-006-9 の前提
    def test_req_006_tower_top_y_is_base_top_when_no_pieces(self):
        """REQ-006（AC-006-9 の前提）: オブジェクトがないとき tower_top_y() は土台の上面 550。"""
        self.assertAlmostEqual(self.world.tower_top_y(), BASE_TOP_Y, delta=TOWER_TOL_PX)

    def test_req_006_tower_top_y_with_100px_square_on_base_is_450(self):
        """REQ-006（AC-006-9 の前提）: 高さ 100 の正方形を土台に載せたら tower_top_y() は 450（誤差1px）。"""
        self.add(rect_vertices(BIG_SIDE, BIG_SIDE), 640.0, BASE_TOP_Y - BIG_SIDE / 2 - 20.0)
        self.world.step(SETTLE_SECONDS)
        self.assertAlmostEqual(
            self.world.tower_top_y(), BASE_TOP_Y - BIG_SIDE, delta=TOWER_TOL_PX
        )

    def test_req_006_tower_top_y_is_highest_point_of_rotated_piece(self):
        """REQ-006（AC-006-9 の前提）: 45度回転した正方形（高さ 100）では、tower_top_y() は
        重心や回転前の上辺ではなく、回転後の最も高い点（角）の y になる。"""
        center_y = 300.0
        self.add(rect_vertices(BIG_SIDE, BIG_SIDE), 640.0, center_y, 45.0)
        # step しないので動かない。最も高い点は重心の (100/2)×√2 上
        expected = center_y - (BIG_SIDE / 2) * np.sqrt(2.0)  # 約 229.3（回転を無視すると 250）
        self.assertAlmostEqual(self.world.tower_top_y(), expected, delta=TOWER_TOL_PX)

    # (5) AC-009-1
    def test_req_009_clear_removes_all_pieces(self):
        """REQ-009 AC-009-1: clear() の後は poses() が空で、tower_top_y() は土台の上面 550 に戻る。"""
        self.add(rect_vertices(BIG_SIDE, BIG_SIDE), 640.0, BASE_TOP_Y - BIG_SIDE / 2)
        self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 100.0, 400.0)
        self.world.step(SETTLE_SECONDS)
        self.world.clear()
        self.assertEqual(self.world.poses(), {})
        self.assertAlmostEqual(self.world.tower_top_y(), BASE_TOP_Y, delta=TOWER_TOL_PX)
        # step しても何も現れない
        self.world.step(1.0)
        self.assertEqual(self.world.poses(), {})

    def test_req_009_base_remains_after_clear(self):
        """REQ-009 AC-009-1: clear() の後も土台は残り、新しく落とした正方形が土台の上面で止まる。"""
        self.add(rect_vertices(BIG_SIDE, BIG_SIDE), 640.0, BASE_TOP_Y - BIG_SIDE / 2)
        self.world.step(SETTLE_SECONDS)
        self.world.clear()

        piece_id = self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 640.0, 400.0)
        self.world.step(SETTLE_SECONDS)
        poses = self.world.poses()
        self.assertEqual(set(poses), {piece_id})  # 世界には新しい正方形だけ
        self.assertAlmostEqual(poses[piece_id].x, 640.0, delta=REST_TOL_PX)
        self.assertAlmostEqual(poses[piece_id].y, BASE_TOP_Y - HALF, delta=REST_TOL_PX)
        self.assertFalse(self.world.has_floor_contact())

    def test_req_009_floor_remains_after_clear(self):
        """REQ-009 AC-009-1: clear() の後も床は残り、土台の外に落とした正方形が床（y 700）で止まり、
        床との接触が判定される。"""
        self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 100.0, 400.0)
        self.world.step(SETTLE_SECONDS)
        self.world.clear()

        piece_id = self.add(rect_vertices(SQUARE_SIDE, SQUARE_SIDE), 100.0, 400.0)
        self.world.step(SETTLE_SECONDS)
        pose = self.world.poses()[piece_id]
        self.assertAlmostEqual(pose.x, 100.0, delta=REST_TOL_PX)
        self.assertAlmostEqual(pose.y, FLOOR_Y - HALF, delta=REST_TOL_PX)
        self.assertTrue(self.world.has_floor_contact())


# ---- T-042 のテスト用の補助 ----

# 小さな配置（2個）: 土台の上に積まれた正方形と、最後に落とす三角形（DES-010 のファイル形式）
LAYOUT_STACKED = {
    "vertices": [[-25.0, -25.0], [25.0, -25.0], [25.0, 25.0], [-25.0, 25.0]],
    "x": 640.0,
    "y": 525.0,
    "angle_deg": 0.0,
}
LAYOUT_DROPPED = {
    # 重心（面としての重心、D-12）が原点の三角形
    "vertices": [[-30.0, 20.0], [30.0, 20.0], [0.0, -40.0]],
    "x": 655.5,
    "y": 300.25,
    "angle_deg": 15.0,
}
SMALL_LAYOUT = {"pieces": [LAYOUT_STACKED, LAYOUT_DROPPED]}


class TestLoadLayout(unittest.TestCase):
    """DES-010: load_layout（NFR-003 のテスト用の配置ファイルの読み込み）。

    配置ファイルは tests/data/layouts/ には置かず（T-044 で作る）、一時フォルダに書き出して使う。
    """

    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)

    def write_json(self, data, name="layout.json"):
        """data を一時フォルダに JSON として書き出し、そのパスを返す。"""
        path = os.path.join(self._tmpdir.name, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        return path

    def load(self, data):
        return load_layout_module().load_layout(self.write_json(data))

    def test_nfr_003_returns_list_of_piece_shape_and_pose_tuples(self):
        """NFR-003 DES-010: list[tuple[PieceShape, Pose]] が返る。"""
        pose_type = load_world().Pose
        result = self.load(SMALL_LAYOUT)
        self.assertIsInstance(result, list)
        for item in result:
            self.assertIsInstance(item, tuple)
            self.assertEqual(len(item), 2)
            shape, pose = item
            self.assertIsInstance(shape, PieceShape)
            self.assertIsInstance(pose, pose_type)

    def test_nfr_003_count_and_order_match_json(self):
        """NFR-003 DES-010: 要素の数と順番が JSON の pieces と同じ。"""
        result = self.load(SMALL_LAYOUT)
        self.assertEqual(len(result), 2)
        for (shape, _), piece in zip(result, SMALL_LAYOUT["pieces"]):
            self.assertEqual(len(shape.vertices), len(piece["vertices"]))
        # 頂点数で並びを確かめる（正方形4、三角形3）
        self.assertEqual([len(shape.vertices) for shape, _ in result], [4, 3])

    def test_nfr_003_last_element_is_the_piece_to_drop(self):
        """NFR-003 DES-010: 最後の要素が落とすオブジェクト（JSON の最後の piece）である。"""
        shape, pose = self.load(SMALL_LAYOUT)[-1]
        np.testing.assert_array_equal(shape.vertices, np.array(LAYOUT_DROPPED["vertices"]))
        self.assertEqual(pose.x, LAYOUT_DROPPED["x"])
        self.assertEqual(pose.y, LAYOUT_DROPPED["y"])
        self.assertEqual(pose.angle_deg, LAYOUT_DROPPED["angle_deg"])

    def test_nfr_003_vertices_match_json(self):
        """NFR-003 DES-010: 各オブジェクトの頂点が JSON の値どおり（(M, 2) float64、design.md 3.3）。"""
        result = self.load(SMALL_LAYOUT)
        for (shape, _), piece in zip(result, SMALL_LAYOUT["pieces"]):
            vertices = np.asarray(shape.vertices)
            self.assertEqual(vertices.dtype, np.float64)
            self.assertEqual(vertices.shape, (len(piece["vertices"]), 2))
            np.testing.assert_array_equal(vertices, np.array(piece["vertices"], dtype=np.float64))

    def test_nfr_003_pose_matches_json(self):
        """NFR-003 DES-010: 各オブジェクトの位置・角度（x, y, angle_deg）が JSON の値どおり。"""
        result = self.load(SMALL_LAYOUT)
        for (_, pose), piece in zip(result, SMALL_LAYOUT["pieces"]):
            self.assertEqual(pose.x, piece["x"])
            self.assertEqual(pose.y, piece["y"])
            self.assertEqual(pose.angle_deg, piece["angle_deg"])

    def test_nfr_003_two_vertex_piece_raises_value_error(self):
        """NFR-003 DES-010: 頂点数が2のオブジェクトがあれば ValueError（事前条件: 頂点数は3以上）。"""
        two_vertices = dict(LAYOUT_STACKED, vertices=[[-25.0, 0.0], [25.0, 0.0]])
        cases = {
            "stacked": {"pieces": [two_vertices, LAYOUT_DROPPED]},
            "dropped": {"pieces": [LAYOUT_STACKED, two_vertices]},
        }
        layout = load_layout_module()
        for name, data in cases.items():
            with self.subTest(position=name):
                path = self.write_json(data, f"{name}.json")
                with self.assertRaises(ValueError):
                    layout.load_layout(path)

    def test_nfr_003_json_without_pieces_raises_value_error(self):
        """NFR-003 DES-010: pieces のない JSON は形式が違うので ValueError。"""
        layout = load_layout_module()
        path = self.write_json({"objects": SMALL_LAYOUT["pieces"]})
        with self.assertRaises(ValueError):
            layout.load_layout(path)


# ---- T-044 のテスト用の補助 ----

# NFR-003-1 の (1)〜(5) のテスト用の配置ファイル（tests/data/layouts/、DES-010）
LAYOUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "layouts")
LAYOUT_FILES = {
    "(1)": "01_single.json",  # 土台の上に何もない状態で1個を落とす
    "(2)": "02_stack_10.json",  # 10個を積んだ状態で、その上に1個を落とす
    "(3)": "03_stack_30_vertices_300.json",  # 頂点数300の30個を積んだ状態で、その上に1個を落とす
    "(4)": "04_tall_rectangle.json",  # 長さが幅の10倍以上の長方形を縦向きで落とす
    "(5)": "05_l_u_interlock.json",  # L字形・U字形を凹みにはまり合うように落とす
}


class TestLayoutFiles(unittest.TestCase):
    """NFR-003-1 の (1)〜(5) の配置ファイルが load_layout で読めること（T-044、DES-010）。"""

    def load(self, case):
        return load_layout_module().load_layout(os.path.join(LAYOUTS_DIR, LAYOUT_FILES[case]))

    def test_nfr_003_all_five_layout_files_can_be_loaded(self):
        """NFR-003 DES-010: 5つの配置ファイルすべてが load_layout で読め、(PieceShape, Pose) のリストが返る。"""
        pose_type = load_world().Pose
        for case in LAYOUT_FILES:
            with self.subTest(layout=case):
                result = self.load(case)
                self.assertIsInstance(result, list)
                self.assertGreaterEqual(len(result), 1)
                for shape, pose in result:
                    self.assertIsInstance(shape, PieceShape)
                    self.assertIsInstance(pose, pose_type)

    def test_nfr_003_layout_piece_counts_match_nfr_003_1(self):
        """NFR-003-1: 積まれたオブジェクト＋落とす1個の数が (1)1、(2)11、(3)31、(4)1、(5)2 個。"""
        expected = {"(1)": 1, "(2)": 11, "(3)": 31, "(4)": 1, "(5)": 2}
        for case, count in expected.items():
            with self.subTest(layout=case):
                self.assertEqual(len(self.load(case)), count)

    def test_nfr_003_layout_3_all_pieces_have_300_vertices(self):
        """NFR-003-1 (3): 全オブジェクトの頂点数が300（NFR-002-1、AC-005-11 の上限）。"""
        for shape, _ in self.load("(3)"):
            self.assertEqual(len(shape.vertices), 300)

    def test_nfr_003_layout_4_rectangle_is_vertical_and_long(self):
        """NFR-003-1 (4): 落とすオブジェクトは長方形で、長辺が上下方向、長さが幅の10倍以上。"""
        result = self.load("(4)")
        shape, pose = result[-1]
        vertices = np.asarray(shape.vertices)
        self.assertEqual(len(vertices), 4)
        self.assertEqual(pose.angle_deg, 0.0)
        width = vertices[:, 0].max() - vertices[:, 0].min()
        height = vertices[:, 1].max() - vertices[:, 1].min()
        self.assertGreaterEqual(height, 10 * width)
        self.assertAlmostEqual(shape.area, width * height)  # 外接長方形と同じ面積 → 長方形

    def test_nfr_003_layout_pieces_have_centroid_at_origin(self):
        """NFR-003 DES-010: 各オブジェクトの頂点は重心（面としての重心、D-12）が原点（誤差 0.001px）。"""
        for case in LAYOUT_FILES:
            for index, (shape, _) in enumerate(self.load(case)):
                with self.subTest(layout=case, piece=index):
                    v = np.asarray(shape.vertices)
                    x, y = v[:, 0], v[:, 1]
                    x1, y1 = np.roll(x, -1), np.roll(y, -1)
                    cross = x * y1 - x1 * y
                    area6 = 3.0 * cross.sum()
                    self.assertAlmostEqual(((x + x1) * cross).sum() / area6, 0.0, delta=1e-3)
                    self.assertAlmostEqual(((y + y1) * cross).sum() / area6, 0.0, delta=1e-3)


# ---- T-045 のテスト用の補助 ----

NFR_003_LIMIT = 10.0  # 落下操作から判定確定までの上限（秒、シミュレーション時間。NFR-003-1）
STACK_SETTLE_WAIT_MAX = 10.0  # 積まれた状態を作るとき、積まれた物体が静止するまで待つ上限（秒）
SETTLE_ANGULAR_LIMIT_DEG = 1.0  # 角速度の閾値（度/秒、AC-008-2）


class TestJudgementTimeNfr003(unittest.TestCase):
    """T-045: 判定確定までの時間（シミュレーション時間）（NFR-003-1、AC-007-7、DES-009, DES-010）。

    design.md 5章のゲームの流れに合わせて、次の手順で調べる。
      1. 配置ファイルの積まれた物体（最後の要素以外）を add_piece し、静止するまで step(1/60) で進める
      2. freeze（判定確定、AC-007-6）→ resume（次のターンの落下操作、AC-007-6）
      3. 最後の1個を add_piece し（落下操作）、step(1/60) を繰り返す
    時間は 3 の add_piece から数える。床に触れた場合（has_floor_contact が True）は、静止の判定より先に
    崩壊の判定になる（AC-008-8）ため失敗にせず、その配置をスキップとして報告する。
    積まれた物体がない配置（(1)・(4)）は 1・2 を行わない（1ターン目は resume しない、5章 AIMING → SIMULATING）。
    """

    def setUp(self):
        self.world_mod = load_world()

    def build_stacked_world(self, case):
        """配置ファイルの積まれた状態を作り、(world, 落とす形状, 落とす位置・角度) を返す。"""
        layout = load_layout_module().load_layout(os.path.join(LAYOUTS_DIR, LAYOUT_FILES[case]))
        world = self.world_mod.PhysicsWorld(self.world_mod.PhysicsConfig())
        stacked, (shape, pose) = layout[:-1], layout[-1]
        for stacked_shape, stacked_pose in stacked:
            world.add_piece(stacked_shape, stacked_pose)
        if stacked:
            for _ in range(steps_for(STACK_SETTLE_WAIT_MAX)):
                world.step(SETTLE_DT)
                self.assertFalse(
                    world.has_floor_contact(), f"{case}: 積まれた状態を作る途中で床に触れた（配置ファイルの不備）"
                )
                if world.is_settled():
                    break
            else:
                self.fail(f"{case}: 積まれた状態が {STACK_SETTLE_WAIT_MAX} 秒以内に静止しない（配置ファイルの不備）")
            world.freeze()  # 判定確定（AC-007-6）
            world.resume()  # 次のターンの落下操作（AC-007-6）
        return world, shape, pose

    def test_nfr_003_settles_within_10_seconds_for_all_layouts(self):
        """NFR-003-1 AC-007-7: 5種類の配置それぞれで、最後の1個を add_piece してから step(1/60) を繰り返すと、
        床に触れなければ10秒（シミュレーション時間）以内に is_settled() が True になる。
        静止と判定された時点で、全オブジェクトの角速度が 1度/秒 以下（AC-008-2）。"""
        for case in LAYOUT_FILES:
            with self.subTest(layout=case):
                world, shape, pose = self.build_stacked_world(case)
                world.add_piece(shape, pose)  # 落下操作（AC-006-4）。ここから時間を数える
                settled_at = None
                for i in range(steps_for(NFR_003_LIMIT)):
                    world.step(SETTLE_DT)
                    if world.has_floor_contact():
                        self.skipTest(
                            f"{case}: 落下から {(i + 1) * SETTLE_DT:.3f} 秒で床に触れた（崩壊、AC-008-8）"
                        )
                    if world.is_settled():
                        settled_at = (i + 1) * SETTLE_DT
                        break
                self.assertIsNotNone(
                    settled_at, f"{case}: 落下から {NFR_003_LIMIT} 秒以内に is_settled が True にならない"
                )
                angular = [p["angular_speed_deg"] for p in inspect_physics_internals(world)["pieces"]]
                self.assertLessEqual(
                    max(angular),
                    SETTLE_ANGULAR_LIMIT_DEG,
                    f"{case}: 静止と判定された時点（{settled_at:.3f} 秒）で角速度が 1度/秒 を超える物体がある",
                )


# ---- T-106 のテスト用の補助 ----

SOLVER_ITERATIONS = 50  # 物理演算の繰り返し回数（DES-009、CR-004 の B）
CONTACT_KEEP_PER_SECOND = 0.2  # 接触中の減衰で、1秒あたりに残す速度の割合（DES-009、CR-004 の D）
DAMP_FALL_SECONDS = 0.5  # 減衰を確かめるため、接触したまま落下させる時間（秒）
DAMP_TOL = 0.05  # 落下距離の許容誤差（相対。AC-007-1 の自由落下のテストと同じ 5%）
CONTACT_OVERLAP_PX = 0.5  # 接触した状態で放すため、相手の形状に重ねておく量（px）
DAMP_SIDE = 20.0  # 減衰を確かめる正方形の一辺（px）。土台の側面（高さ 150px）に接したまま 0.5 秒落ちられる大きさ
DAMP_HALF = DAMP_SIDE / 2


def damped_fall_distance(gravity, keep_per_second, t):
    """静止から放し、速度に毎秒 keep_per_second を残す減衰を受けながら t 秒落ちたときの落下距離。

    dv/dt = g − k v（k = −ln(keep_per_second)）を解いた y = (g/k) t − (g/k²)(1 − e^(−k t))。
    step_dt 刻みで「CONTACT_DAMPING ** step_dt」を掛ける実装（DES-009）は、刻みが小さい（1/120 秒）ので
    この式との差が 1% ほどになる。減衰がなければ ½ g t²（0.5 秒で 112.5px。この式では 87.4px）。
    """
    k = -math.log(keep_per_second)
    return (gravity / k) * t - (gravity / k ** 2) * (1.0 - math.exp(-k * t))


# 10個続けて積むテストの値（CR-004 の T-105 の検証と同じ流れ・物体）
STACK_COUNT = 10  # 落とす個数
STACK_SIDE = 60.0  # 正方形の一辺（px）
STACK_RECT_W, STACK_RECT_H = 120.0, 40.0  # 長方形の幅・高さ（px）
STACK_CENTER_X = 640.0  # 土台の中央の x（base_rect の x + 幅 / 2）
STACK_AIM_JITTER_PX = 10.0  # 落とす位置のずれ（プレイヤーの狙いのずれ。±px）
STACK_DROP_GAP_PX = 150.0  # 積まれた物体の最上部と落とす物体の下端の余白（px。M4 の MIN_GAP、AC-006-9）
STACK_SHIFT_MAX_PX = 30.0  # 各オブジェクトの重心の横のずれの上限（px）
STACK_SETTLE_LIMIT = 10.0  # 落としてから is_settled が True になるまでの上限（秒、NFR-003-1 と同じ）
STACK_SEEDS = (0, 1, 2, 3, 4)  # 落とす位置のずれの乱数の種（固定。T-105 と同じ 0〜4）


class TestSolverAndMaterial(unittest.TestCase):
    """T-106 (1)(2): 摩擦は変えず、繰り返し回数を 50 にする（DES-009、CR-004 の A は採用しない・B）。

    全オブジェクトと土台の摩擦が 0.7 であることは T-034 (5) のテスト（そのまま残す）で確かめる。
    ここでは床を含む全ての静的な形状と、繰り返し回数を確かめる。
    """

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)

    # (1) AC-007-5
    def test_req_007_floor_and_base_have_friction_0_7_and_elasticity_0_1(self):
        """REQ-007 AC-007-5（CR-004）: 床・土台の全形状の摩擦係数が 0.7、反発係数が 0.1 のまま
        （各形状に設定する値。実際に効く摩擦 0.49 にするため √0.7 などに変えていない）。"""
        static_shapes = inspect_physics_internals(self.world)["static_shapes"]
        # 床（上面 y = floor_y）と土台（上面 y = base_rect の y）の両方がある
        tops = sorted(round(s["bbox"][1]) for s in static_shapes)
        self.assertIn(round(self.config.floor_y), tops)
        self.assertIn(round(self.config.base_rect[1]), tops)
        for k, shape in enumerate(static_shapes):
            friction, elasticity = shape["material"]
            with self.subTest(shape=k, bbox=shape["bbox"]):
                self.assertAlmostEqual(friction, 0.7, delta=MATERIAL_TOL)
                self.assertAlmostEqual(elasticity, 0.1, delta=MATERIAL_TOL)

    # (2) DES-009、CR-004 の B
    def test_req_007_solver_iterations_is_50(self):
        """REQ-007 AC-007-7（DES-009、CR-004 の B）: 物理演算の繰り返し回数（Space.iterations）が 50。"""
        self.assertEqual(inspect_physics_internals(self.world)["iterations"], SOLVER_ITERATIONS)

    def test_req_007_solver_iterations_is_50_after_clear(self):
        """REQ-007 AC-007-7（DES-009）: オブジェクトを加えて動かし、clear した後も繰り返し回数が 50。"""
        self.world.add_piece(make_square_shape(), self.world_mod.Pose(640.0, 400.0, 0.0))
        self.world.step(1.0)
        self.world.clear()
        self.assertEqual(inspect_physics_internals(self.world)["iterations"], SOLVER_ITERATIONS)


class TestContactDamping(unittest.TestCase):
    """T-106 (3): 接触中の減衰（DES-009、REQ-007 AC-007-1, AC-007-7、CR-004 の D）。

    土台・床・他のオブジェクトと接触点のあるオブジェクトだけ、速度に毎秒 0.2 を残す減衰をかける。
    摩擦の影響を受けないよう、鉛直な面（土台・床の側面、または一緒に落ちる正方形の面）に
    接したまま落ちる正方形で調べる。接している面を押す力がないので摩擦は働かず、
    落下距離の違いは減衰だけで決まる。
    減衰しなければ落下距離は ½gt²（0.5 秒で約 112px）、減衰すれば約 87px になる。
    """

    def setUp(self):
        self.world_mod = load_world()
        self.config = self.world_mod.PhysicsConfig()
        self.world = self.world_mod.PhysicsWorld(self.config)
        self.free = 0.5 * self.config.gravity * DAMP_FALL_SECONDS ** 2
        self.damped = damped_fall_distance(
            self.config.gravity, CONTACT_KEEP_PER_SECOND, DAMP_FALL_SECONDS
        )

    def add_square(self, x, y):
        """一辺 DAMP_SIDE の正方形を重心 (x, y)・角度 0 で add_piece し、ID を返す。"""
        return self.world.add_piece(
            make_polygon_shape(rect_vertices(DAMP_SIDE, DAMP_SIDE)), self.world_mod.Pose(x, y, 0.0)
        )

    def fall_distances(self, piece_ids):
        """DAMP_FALL_SECONDS 進め、各オブジェクトの落下距離（y の増分）を返す。"""
        start = self.world.poses()
        self.world.step(DAMP_FALL_SECONDS)
        end = self.world.poses()
        return {i: end[i].y - start[i].y for i in piece_ids}

    def assert_damped(self, fallen, label):
        self.assertAlmostEqual(
            fallen, self.damped, delta=self.damped * DAMP_TOL,
            msg=f"{label}: 落下距離 {fallen:.2f}px（減衰ありの予測 {self.damped:.2f}px、なし {self.free:.2f}px）",
        )

    def assert_not_damped(self, fallen, label):
        self.assertAlmostEqual(
            fallen, self.free, delta=self.free * DAMP_TOL,
            msg=f"{label}: 落下距離 {fallen:.2f}px（減衰なしの予測 {self.free:.2f}px）",
        )

    def add_pair_in_air(self, x, bottom_y):
        """空中に、上下に接した2つの正方形を置き、(下の ID, 上の ID) を返す。"""
        bottom = self.add_square(x, bottom_y)
        top = self.add_square(x, bottom_y - DAMP_SIDE + CONTACT_OVERLAP_PX)
        return bottom, top

    def add_square_touching_base_side(self):
        """土台の左の側面に右の面を接した正方形を、上端が土台の上面の 2px 下になるように置く。
        減衰しなくても 0.5 秒（約 111px）の間は床（上面 y 700）に届かず、側面に接したまま落ちる。"""
        top_y = BASE_TOP_Y + 2.0
        self.assertLess(top_y + DAMP_SIDE + self.free, FLOOR_Y)
        return self.add_square(BASE_LEFT_X - DAMP_HALF + CONTACT_OVERLAP_PX, top_y + DAMP_HALF)

    def add_square_touching_floor_side(self):
        """床の右端の側面に左の面を接した正方形を、床の上面より下に置く。
        床の右端の x は実装の定数なので、内部の静的な形状から読み出す（inspect_physics_internals）。"""
        floors = [
            s for s in inspect_physics_internals(self.world)["static_shapes"]
            if abs(s["bbox"][1] - self.config.floor_y) <= POSITION_MATCH_TOL
        ]
        self.assertEqual(len(floors), 1, "床の衝突形状が1つではない")
        floor_right = floors[0]["bbox"][2]
        floor_bottom = floors[0]["bbox"][3]
        # 0.5 秒の落下（100px 前後）の間、床の側面から外れない深さに置く
        self.assertGreater(floor_bottom - self.config.floor_y, 2.0 + DAMP_SIDE + 2 * self.free)
        return self.add_square(
            floor_right + DAMP_HALF - CONTACT_OVERLAP_PX, self.config.floor_y + 2.0 + DAMP_HALF
        )

    # (3) AC-007-7: 他のオブジェクト・土台・床に接触しているオブジェクトは減衰する
    def test_req_007_pieces_touching_each_other_in_air_are_damped(self):
        """REQ-007 AC-007-7（CR-004 の D）: 空中で互いに接した2つの正方形は、他のオブジェクトと
        接触しているので減衰し、0.5 秒の落下距離が減衰ありの予測（1秒あたり 0.2 を残す）と一致する。"""
        bottom, top = self.add_pair_in_air(200.0, FREE_FALL_START_Y)
        fallen = self.fall_distances([bottom, top])
        self.assert_damped(fallen[bottom], "下の正方形")
        self.assert_damped(fallen[top], "上の正方形")

    def test_req_007_piece_touching_base_side_is_damped(self):
        """REQ-007 AC-007-7（CR-004 の D）: 土台の側面に接したまま落ちる正方形は減衰し、
        0.5 秒の落下距離が減衰ありの予測と一致する。"""
        piece = self.add_square_touching_base_side()
        self.assert_damped(self.fall_distances([piece])[piece], "土台の側面に接した正方形")

    def test_req_007_piece_touching_floor_side_is_damped(self):
        """REQ-007 AC-007-7（CR-004 の D）: 床の側面に接したまま落ちる正方形は減衰し、
        0.5 秒の落下距離が減衰ありの予測と一致する。"""
        piece = self.add_square_touching_floor_side()
        self.assert_damped(self.fall_distances([piece])[piece], "床の側面に接した正方形")

    # (3) AC-007-1: 空中を落ちているオブジェクトは減衰しない
    def test_req_007_free_falling_piece_is_not_damped_while_others_touch(self):
        """REQ-007 AC-007-1, AC-007-7（CR-004 の D）: 他に接触して減衰しているオブジェクトがあっても、
        何にも触れずに空中を落ちる正方形は減衰せず、落下距離が ½×900×t²（誤差5%以内）。
        減衰は世界全体ではなく、接触しているオブジェクトごとにかかる。"""
        free = self.add_square(640.0, FREE_FALL_START_Y)
        bottom, top = self.add_pair_in_air(200.0, FREE_FALL_START_Y)
        side = self.add_square_touching_base_side()
        fallen = self.fall_distances([free, bottom, top, side])
        self.assert_not_damped(fallen[free], "空中の正方形")
        self.assert_damped(fallen[bottom], "空中で接した下の正方形")
        self.assert_damped(fallen[top], "空中で接した上の正方形")
        self.assert_damped(fallen[side], "土台の側面に接した正方形")

    def test_req_007_free_fall_speed_is_g_t(self):
        """REQ-007 AC-007-1（CR-004 の D）: 何にも触れずに 0.5 秒落ちた正方形の速さは 900×t（誤差5%以内）。
        接触中の減衰が空中の落下にかかっていない。"""
        self.add_square(640.0, FREE_FALL_START_Y)
        self.world.step(DAMP_FALL_SECONDS)
        speed = inspect_physics_internals(self.world)["pieces"][0]["speed"]
        expected = self.config.gravity * DAMP_FALL_SECONDS
        self.assertAlmostEqual(speed, expected, delta=expected * DAMP_TOL)


def stack_vertices(kind, index):
    """10個続けて積むテストで index 番目（0から）に落とす物体の頂点列（重心が原点）。"""
    square = rect_vertices(STACK_SIDE, STACK_SIDE)
    rect = rect_vertices(STACK_RECT_W, STACK_RECT_H)
    if kind == "square":
        return square
    if kind == "rect":
        return rect
    return square if index % 2 == 0 else rect  # "alternate": 正方形から交互


class TestStackingTenPieces(unittest.TestCase):
    """T-106 (4): 土台の中央に10個続けて落としても、横に広がらず、毎回10秒以内に静止する
    （REQ-007 AC-007-5, AC-007-7、NFR-003、CR-004 の B・D）。

    design.md 5章のゲームの流れに合わせて、次を10回繰り返す（CR-004 の T-105 と同じ流れ）。
      1. 2個目からは resume（次のターンの落下操作、AC-007-6）
      2. 落とす物体の下端と tower_top_y() の余白が 150px になる高さ、x は土台の中央 ±10px、角度0度で add_piece
      3. step(1/60) を繰り返し、床に触れず（has_floor_contact が False）、10秒以内に is_settled が True になる
      4. 静止した時点で、全オブジェクトの重心の x が土台の中央から 30px 以内
      5. freeze（判定確定、AC-007-6）
    落とす位置のずれは random.Random(種) で作り、種を固定して再現できるようにする。
    """

    def setUp(self):
        self.world_mod = load_world()

    def check_stack(self, kind, seed):
        rng = random.Random(seed)
        world = self.world_mod.PhysicsWorld(self.world_mod.PhysicsConfig())
        for index in range(STACK_COUNT):
            turn = f"種 {seed}、{index + 1} 個目"
            vertices = stack_vertices(kind, index)
            half_h = (max(v[1] for v in vertices) - min(v[1] for v in vertices)) / 2
            if index > 0:
                world.resume()  # 次のターンの落下操作（AC-007-6）
            x = STACK_CENTER_X + rng.uniform(-STACK_AIM_JITTER_PX, STACK_AIM_JITTER_PX)
            y = world.tower_top_y() - STACK_DROP_GAP_PX - half_h
            world.add_piece(make_polygon_shape(vertices), self.world_mod.Pose(x, y, 0.0))

            settled_at = None
            for i in range(steps_for(STACK_SETTLE_LIMIT)):
                world.step(SETTLE_DT)
                self.assertFalse(
                    world.has_floor_contact(),
                    f"{turn}: 落としてから {(i + 1) * SETTLE_DT:.2f} 秒で床に触れた（崩壊）",
                )
                if world.is_settled():
                    settled_at = (i + 1) * SETTLE_DT
                    break
            self.assertIsNotNone(
                settled_at, f"{turn}: 落としてから {STACK_SETTLE_LIMIT} 秒以内に is_settled が True にならない"
            )
            shifts = [abs(p.x - STACK_CENTER_X) for p in world.poses().values()]
            self.assertLessEqual(
                max(shifts), STACK_SHIFT_MAX_PX,
                f"{turn}: 静止した時点（{settled_at:.2f} 秒）で重心の横のずれが {max(shifts):.1f}px",
            )
            world.freeze()  # 判定確定（AC-007-6）

    def check_all_seeds(self, kind):
        for seed in STACK_SEEDS:
            with self.subTest(seed=seed):
                self.check_stack(kind, seed)

    def test_req_007_ten_squares_stack_without_spreading(self):
        """REQ-007 AC-007-5, AC-007-7、NFR-003（CR-004）: 一辺60px の正方形を土台の中央（±10px）に10個続けて
        落とすと、床に触れず、各回10秒以内に静止し、各オブジェクトの重心の横のずれが 30px 以下。"""
        self.check_all_seeds("square")

    def test_req_007_ten_rectangles_stack_without_spreading(self):
        """REQ-007 AC-007-5, AC-007-7、NFR-003（CR-004）: 120×40px の長方形を土台の中央（±10px）に10個続けて
        落とすと、床に触れず、各回10秒以内に静止し、各オブジェクトの重心の横のずれが 30px 以下。"""
        self.check_all_seeds("rect")

    def test_req_007_ten_alternating_pieces_stack_without_spreading(self):
        """REQ-007 AC-007-5, AC-007-7、NFR-003（CR-004）: 正方形と長方形を交互に（正方形から）土台の中央（±10px）に
        10個続けて落とすと、床に触れず、各回10秒以内に静止し、各オブジェクトの重心の横のずれが 30px 以下。"""
        self.check_all_seeds("alternate")


if __name__ == "__main__":
    unittest.main()
