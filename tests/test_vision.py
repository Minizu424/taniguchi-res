"""M1 vision のテスト。"""

import dataclasses
import importlib
import os
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(REPO_ROOT, "models", "yolov8n-seg.onnx")


class TestYoloModelFile(unittest.TestCase):
    """T-002: YOLOv8n-seg の ONNX ファイルの配置（REQ-003 備考, AC-003-5 / DES-003）。"""

    def test_req_003_model_file_exists(self):
        """REQ-003: models/yolov8n-seg.onnx がリポジトリにある。"""
        self.assertTrue(os.path.isfile(MODEL_PATH), f"モデルファイルがない: {MODEL_PATH}")

    def test_req_003_model_loads_with_cv2_dnn(self):
        """REQ-003 (AC-003-5): cv2.dnn.readNetFromONNX で読み込める。"""
        import cv2

        net = cv2.dnn.readNetFromONNX(MODEL_PATH)
        self.assertFalse(net.empty())


EXTRACTION_DIR = os.path.join(REPO_ROOT, "data", "test_images", "extraction")
IN_NAMES = [f"in_{i:02d}.jpg" for i in range(1, 11)]
OUT_NAMES = [f"out_{i:02d}.jpg" for i in range(1, 11)]


class TestExtractionImages(unittest.TestCase):
    """T-003: 物体抽出のテスト画像20枚（REQ-003 AC-003-2, AC-003-7 / DES-003 7章）。

    クラス内外の中身と背景色（2色以上）は自動では確かめられないため、
    レビュー者が手動で確認する（T-003 の確認方法）。
    """

    def test_req_003_ac_003_7_exactly_20_images(self):
        """REQ-003 (AC-003-2, AC-003-7): 画像はちょうど20枚。"""
        names = [n for n in os.listdir(EXTRACTION_DIR) if not n.startswith(".")]
        self.assertEqual(len(names), 20, sorted(names))

    def test_req_003_ac_003_7_names_show_in_and_out_of_class(self):
        """REQ-003 (AC-003-7): クラス内10枚が in_01〜in_10、クラス外10枚が out_01〜out_10。"""
        names = {n for n in os.listdir(EXTRACTION_DIR) if not n.startswith(".")}
        self.assertEqual(names, set(IN_NAMES + OUT_NAMES))

    def test_req_003_ac_003_7_images_are_readable(self):
        """REQ-003 (AC-003-2): 20枚すべてを cv2.imread で読み込める。"""
        import cv2

        for name in IN_NAMES + OUT_NAMES:
            with self.subTest(name=name):
                image = cv2.imread(os.path.join(EXTRACTION_DIR, name))
                self.assertIsNotNone(image, f"読み込めない: {name}")


def load_extraction():
    """src.vision.extraction を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.vision.extraction")


def make_candidate_fields(source="yolo", score=0.87):
    """3.3 の Candidate のフィールドに合う値を作る（10×8 画像の中の 4×3 の物体）。"""
    import numpy as np

    mask = np.zeros((8, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 255
    contour = np.array([[3.0, 2.0], [6.0, 2.0], [6.0, 4.0], [3.0, 4.0]], dtype=np.float64)
    cutout = np.zeros((3, 4, 4), dtype=np.uint8)
    cutout[:, :, 3] = 255
    return {
        "mask": mask,
        "contour": contour,
        "cutout": cutout,
        "bbox": (3, 2, 4, 3),
        "source": source,
        "score": score,
    }


class TestCandidate(unittest.TestCase):
    """T-004: Candidate のデータ型（REQ-003 / DES-003、design.md 3.3）。"""

    def test_req_003_candidate_can_be_created_with_keywords(self):
        """REQ-003: Candidate を mask, contour, cutout, bbox, source, score のキーワード引数で作れる。"""
        import numpy as np

        extraction = load_extraction()
        fields = make_candidate_fields()
        candidate = extraction.Candidate(**fields)
        np.testing.assert_array_equal(candidate.mask, fields["mask"])
        np.testing.assert_array_equal(candidate.contour, fields["contour"])
        np.testing.assert_array_equal(candidate.cutout, fields["cutout"])
        self.assertEqual(candidate.bbox, (3, 2, 4, 3))
        self.assertEqual(candidate.source, "yolo")
        self.assertEqual(candidate.score, 0.87)

    def test_req_003_candidate_can_be_created_in_field_order(self):
        """REQ-003: Candidate を 3.3 のフィールドの順（mask, contour, cutout, bbox, source, score）で作れる。"""
        extraction = load_extraction()
        f = make_candidate_fields(source="classic", score=1.0)
        candidate = extraction.Candidate(
            f["mask"], f["contour"], f["cutout"], f["bbox"], f["source"], f["score"]
        )
        self.assertIs(candidate.mask, f["mask"])
        self.assertIs(candidate.contour, f["contour"])
        self.assertIs(candidate.cutout, f["cutout"])
        self.assertEqual(candidate.bbox, (3, 2, 4, 3))
        self.assertEqual(candidate.source, "classic")
        self.assertEqual(candidate.score, 1.0)

    def test_req_003_candidate_is_a_dataclass_with_3_3_fields(self):
        """REQ-003: Candidate は dataclass で、フィールドは 3.3 のとおり。"""
        extraction = load_extraction()
        self.assertTrue(dataclasses.is_dataclass(extraction.Candidate))
        names = [f.name for f in dataclasses.fields(extraction.Candidate)]
        self.assertEqual(names, ["mask", "contour", "cutout", "bbox", "source", "score"])


FASTSAM_PARAM_NAMES = [
    "conf", "nms_iou", "min_area_ratio", "max_area_ratio",
    "hand_inside_ratio", "contain_ratio", "edge_band", "max_candidates",
]


def make_fastsam_params(extraction, **overrides):
    """design.md 3.4 の FASTSAM_PARAMS と同じ値の FastSamParams（TBD-45）。overrides で一部を変える。"""
    values = {
        "conf": 0.4, "nms_iou": 0.7, "min_area_ratio": 0.005, "max_area_ratio": 0.5,
        "hand_inside_ratio": 0.6, "contain_ratio": 0.8, "edge_band": 0.15, "max_candidates": 8,
    }
    values.update(overrides)
    return extraction.FastSamParams(**values)


class TestFastSamTypes(unittest.TestCase):
    """T-112: FastSamParams と、Candidate・ExtractionResult の "fastsam"（REQ-003 / design.md 3.3、CR-003）。"""

    def test_req_003_ac_003_9_fastsam_params_is_a_dataclass_with_3_3_fields(self):
        """REQ-003 (AC-003-9): FastSamParams は dataclass で、フィールドは 3.3 のとおり。"""
        extraction = load_extraction()
        self.assertTrue(dataclasses.is_dataclass(extraction.FastSamParams))
        names = [f.name for f in dataclasses.fields(extraction.FastSamParams)]
        self.assertEqual(names, FASTSAM_PARAM_NAMES)

    def test_req_003_ac_003_9_fastsam_params_can_be_created_in_field_order(self):
        """REQ-003 (AC-003-9): FastSamParams を 3.3 のフィールドの順で作れる。"""
        extraction = load_extraction()
        params = extraction.FastSamParams(0.4, 0.7, 0.005, 0.5, 0.6, 0.8, 0.15, 8)
        self.assertEqual(
            [getattr(params, name) for name in FASTSAM_PARAM_NAMES],
            [0.4, 0.7, 0.005, 0.5, 0.6, 0.8, 0.15, 8],
        )

    def test_req_003_ac_003_9_fastsam_params_has_no_default_values(self):
        """REQ-003 (AC-003-9): FastSamParams は既定値を持たない（値は M4 の config が持つ。3.3）。"""
        extraction = load_extraction()
        for field in dataclasses.fields(extraction.FastSamParams):
            with self.subTest(field=field.name):
                self.assertIs(field.default, dataclasses.MISSING)
                self.assertIs(field.default_factory, dataclasses.MISSING)
        with self.assertRaises(TypeError):
            extraction.FastSamParams()

    def test_req_003_ac_003_5_candidate_source_allows_fastsam(self):
        """REQ-003 (AC-003-5): Candidate.source の型は "fastsam", "yolo", "classic" のいずれか（3.3）。"""
        import typing

        extraction = load_extraction()
        hints = typing.get_type_hints(extraction.Candidate)
        self.assertEqual(set(typing.get_args(hints["source"])), {"fastsam", "yolo", "classic"})
        candidate = extraction.Candidate(**make_candidate_fields(source="fastsam", score=0.9))
        self.assertEqual(candidate.source, "fastsam")

    def test_req_003_ac_003_5_extraction_result_method_allows_fastsam(self):
        """REQ-003 (AC-003-5, AC-003-6): ExtractionResult.method の型は "fastsam", "yolo", "classic", "none" のいずれか（3.3）。"""
        import typing

        extraction = load_extraction()
        hints = typing.get_type_hints(extraction.ExtractionResult)
        self.assertEqual(set(typing.get_args(hints["method"])), {"fastsam", "yolo", "classic", "none"})


class TestExtractionResult(unittest.TestCase):
    """T-004: ExtractionResult のデータ型（REQ-003 / DES-003、design.md 3.3）。"""

    def test_req_003_extraction_result_can_be_created_with_candidates_and_method(self):
        """REQ-003: ExtractionResult を candidates, method で作れる。"""
        extraction = load_extraction()
        candidate = extraction.Candidate(**make_candidate_fields())
        result = extraction.ExtractionResult(candidates=[candidate], method="yolo")
        self.assertEqual(len(result.candidates), 1)
        self.assertIs(result.candidates[0], candidate)
        self.assertEqual(result.method, "yolo")

    def test_req_003_extraction_result_can_be_created_in_field_order(self):
        """REQ-003: ExtractionResult を (candidates, method) の順で作れる。"""
        extraction = load_extraction()
        candidate = extraction.Candidate(**make_candidate_fields(source="classic", score=1.0))
        result = extraction.ExtractionResult([candidate], "classic")
        self.assertIs(result.candidates[0], candidate)
        self.assertEqual(result.method, "classic")

    def test_req_003_extraction_result_can_have_no_candidates(self):
        """REQ-003 (AC-003-3): 候補0個・method="none" の ExtractionResult を作れる。"""
        extraction = load_extraction()
        result = extraction.ExtractionResult(candidates=[], method="none")
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.method, "none")

    def test_req_003_extraction_result_is_a_dataclass_with_3_3_fields(self):
        """REQ-003: ExtractionResult は dataclass で、フィールドは 3.3 のとおり。"""
        extraction = load_extraction()
        self.assertTrue(dataclasses.is_dataclass(extraction.ExtractionResult))
        names = [f.name for f in dataclasses.fields(extraction.ExtractionResult)]
        self.assertEqual(names, ["candidates", "method"])


def make_bgr_image(width, height):
    """幅 width・高さ height の BGR uint8 画像（中身はグラデーション）を作る。"""
    import numpy as np

    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = (np.arange(width) % 256).astype(np.uint8)[np.newaxis, :]
    image[:, :, 1] = (np.arange(height) % 256).astype(np.uint8)[:, np.newaxis]
    image[:, :, 2] = 128
    return image


class TestNormalizeCapture(unittest.TestCase):
    """T-006: 撮影画像の正規化 normalize_capture（REQ-003, REQ-005 / DES-002、9章 D-05）。"""

    # (幅, 高さ): 横長・縦長・正方形
    SIZES = [(640, 480), (480, 640), (2000, 2000)]

    def test_req_005_long_side_becomes_1280(self):
        """REQ-005 (AC-005-4 の前提): 横長・縦長・正方形の画像で、出力の長辺が 1280。"""
        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                self.assertEqual(max(out.shape[0], out.shape[1]), 1280)

    def test_req_005_aspect_ratio_is_kept_within_1px(self):
        """REQ-005: 縦横比が保たれる（短辺が期待値から1px以内）。長辺の向きも変わらない。"""
        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                out_h, out_w = out.shape[:2]
                scale = 1280 / max(width, height)
                self.assertLessEqual(abs(out_w - width * scale), 1.0)
                self.assertLessEqual(abs(out_h - height * scale), 1.0)

    def test_req_003_output_is_bgr_uint8_hw3(self):
        """REQ-003: 出力は BGR の uint8 (H, W, 3)。"""
        import numpy as np

        extraction = load_extraction()
        for width, height in self.SIZES:
            with self.subTest(size=(width, height)):
                out = extraction.normalize_capture(make_bgr_image(width, height))
                self.assertIsInstance(out, np.ndarray)
                self.assertEqual(out.dtype, np.uint8)
                self.assertEqual(out.ndim, 3)
                self.assertEqual(out.shape[2], 3)

    def test_req_003_channel_order_is_kept(self):
        """REQ-003: チャンネルの並び（BGR）を入れ替えない。単色画像は同じ色のまま。"""
        import numpy as np

        extraction = load_extraction()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:, :] = (200, 100, 30)  # B, G, R
        out = extraction.normalize_capture(image)
        np.testing.assert_array_equal(out[out.shape[0] // 2, out.shape[1] // 2], [200, 100, 30])

    def test_req_003_long_side_argument_is_used(self):
        """REQ-003 (DES-002): long_side を指定すると、その長さが長辺になる。"""
        extraction = load_extraction()
        out = extraction.normalize_capture(make_bgr_image(640, 480), long_side=320)
        self.assertEqual(out.shape[:2], (240, 320))

    def test_req_003_2d_image_raises_value_error(self):
        """REQ-003 (DES-002): 2次元（グレースケール）の入力は ValueError。"""
        import numpy as np

        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.normalize_capture(np.zeros((480, 640), dtype=np.uint8))

    def test_req_003_float_image_raises_value_error(self):
        """REQ-003 (DES-002): float の入力は ValueError。"""
        import numpy as np

        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.normalize_capture(np.zeros((480, 640, 3), dtype=np.float32))


class TestMakeCutout(unittest.TestCase):
    """T-008: 切り抜き画像の作成 make_cutout（REQ-003 AC-003-1, REQ-004 AC-004-1 / DES-004）。"""

    COLOR = (40, 120, 220)  # B, G, R

    def make_image(self, height=60, width=80):
        """単色の BGR 画像を作る。"""
        import numpy as np

        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :] = self.COLOR
        return image

    def make_rect_mask(self, height=60, width=80, x=10, y=20, w=30, h=15):
        """(x, y) から幅 w・高さ h の長方形が 255 のマスクを作る。"""
        import numpy as np

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y:y + h, x:x + w] = 255
        return mask

    def test_req_003_bbox_matches_bounding_rect_of_mask(self):
        """REQ-003 (AC-003-1): bbox がマスクの外接長方形 (x, y, w, h) と一致する。"""
        extraction = load_extraction()
        _, bbox = extraction.make_cutout(self.make_image(), self.make_rect_mask())
        self.assertEqual(tuple(bbox), (10, 20, 30, 15))
        for value in bbox:
            self.assertIsInstance(value, int)

    def test_req_004_cutout_is_bgra_with_size_of_bbox(self):
        """REQ-004 (AC-004-1): 出力は BGRA の uint8 で、大きさが bbox の (h, w) と一致する。"""
        import numpy as np

        extraction = load_extraction()
        cutout, bbox = extraction.make_cutout(self.make_image(), self.make_rect_mask())
        self.assertEqual(cutout.dtype, np.uint8)
        self.assertEqual(cutout.shape, (bbox[3], bbox[2], 4))

    def test_req_003_cutout_keeps_bgr_colors_inside_mask(self):
        """REQ-003 (AC-003-1): マスク内の BGR は撮影画像の色のまま。"""
        import numpy as np

        extraction = load_extraction()
        cutout, _ = extraction.make_cutout(self.make_image(), self.make_rect_mask())
        self.assertTrue(np.all(cutout[:, :, :3] == self.COLOR))

    def test_req_003_alpha_is_255_inside_rect_mask(self):
        """REQ-003 (AC-003-1): 長方形のマスクでは、マスク内のアルファがすべて 255。"""
        import numpy as np

        extraction = load_extraction()
        cutout, _ = extraction.make_cutout(self.make_image(), self.make_rect_mask())
        self.assertTrue(np.all(cutout[:, :, 3] == 255))

    def test_req_003_alpha_is_0_outside_mask_and_255_inside(self):
        """REQ-003 (AC-003-1): L 字のマスクでは、bbox 内のマスク外のアルファが 0、マスク内が 255。"""
        import numpy as np

        extraction = load_extraction()
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[20:35, 10:40] = 255  # 横棒: x=10..39, y=20..34
        mask[35:50, 10:20] = 255  # 縦棒: x=10..19, y=35..49
        cutout, bbox = extraction.make_cutout(self.make_image(), mask)
        self.assertEqual(tuple(bbox), (10, 20, 30, 30))
        expected_alpha = mask[20:50, 10:40]
        np.testing.assert_array_equal(cutout[:, :, 3], expected_alpha)
        self.assertTrue(np.all(cutout[15:, 10:, 3] == 0))  # L 字の右下（マスク外）

    def test_req_003_size_mismatch_raises_value_error(self):
        """REQ-003 (DES-004): 画像とマスクの H, W が違えば ValueError。"""
        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.make_cutout(self.make_image(60, 80), self.make_rect_mask(60, 81))
        with self.assertRaises(ValueError):
            extraction.make_cutout(self.make_image(60, 80), self.make_rect_mask(61, 80))

    def test_req_003_empty_mask_raises_value_error(self):
        """REQ-003 (DES-004): マスクに 255 の画素がなければ ValueError。"""
        import numpy as np

        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.make_cutout(self.make_image(), np.zeros((60, 80), dtype=np.uint8))


class TestExtractorModelLoad(unittest.TestCase):
    """T-010: Extractor のモデル読み込みと ModelLoadError（REQ-003 AC-003-5 / DES-003、6章）。"""

    def test_req_003_missing_model_path_raises_model_load_error(self):
        """REQ-003 (AC-003-5, 6章): 存在しないパスを渡すと ModelLoadError。"""
        extraction = load_extraction()
        missing = os.path.join(REPO_ROOT, "models", "no_such_model.onnx")
        self.assertFalse(os.path.exists(missing))
        with self.assertRaises(extraction.ModelLoadError):
            extraction.Extractor(missing)

    def test_req_003_unreadable_model_file_raises_model_load_error(self):
        """REQ-003 (AC-003-5, 6章): ONNX として読めないファイルを渡すと ModelLoadError。"""
        import tempfile

        extraction = load_extraction()
        with tempfile.TemporaryDirectory() as tmp:
            broken = os.path.join(tmp, "broken.onnx")
            with open(broken, "wb") as f:
                f.write(b"this is not an onnx model")
            with self.assertRaises(extraction.ModelLoadError):
                extraction.Extractor(broken)

    def test_req_003_model_load_error_is_an_exception(self):
        """REQ-003 (6章): ModelLoadError は Exception の派生クラス（main() で捕まえられる）。"""
        extraction = load_extraction()
        self.assertTrue(issubclass(extraction.ModelLoadError, Exception))

    def test_req_003_extractor_can_be_created_with_yolov8n_seg_onnx(self):
        """REQ-003 (AC-003-5): models/yolov8n-seg.onnx を渡すと例外なく作れる。"""
        extraction = load_extraction()
        extractor = extraction.Extractor(MODEL_PATH)
        self.assertIsInstance(extractor, extraction.Extractor)

    def test_req_003_extractor_accepts_score_min_and_min_area_ratio(self):
        """REQ-003 (DES-003): score_min, min_area_ratio をキーワード引数で渡して作れる。"""
        extraction = load_extraction()
        extractor = extraction.Extractor(MODEL_PATH, score_min=0.6, min_area_ratio=0.02)
        self.assertIsInstance(extractor, extraction.Extractor)


# 従来手法のテスト用の合成画像（1280×960 = 1,228,800 px。1% は 12,288 px）。
# 円・三角形は YOLOv8n-seg に frisbee・kite として 0.5 以上で検出されることがあるため使わない。
# 下の図形は、複数の配色で YOLO の最大スコアが 0.11 未満であることを確認済み。
SYNTH_W, SYNTH_H = 1280, 960


def draw_l_shape(image, color):
    """L 字形（55,000 px、約 4.5%）。"""
    import cv2

    cv2.rectangle(image, (100, 100), (399, 199), color, -1)
    cv2.rectangle(image, (100, 200), (199, 449), color, -1)


def draw_u_shape(image, color):
    """U 字形（約 3.8%）。"""
    import cv2

    cv2.rectangle(image, (100, 600), (399, 679), color, -1)
    cv2.rectangle(image, (100, 500), (179, 599), color, -1)
    cv2.rectangle(image, (320, 500), (399, 599), color, -1)


def draw_bar(image, color):
    """細長い長方形（500×80 = 40,000 px、約 3.3%）。"""
    import cv2

    cv2.rectangle(image, (600, 450), (1099, 529), color, -1)


def draw_t_shape(image, color):
    """T 字形（約 2.7%）。"""
    import cv2

    cv2.rectangle(image, (600, 650), (899, 719), color, -1)
    cv2.rectangle(image, (715, 720), (784, 899), color, -1)


def make_scene(background, color, drawers):
    """単色の背景に図形を描いた BGR 画像を作る。"""
    import numpy as np

    image = np.zeros((SYNTH_H, SYNTH_W, 3), dtype=np.uint8)
    image[:, :] = background
    for draw in drawers:
        draw(image, color)
    return image


# (背景色, 図形の色, 図形)。背景色は白・濃い灰色の2色
SHAPE_SCENES = [
    ((255, 255, 255), (40, 40, 200), [draw_l_shape, draw_u_shape, draw_bar]),
    ((40, 40, 40), (0, 200, 255), [draw_l_shape, draw_t_shape]),
]


class TestClassicExtraction(unittest.TestCase):
    """T-012: 従来手法による抽出と「検出なし」（REQ-003 AC-003-6, AC-003-3 / DES-003 手順2・3）。"""

    def make_extractor(self):
        extraction = load_extraction()
        return extraction.Extractor(MODEL_PATH)

    def test_req_003_ac_003_6_method_is_classic_and_one_candidate_per_shape(self):
        """REQ-003 (AC-003-6): 単色の背景の図形は method="classic" で、図形の数と候補の数が一致する。"""
        extractor = self.make_extractor()
        for background, color, drawers in SHAPE_SCENES:
            with self.subTest(background=background):
                result = extractor.extract_candidates(make_scene(background, color, drawers))
                self.assertEqual(result.method, "classic")
                self.assertEqual(len(result.candidates), len(drawers))

    def test_req_003_ac_003_6_area_below_1_percent_is_not_a_candidate(self):
        """REQ-003 (AC-003-6): 画像の面積の1%未満の図形は候補にならず、1%以上の図形は候補になる。"""
        import cv2

        extractor = self.make_extractor()
        image = make_scene((180, 180, 255), (120, 40, 0), [])  # 背景: ピンク
        cv2.rectangle(image, (300, 300), (439, 439), (120, 40, 0), -1)  # 140×140 = 19,600 px（約 1.6%）
        cv2.rectangle(image, (900, 600), (969, 669), (120, 40, 0), -1)  # 70×70 = 4,900 px（約 0.4%）
        result = extractor.extract_candidates(image)
        self.assertEqual(result.method, "classic")
        self.assertEqual(len(result.candidates), 1)
        x, y, w, h = result.candidates[0].bbox
        self.assertLessEqual(abs(x - 300), 2)
        self.assertLessEqual(abs(y - 300), 2)
        self.assertLessEqual(abs(w - 140), 4)
        self.assertLessEqual(abs(h - 140), 4)

    def test_req_003_ac_003_6_only_small_shape_gives_none(self):
        """REQ-003 (AC-003-6, AC-003-3): 1%未満の図形しかなければ method="none" で候補0個。"""
        import cv2

        extractor = self.make_extractor()
        image = make_scene((255, 255, 255), (40, 40, 200), [])
        cv2.rectangle(image, (900, 600), (969, 669), (40, 40, 200), -1)  # 約 0.4%
        result = extractor.extract_candidates(image)
        self.assertEqual(result.method, "none")
        self.assertEqual(result.candidates, [])

    def test_req_003_ac_003_6_candidate_fields(self):
        """REQ-003 (AC-003-6): 各候補の contour が3点以上、mask が画像と同じ大きさ、score == 1.0、source == "classic"。"""
        extractor = self.make_extractor()
        for background, color, drawers in SHAPE_SCENES:
            with self.subTest(background=background):
                result = extractor.extract_candidates(make_scene(background, color, drawers))
                self.assertGreater(len(result.candidates), 0)
                for candidate in result.candidates:
                    self.assertEqual(candidate.contour.ndim, 2)
                    self.assertEqual(candidate.contour.shape[1], 2)
                    self.assertGreaterEqual(candidate.contour.shape[0], 3)
                    self.assertEqual(candidate.mask.shape, (SYNTH_H, SYNTH_W))
                    self.assertEqual(candidate.score, 1.0)
                    self.assertEqual(candidate.source, "classic")

    def test_req_003_ac_003_3_plain_image_gives_none(self):
        """REQ-003 (AC-003-3): 図形のない単色の画像では method="none" かつ候補が0個。"""
        extractor = self.make_extractor()
        for background in [(255, 255, 255), (40, 40, 40), (180, 180, 255)]:
            with self.subTest(background=background):
                result = extractor.extract_candidates(make_scene(background, (0, 0, 0), []))
                self.assertEqual(result.method, "none")
                self.assertEqual(result.candidates, [])



def read_normalized(name):
    """data/test_images/extraction/ の画像を読み、normalize_capture で正規化して返す（DES-003 の入力）。"""
    import cv2

    image = cv2.imread(os.path.join(EXTRACTION_DIR, name))
    if image is None:
        raise FileNotFoundError(name)
    return load_extraction().normalize_capture(image)


class TestYoloExtraction(unittest.TestCase):
    """T-014: YOLO による抽出と優先順位（REQ-003 AC-003-5, AC-003-1 / DES-003 手順1）。"""

    @classmethod
    def setUpClass(cls):
        extraction = load_extraction()
        cls.extractor = extraction.Extractor(MODEL_PATH)
        cls.results = {}

    def extract(self, name):
        """画像ごとの結果を1回だけ計算して使い回す。"""
        if name not in self.results:
            self.results[name] = self.extractor.extract_candidates(read_normalized(name))
        return self.results[name]

    def test_req_003_ac_003_1_in_class_images_return_result_without_exception(self):
        """REQ-003 (AC-003-1): クラス内の画像10枚で、例外なく ExtractionResult が返る。"""
        extraction = load_extraction()
        for name in IN_NAMES:
            with self.subTest(name=name):
                result = self.extract(name)
                self.assertIsInstance(result, extraction.ExtractionResult)
                self.assertIn(result.method, ("yolo", "classic", "none"))

    def test_req_003_ac_003_5_in_class_images_are_detected_by_yolo(self):
        """REQ-003 (AC-003-5): クラス内の画像のうち1枚以上で method == "yolo" になる（YOLO の経路が使われる）。"""
        methods = {name: self.extract(name).method for name in IN_NAMES}
        self.assertTrue(any(m == "yolo" for m in methods.values()), methods)

    def test_req_003_ac_003_5_yolo_result_has_only_yolo_candidates_with_score_0_5_or_more(self):
        """REQ-003 (AC-003-5): method == "yolo" なら、全候補が source == "yolo" かつ score >= 0.5 で、classic が混ざらない。"""
        for name in IN_NAMES:
            result = self.extract(name)
            if result.method != "yolo":
                continue
            with self.subTest(name=name):
                self.assertGreater(len(result.candidates), 0)
                for candidate in result.candidates:
                    self.assertEqual(candidate.source, "yolo")
                    self.assertNotEqual(candidate.source, "classic")
                    self.assertGreaterEqual(candidate.score, 0.5)

    def test_req_003_ac_003_5_candidate_contour_and_cutout(self):
        """REQ-003 (AC-003-5, AC-003-1): クラス内の画像の各候補の contour が3点以上、cutout が BGRA。"""
        import numpy as np

        for name in IN_NAMES:
            result = self.extract(name)
            with self.subTest(name=name):
                for candidate in result.candidates:
                    self.assertEqual(candidate.contour.ndim, 2)
                    self.assertEqual(candidate.contour.shape[1], 2)
                    self.assertGreaterEqual(candidate.contour.shape[0], 3)
                    self.assertEqual(candidate.cutout.ndim, 3)
                    self.assertEqual(candidate.cutout.shape[2], 4)
                    self.assertEqual(candidate.cutout.dtype, np.uint8)

    def test_req_003_ac_003_1_all_20_images_return_result_without_exception(self):
        """REQ-003 (AC-003-1, AC-003-5): 全20枚で例外が出ずに結果が返る。"""
        extraction = load_extraction()
        for name in IN_NAMES + OUT_NAMES:
            with self.subTest(name=name):
                result = self.extract(name)
                self.assertIsInstance(result, extraction.ExtractionResult)



class TestYoloInference(unittest.TestCase):
    """T-015: YOLO の推論（入力の前処理と検出結果の読み出し）（REQ-003 AC-003-5 / DES-003）。

    内部関数 Extractor._yolo_detect(image) が、信頼度 score_min 以上の検出の一覧
    （箱・信頼度・マスク係数）と、マスクのプロトタイプを返すことを確かめる。
    """

    @classmethod
    def setUpClass(cls):
        extraction = load_extraction()
        cls.extractor = extraction.Extractor(MODEL_PATH)
        cls.image = read_normalized("in_01.jpg")
        cls.detections, cls.protos = cls.extractor._yolo_detect(cls.image)

    def test_req_003_ac_003_5_in_class_image_gives_one_or_more_detections(self):
        """REQ-003 (AC-003-5): クラス内の画像1枚（in_01.jpg）で検出が1つ以上得られる。"""
        self.assertGreaterEqual(len(self.detections), 1)

    def test_req_003_ac_003_5_detection_scores_are_0_5_or_more(self):
        """REQ-003 (AC-003-5): 検出の信頼度はすべて 0.5 以上で 1.0 以下。"""
        self.assertGreater(len(self.detections), 0)
        for det in self.detections:
            self.assertGreaterEqual(det.score, 0.5)
            self.assertLessEqual(det.score, 1.0)

    def test_req_003_ac_003_5_detection_has_box_in_image_coordinates(self):
        """REQ-003 (AC-003-5): 箱 (x, y, w, h) は撮影画像の座標で、幅・高さが正で画像の中に収まる。"""
        height, width = self.image.shape[:2]
        self.assertGreater(len(self.detections), 0)
        for det in self.detections:
            x, y, w, h = det.box
            self.assertGreater(w, 0)
            self.assertGreater(h, 0)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, width)
            self.assertLessEqual(y + h, height)

    def test_req_003_ac_003_5_detection_has_32_mask_coefficients(self):
        """REQ-003 (AC-003-5): 各検出がマスク係数32個を持ち、プロトタイプは (32, 160, 160)。"""
        self.assertEqual(self.protos.shape, (32, 160, 160))
        self.assertGreater(len(self.detections), 0)
        for det in self.detections:
            self.assertEqual(det.coeffs.shape, (32,))

    def test_req_003_ac_003_5_score_min_is_used(self):
        """REQ-003 (AC-003-5): score_min を上げると、その値以上の検出だけになる（数は増えない）。"""
        extraction = load_extraction()
        strict = extraction.Extractor(MODEL_PATH, score_min=0.9)
        detections, _ = strict._yolo_detect(self.image)
        self.assertLessEqual(len(detections), len(self.detections))
        for det in detections:
            self.assertGreaterEqual(det.score, 0.9)


class TestYoloCandidates(unittest.TestCase):
    """T-016: YOLO のマスクの復元と Candidate の作成、抽出の順序（REQ-003 AC-003-5, AC-003-6, AC-003-3 / DES-003）。"""

    @classmethod
    def setUpClass(cls):
        extraction = load_extraction()
        cls.extraction = extraction
        cls.extractor = extraction.Extractor(MODEL_PATH)
        cls.image = read_normalized("in_01.jpg")
        cls.result = cls.extractor.extract_candidates(cls.image)

    def test_req_003_ac_003_5_in_class_image_gives_yolo_candidates(self):
        """REQ-003 (AC-003-5): クラス内の画像 in_01.jpg で method == "yolo"、候補が1つ以上。"""
        self.assertEqual(self.result.method, "yolo")
        self.assertGreaterEqual(len(self.result.candidates), 1)

    def test_req_003_ac_003_5_mask_is_restored_to_capture_size(self):
        """REQ-003 (AC-003-5): マスクは撮影画像と同じ大きさの uint8 で、値は 0 と 255 だけ、物体の画素がある。"""
        import numpy as np

        height, width = self.image.shape[:2]
        self.assertGreater(len(self.result.candidates), 0)
        for candidate in self.result.candidates:
            self.assertEqual(candidate.mask.shape, (height, width))
            self.assertEqual(candidate.mask.dtype, np.uint8)
            self.assertTrue(set(np.unique(candidate.mask).tolist()) <= {0, 255})
            self.assertGreater(np.count_nonzero(candidate.mask), 0)

    def test_req_003_ac_003_5_contour_is_one_outer_contour_of_mask(self):
        """REQ-003 (AC-003-5) / DES-003: contour は外側の輪郭1本で、マスクは輪郭1本を塗りつぶした領域と一致する。"""
        import cv2
        import numpy as np

        self.assertGreater(len(self.result.candidates), 0)
        for candidate in self.result.candidates:
            self.assertEqual(candidate.contour.ndim, 2)
            self.assertEqual(candidate.contour.shape[1], 2)
            self.assertGreaterEqual(candidate.contour.shape[0], 3)
            contours, _ = cv2.findContours(candidate.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            self.assertEqual(len(contours), 1)
            filled = np.zeros_like(candidate.mask)
            cv2.drawContours(filled, [candidate.contour.round().astype(np.int32).reshape(-1, 1, 2)], -1, 255,
                             thickness=cv2.FILLED)
            self.assertTrue(np.array_equal(filled, candidate.mask))

    def test_req_003_ac_003_5_cutout_and_bbox_are_made_by_make_cutout(self):
        """REQ-003 (AC-003-5) / DES-004: cutout と bbox は make_cutout(撮影画像, mask) の結果と一致する。"""
        import numpy as np

        self.assertGreater(len(self.result.candidates), 0)
        for candidate in self.result.candidates:
            cutout, bbox = self.extraction.make_cutout(self.image, candidate.mask)
            self.assertEqual(candidate.bbox, bbox)
            self.assertTrue(np.array_equal(candidate.cutout, cutout))

    def test_req_003_ac_003_5_mask_stays_inside_detection_box(self):
        """REQ-003 (AC-003-5): マスクは対応する検出の箱の中に収まる（誤差2px）。"""
        detections, _ = self.extractor._yolo_detect(self.image)
        self.assertEqual(len(detections), len(self.result.candidates))
        for det, candidate in zip(detections, self.result.candidates):
            x, y, w, h = det.box
            bx, by, bw, bh = candidate.bbox
            self.assertGreaterEqual(bx, x - 2)
            self.assertGreaterEqual(by, y - 2)
            self.assertLessEqual(bx + bw, x + w + 2)
            self.assertLessEqual(by + bh, y + h + 2)
            self.assertEqual(candidate.score, det.score)

    def test_req_003_ac_003_6_no_yolo_detection_falls_back_to_classic(self):
        """REQ-003 (AC-003-6): YOLO の検出がない場合は従来手法の結果を返す（合成画像）。"""
        background, color, drawers = SHAPE_SCENES[0]
        image = make_scene(background, color, drawers)
        detections, _ = self.extractor._yolo_detect(image)
        self.assertEqual(detections, [])
        result = self.extractor.extract_candidates(image)
        self.assertEqual(result.method, "classic")


# 存在しないカメラのデバイス番号（T-017 の完了条件の例）
MISSING_DEVICE_INDEX = 99


def load_camera():
    """src.vision.camera を読み込む。未実装のときは各テストが個別に失敗する。"""
    return importlib.import_module("src.vision.camera")


class TestCameraFailure(unittest.TestCase):
    """T-017: Camera の失敗時の動作（REQ-002 AC-002-4, AC-002-7 / DES-001）。

    実際のカメラには触れないよう、存在しないデバイス番号だけを使う。
    """

    def make_missing_camera(self):
        return load_camera().Camera(MISSING_DEVICE_INDEX)

    def test_req_002_ac_002_4_open_missing_device_returns_false_without_exception(self):
        """REQ-002 (AC-002-4): 存在しないデバイス番号で open() が例外を出さずに False を返す。"""
        camera = self.make_missing_camera()
        try:
            self.assertIs(camera.open(), False)
        finally:
            camera.close()

    def test_req_002_ac_002_4_read_after_failed_open_returns_none(self):
        """REQ-002 (AC-002-4): open() に失敗した後の read() が例外を出さずに None を返す。"""
        camera = self.make_missing_camera()
        try:
            camera.open()
            self.assertIsNone(camera.read())
        finally:
            camera.close()

    def test_req_002_ac_002_4_read_without_open_returns_none(self):
        """REQ-002 (AC-002-4) / DES-001: open() を呼ぶ前の read() も例外を出さずに None を返す。"""
        camera = self.make_missing_camera()
        self.assertIsNone(camera.read())

    def test_req_002_ac_002_7_open_twice_does_not_raise(self):
        """REQ-002 (AC-002-7): open() を2回呼んでも（再試行）例外が出ず、どちらも False を返す。"""
        camera = self.make_missing_camera()
        try:
            self.assertIs(camera.open(), False)
            self.assertIs(camera.open(), False)
        finally:
            camera.close()

    def test_req_002_ac_002_4_is_opened_is_false_after_failed_open(self):
        """REQ-002 (AC-002-4) / DES-001: open() に失敗した後の is_opened() は False。"""
        camera = self.make_missing_camera()
        try:
            camera.open()
            self.assertIs(camera.is_opened(), False)
        finally:
            camera.close()

    def test_req_002_ac_002_7_is_opened_is_false_after_close(self):
        """REQ-002 (AC-002-7) / DES-001: close() の後に is_opened() が False になる（close() を2回呼んでも例外が出ない）。"""
        camera = self.make_missing_camera()
        camera.open()
        camera.close()
        self.assertIs(camera.is_opened(), False)
        camera.close()
        self.assertIs(camera.is_opened(), False)

    def test_req_002_default_device_index_is_0(self):
        """REQ-002 / DES-001: Camera() の device_index の既定値は 0（作るだけではカメラを起動しない）。"""
        camera = load_camera().Camera()
        self.assertEqual(camera.device_index, 0)
        self.assertIs(camera.is_opened(), False)



class FakeVideoCapture:
    """cv2.VideoCapture の偽物（T-018）。opened と frame で成功・失敗を切り替える。"""

    def __init__(self, opened=True, frame=None, raise_on_read=False):
        self.opened = opened
        self.frame = frame
        self.raise_on_read = raise_on_read
        self.released = False

    def isOpened(self):
        return self.opened and not self.released

    def read(self):
        if self.raise_on_read:
            import cv2

            raise cv2.error("fake read error")
        if self.frame is None:
            return False, None
        return True, self.frame.copy()

    def release(self):
        self.released = True


class TestCameraWithFakeCapture(unittest.TestCase):
    """T-018: Camera の成功時の動作を、偽物の VideoCapture で確かめる（REQ-002 AC-002-1, AC-002-4, AC-002-7 / DES-001）。

    実際の内蔵カメラでの確認は手動で行う（T-018 の完了条件）。
    """

    def make_camera(self, *captures):
        """Camera を作り、cv2.VideoCapture を captures の順に返す偽物へ差し替える。"""
        from unittest import mock

        camera_module = load_camera()
        made = list(captures)
        patcher = mock.patch.object(camera_module.cv2, "VideoCapture", side_effect=lambda *a, **k: made.pop(0))
        patcher.start()
        self.addCleanup(patcher.stop)
        return camera_module.Camera(0)

    def frame(self):
        import numpy as np

        return np.full((480, 640, 3), 128, dtype=np.uint8)

    def test_req_002_ac_002_1_open_returns_true_and_read_returns_bgr_frame(self):
        """REQ-002 (AC-002-1): open() が True を返し、read() が BGR uint8 (H, W, 3) を返す。"""
        import numpy as np

        camera = self.make_camera(FakeVideoCapture(frame=self.frame()))
        self.assertIs(camera.open(), True)
        self.assertIs(camera.is_opened(), True)
        frame = camera.read()
        self.assertIsInstance(frame, np.ndarray)
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(frame.dtype, np.uint8)
        camera.close()

    def test_req_002_ac_002_7_close_releases_capture(self):
        """REQ-002 (AC-002-7) / DES-001: close() で VideoCapture を解放し、is_opened() が False、read() が None。"""
        capture = FakeVideoCapture(frame=self.frame())
        camera = self.make_camera(capture)
        camera.open()
        camera.close()
        self.assertTrue(capture.released)
        self.assertIs(camera.is_opened(), False)
        self.assertIsNone(camera.read())

    def test_req_002_ac_002_4_read_failure_returns_none(self):
        """REQ-002 (AC-002-4): 起動後にフレームを取得できなければ read() が None を返す。"""
        camera = self.make_camera(FakeVideoCapture(frame=None))
        self.assertIs(camera.open(), True)
        self.assertIsNone(camera.read())
        camera.close()

    def test_req_002_ac_002_4_read_error_does_not_raise(self):
        """REQ-002 (AC-002-4) / DES-001: read() 中に cv2.error が起きても例外を出さずに None を返す。"""
        camera = self.make_camera(FakeVideoCapture(frame=self.frame(), raise_on_read=True))
        camera.open()
        self.assertIsNone(camera.read())
        camera.close()

    def test_req_002_ac_002_7_retry_after_failure_opens_camera(self):
        """REQ-002 (AC-002-7): 1回目の open() が失敗しても、再試行の open() で起動できる。失敗した方は解放する。"""
        failed = FakeVideoCapture(opened=False)
        camera = self.make_camera(failed, FakeVideoCapture(frame=self.frame()))
        self.assertIs(camera.open(), False)
        self.assertTrue(failed.released)
        self.assertIs(camera.open(), True)
        self.assertIsNotNone(camera.read())
        camera.close()

    def test_req_002_ac_002_7_open_when_already_opened_keeps_camera(self):
        """REQ-002 (AC-002-7) / DES-001: 起動中に open() を呼んでも True を返し、カメラを作り直さない。"""
        capture = FakeVideoCapture(frame=self.frame())
        camera = self.make_camera(capture)  # 2つ目の偽物はない（作り直すと IndexError）
        self.assertIs(camera.open(), True)
        self.assertIs(camera.open(), True)
        self.assertFalse(capture.released)
        camera.close()


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# T-114: FastSAM-s による抽出と後処理（REQ-003 AC-003-5, AC-003-6, AC-003-9, AC-003-10 / DES-003、CR-003）
# ---------------------------------------------------------------------------

FASTSAM_MODEL_PATH = os.path.join(REPO_ROOT, "models", "FastSAM-s.onnx")
EXTRA_DIR = os.path.join(REPO_ROOT, "data", "test_images", "extraction_extra")
EXTRA_NAMES = [f"extra_{i:02d}.png" for i in range(1, 11)]
EXTRA_BOXES_PATH = os.path.join(REPO_ROOT, "tests", "data", "extraction_extra_boxes.json")

# COCO のクラス番号（design.md DES-003 の「面のクラス」と、テストで使う物のクラス）
COCO_PERSON = 0
COCO_DINING_TABLE = 60
COCO_CUP = 41

# 合成のテストで使う撮影画像の大きさ。面積の比: 0.5% = 200px、50% = 20000px
SYN_W, SYN_H = 200, 200


def syn_mask(x, y, w, h):
    """SYN_W × SYN_H の画像の中の長方形 (x, y, w, h) を 255 にしたマスク。"""
    import numpy as np

    mask = np.zeros((SYN_H, SYN_W), dtype=np.uint8)
    mask[y:y + h, x:x + w] = 255
    return mask


def syn_region(extraction, mask, score=0.9):
    """FastSAM の領域1つ（source="fastsam" の Candidate）をマスクから作る。"""
    import cv2
    import numpy as np

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    image = np.full((SYN_H, SYN_W, 3), 128, dtype=np.uint8)
    cutout, bbox = extraction.make_cutout(image, mask)
    return extraction.Candidate(mask=mask, contour=contour, cutout=cutout, bbox=bbox, source="fastsam", score=score)


def syn_image():
    import numpy as np

    return np.full((SYN_H, SYN_W, 3), 128, dtype=np.uint8)


def boxes_of(candidates):
    return sorted(tuple(c.bbox) for c in candidates)


class TestFastSamPostprocess(unittest.TestCase):
    """T-114: AC-003-9 の後処理 (a)〜(f)。FastSAM と YOLO の結果は合成したマスクで与える（DES-003 手順2）。

    後処理は `_fastsam_postprocess(image, regions, yolo, params, score_min)` で行う。
    yolo は YOLO の検出の (クラス番号, 信頼度, マスク) の一覧。
    """

    def run_post(self, regions, yolo=(), **overrides):
        extraction = load_extraction()
        params = make_fastsam_params(extraction, **overrides)
        return extraction._fastsam_postprocess(syn_image(), list(regions), list(yolo), params, 0.5)

    def test_req_003_ac_003_9_a_removes_too_small_and_too_large_regions(self):
        """REQ-003 (AC-003-9 (a)): 面積が 0.5% 未満・50% 超の領域を除き、範囲内の領域は残す。"""
        extraction = load_extraction()
        small = syn_region(extraction, syn_mask(20, 20, 10, 10))      # 100px = 0.25%
        middle = syn_region(extraction, syn_mask(70, 70, 60, 60))     # 3600px = 9%
        large = syn_region(extraction, syn_mask(30, 30, 150, 150))    # 22500px = 56%
        result = self.run_post([small, middle, large])
        self.assertEqual(boxes_of(result), [(70, 70, 60, 60)])

    def test_req_003_ac_003_9_b_removes_regions_inside_a_person(self):
        """REQ-003 (AC-003-9 (b)): YOLO の person（信頼度 0.5 以上）の中に 6割以上入る領域（手）を除く。"""
        extraction = load_extraction()
        hand = syn_region(extraction, syn_mask(40, 60, 40, 40))
        thing = syn_region(extraction, syn_mask(110, 60, 40, 40))
        person = (COCO_PERSON, 0.9, syn_mask(35, 55, 50, 50))
        result = self.run_post([hand, thing], yolo=[person])
        self.assertEqual(boxes_of(result), [(110, 60, 40, 40)])

    def test_req_003_ac_003_9_b_keeps_regions_when_person_score_is_low(self):
        """REQ-003 (AC-003-9 (b)): person の信頼度が 0.5 未満なら除かない。"""
        extraction = load_extraction()
        hand = syn_region(extraction, syn_mask(40, 60, 40, 40))
        person = (COCO_PERSON, 0.4, syn_mask(35, 55, 50, 50))
        result = self.run_post([hand], yolo=[person])
        self.assertEqual(boxes_of(result), [(40, 60, 40, 40)])

    def test_req_003_ac_003_9_c_removes_one_child_inside_an_object(self):
        """REQ-003 (AC-003-9 (c)): 縁に触れない親が子を1つ含むとき、子（物体の上の絵・模様）を除き、親を残す。"""
        extraction = load_extraction()
        book = syn_region(extraction, syn_mask(50, 50, 100, 100))
        picture = syn_region(extraction, syn_mask(80, 80, 30, 30))
        result = self.run_post([book, picture])
        self.assertEqual(boxes_of(result), [(50, 50, 100, 100)])

    def test_req_003_ac_003_9_c_removes_children_inside_an_object_not_touching_border(self):
        """REQ-003 (AC-003-9 (c)): 縁に触れない親が子を2つ以上含むときも、子（部品・模様）を除き、親を残す。"""
        extraction = load_extraction()
        keyboard = syn_region(extraction, syn_mask(30, 50, 140, 80))
        key1 = syn_region(extraction, syn_mask(40, 60, 20, 20))
        key2 = syn_region(extraction, syn_mask(80, 60, 20, 20))
        result = self.run_post([keyboard, key1, key2])
        self.assertEqual(boxes_of(result), [(30, 50, 140, 80)])

    def test_req_003_ac_003_9_c_removes_a_surface_touching_border_with_two_children(self):
        """REQ-003 (AC-003-9 (c)): 縁に触れる親が子を2つ以上含むとき、親（机・マット）を除き、子を残す。"""
        extraction = load_extraction()
        mat = syn_region(extraction, syn_mask(0, 40, 140, 120))       # 左の縁に触れる。16800px = 42%
        wallet = syn_region(extraction, syn_mask(30, 60, 40, 40))
        eraser = syn_region(extraction, syn_mask(90, 100, 30, 30))
        result = self.run_post([mat, wallet, eraser])
        self.assertEqual(boxes_of(result), [(30, 60, 40, 40), (90, 100, 30, 30)])

    def test_req_003_ac_003_9_d_merges_fragments_inside_one_yolo_object(self):
        """REQ-003 (AC-003-9 (d)): YOLO の物体（信頼度 0.5 以上）の中に 8割以上入る領域が2つ以上あれば1つにまとめる。"""
        extraction = load_extraction()
        body = syn_region(extraction, syn_mask(50, 60, 60, 60))
        handle = syn_region(extraction, syn_mask(114, 75, 20, 30))   # 4px のすき間
        cup = (COCO_CUP, 0.8, syn_mask(48, 58, 90, 64))
        result = self.run_post([body, handle], yolo=[cup])
        self.assertEqual(len(result), 1)
        merged = result[0]
        self.assertEqual(merged.source, "fastsam")
        self.assertAlmostEqual(merged.score, 0.8)
        x, y, w, h = merged.bbox
        self.assertEqual((x, y), (50, 60))
        self.assertEqual((x + w, y + h), (134, 120))
        self.assertGreaterEqual(len(merged.contour), 3)

    def test_req_003_ac_003_9_d_does_not_merge_with_surface_classes_or_low_score(self):
        """REQ-003 (AC-003-9 (d)): 面のクラス（dining table など）や信頼度 0.5 未満の検出では、まとめない。"""
        extraction = load_extraction()
        a = syn_region(extraction, syn_mask(50, 60, 40, 40))
        b = syn_region(extraction, syn_mask(100, 60, 40, 40))
        table = (COCO_DINING_TABLE, 0.9, syn_mask(45, 55, 100, 50))
        weak_cup = (COCO_CUP, 0.3, syn_mask(45, 55, 100, 50))
        for det in (table, weak_cup):
            with self.subTest(class_id=det[0], score=det[1]):
                result = self.run_post([a, b], yolo=[det])
                self.assertEqual(boxes_of(result), [(50, 60, 40, 40), (100, 60, 40, 40)])

    def test_req_003_ac_003_9_e_removes_regions_cut_at_the_image_edge(self):
        """REQ-003 (AC-003-9 (e)): 縁に触れ、重心が外周 15% の帯の中にある領域（画面の端で切れた物）を除く。"""
        extraction = load_extraction()
        corner = syn_region(extraction, syn_mask(0, 0, 30, 40))       # 重心 (15, 20) = 帯の中
        center = syn_region(extraction, syn_mask(70, 70, 50, 50))
        result = self.run_post([corner, center])
        self.assertEqual(boxes_of(result), [(70, 70, 50, 50)])

    def test_req_003_ac_003_9_e_keeps_large_regions_touching_the_edge_with_central_centroid(self):
        """REQ-003 (AC-003-9 (e)): 縁に触れても、重心が帯の外（画像の中央寄り）なら残す。"""
        extraction = load_extraction()
        long_object = syn_region(extraction, syn_mask(60, 0, 60, 150))  # 上の縁に触れる。重心 (90, 75)
        result = self.run_post([long_object])
        self.assertEqual(boxes_of(result), [(60, 0, 60, 150)])

    def test_req_003_ac_003_9_f_keeps_at_most_max_candidates_largest_first(self):
        """REQ-003 (AC-003-9 (f)): 面積の大きい順に並べ、8個を超える分を除く。"""
        extraction = load_extraction()
        regions = []
        for i in range(10):  # 面積が少しずつ違う10個（すべて 0.5% 以上で、縁に触れない）
            col, row = i % 5, i // 5
            side = 15 + i
            regions.append(syn_region(extraction, syn_mask(5 + col * 38, 30 + row * 80, side, side)))
        result = self.run_post(regions)
        self.assertEqual(len(result), 8)
        areas = [int((c.mask > 0).sum()) for c in result]
        self.assertEqual(areas, sorted(areas, reverse=True))
        self.assertEqual(min(areas), 17 * 17)  # 一辺 15・16 の小さい2つが除かれる
        self.assertNotIn(15 * 15, areas)
        self.assertNotIn(16 * 16, areas)

    def test_req_003_ac_003_9_returns_empty_when_nothing_remains(self):
        """REQ-003 (AC-003-9): すべて除かれたら空の一覧を返す（AC-003-6 の戻しの判断に使う）。"""
        extraction = load_extraction()
        tiny = syn_region(extraction, syn_mask(20, 20, 5, 5))
        self.assertEqual(self.run_post([tiny]), [])


class TestSeparatePeople(unittest.TestCase):
    """仕様外の修正: 手・顔を独立した候補にし、物体の候補からは切り離す（REQ-003 の拡張）。

    `_separate_people(image, objects, regions, yolo, params, score_min)` で行う。
    """

    def run_sep(self, objects, regions, yolo):
        extraction = load_extraction()
        params = make_fastsam_params(extraction)
        return extraction._separate_people(syn_image(), list(objects), list(regions), list(yolo), params, 0.5)

    def test_req_003_hand_and_face_regions_become_candidates(self):
        """REQ-003: 人の中に入る FastSAM の領域（手・顔）を、それぞれ独立した候補にする。"""
        extraction = load_extraction()
        face = syn_region(extraction, syn_mask(20, 20, 40, 40))
        hand = syn_region(extraction, syn_mask(120, 120, 30, 30))
        person = (COCO_PERSON, 0.9, (syn_mask(15, 15, 50, 50) | syn_mask(115, 115, 40, 40)))
        result = self.run_sep([], [face, hand], [person])
        self.assertEqual(boxes_of(result), [(20, 20, 40, 40), (120, 120, 30, 30)])

    def test_req_003_hand_is_cut_out_of_an_object(self):
        """REQ-003: 物体の候補から人の範囲（物を持つ手）の画素を除く。"""
        extraction = load_extraction()
        thing_and_hand = syn_region(extraction, syn_mask(40, 40, 100, 40))
        hand = syn_region(extraction, syn_mask(110, 40, 30, 40))
        person = (COCO_PERSON, 0.9, syn_mask(110, 30, 60, 60))
        result = self.run_sep([thing_and_hand], [thing_and_hand, hand], [person])
        thing = [c for c in result if c.bbox[0] == 40]
        self.assertEqual(len(thing), 1)
        self.assertLessEqual(thing[0].bbox[0] + thing[0].bbox[2], 110)
        self.assertIn((110, 40, 30, 40), boxes_of(result))

    def test_req_003_hand_near_face_is_not_merged(self):
        """REQ-003: 手と顔が近く、両方を含む大きな領域があっても、手と顔は別々の候補にする。"""
        extraction = load_extraction()
        face = syn_region(extraction, syn_mask(20, 20, 40, 40))
        hand = syn_region(extraction, syn_mask(62, 30, 30, 30))
        both = syn_region(extraction, face.mask | hand.mask)
        person = (COCO_PERSON, 0.9, syn_mask(10, 10, 100, 60))
        result = self.run_sep([], [both, face, hand], [person])
        self.assertEqual(boxes_of(result), [(20, 20, 40, 40), (62, 30, 30, 30)])

    def test_req_003_face_parts_stay_in_one_face(self):
        """REQ-003: 顔の中の目・口などの小さな領域は、顔とまとめて1つの候補にする（バラバラにしない）。"""
        extraction = load_extraction()
        face = syn_region(extraction, syn_mask(30, 30, 70, 70))
        eye1 = syn_region(extraction, syn_mask(40, 45, 20, 12))
        eye2 = syn_region(extraction, syn_mask(70, 45, 20, 12))
        mouth = syn_region(extraction, syn_mask(50, 80, 30, 10))
        person = (COCO_PERSON, 0.9, syn_mask(10, 10, 150, 150))
        result = self.run_sep([], [face, eye1, eye2, mouth], [person])
        self.assertEqual(boxes_of(result), [(30, 30, 70, 70)])

    def test_req_003_hair_is_not_a_separate_candidate(self):
        """REQ-003: 顔を含む頭の領域があるとき、髪だけの候補は作らない。"""
        extraction = load_extraction()
        face = syn_region(extraction, syn_mask(40, 40, 40, 40))
        head = syn_region(extraction, syn_mask(30, 25, 60, 60))
        person = (COCO_PERSON, 0.9, syn_mask(10, 10, 100, 100))
        result = self.run_sep([], [head, face], [person])
        self.assertEqual(len(result), 1)

    def test_req_003_whole_person_when_no_part_is_found(self):
        """REQ-003: 手・顔の領域が見つからない人は、人全体を1つの候補にする。"""
        result = self.run_sep([], [], [(COCO_PERSON, 0.9, syn_mask(50, 50, 60, 60))])
        self.assertEqual(boxes_of(result), [(50, 50, 60, 60)])

    def test_req_003_low_score_person_is_ignored(self):
        """REQ-003: 信頼度 0.5 未満の人は使わない。"""
        result = self.run_sep([], [], [(COCO_PERSON, 0.3, syn_mask(50, 50, 60, 60))])
        self.assertEqual(result, [])


class TestFastSamExtractorFlow(unittest.TestCase):
    """T-114: Extractor の FastSAM の経路と戻し（REQ-003 AC-003-5, AC-003-6 / DES-003 手順3・4、6章）。"""

    @classmethod
    def setUpClass(cls):
        extraction = load_extraction()
        cls.params = make_fastsam_params(extraction)
        cls.extractor = extraction.Extractor(MODEL_PATH, fastsam_model_path=FASTSAM_MODEL_PATH, fastsam_params=cls.params)

    def patch(self, name, value):
        from unittest import mock

        patcher = mock.patch.object(self.extractor, name, return_value=value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_req_003_fastsam_model_file_exists_and_loads(self):
        """REQ-003 (備考): models/FastSAM-s.onnx があり、cv2.dnn で読み込める。"""
        import cv2

        self.assertTrue(os.path.isfile(FASTSAM_MODEL_PATH), FASTSAM_MODEL_PATH)
        self.assertFalse(cv2.dnn.readNetFromONNX(FASTSAM_MODEL_PATH).empty())

    def test_req_003_missing_fastsam_model_raises_model_load_error(self):
        """REQ-003 (6章, D-09): 存在しない FastSAM のモデルを渡すと ModelLoadError。"""
        extraction = load_extraction()
        missing = os.path.join(REPO_ROOT, "models", "no_such_fastsam.onnx")
        with self.assertRaises(extraction.ModelLoadError):
            extraction.Extractor(MODEL_PATH, fastsam_model_path=missing, fastsam_params=self.params)

    def test_req_003_fastsam_path_without_params_raises_value_error(self):
        """REQ-003 (DES-003): fastsam_model_path を渡して fastsam_params が None なら ValueError。"""
        extraction = load_extraction()
        with self.assertRaises(ValueError):
            extraction.Extractor(MODEL_PATH, fastsam_model_path=FASTSAM_MODEL_PATH)

    def test_req_003_ac_003_5_fastsam_candidates_are_returned_with_method_fastsam(self):
        """REQ-003 (AC-003-5): 後処理の後に候補が残れば、それを method="fastsam" で返す。"""
        extraction = load_extraction()
        region = syn_region(extraction, syn_mask(70, 70, 50, 50))
        self.patch("_fastsam_regions", [region])
        self.patch("_yolo_masks", [])
        result = self.extractor.extract_candidates(syn_image())
        self.assertEqual(result.method, "fastsam")
        self.assertEqual(boxes_of(result.candidates), [(70, 70, 50, 50)])
        self.assertTrue(all(c.source == "fastsam" for c in result.candidates))

    def test_req_003_ac_003_6_falls_back_to_yolo_when_nothing_remains(self):
        """REQ-003 (AC-003-6): 後処理で候補が残らなければ、YOLO の候補（信頼度 0.5 以上）を method="yolo" で返す。"""
        extraction = load_extraction()
        yolo_candidate = extraction.Candidate(**make_candidate_fields(source="yolo", score=0.9))
        self.patch("_fastsam_regions", [])
        self.patch("_yolo_masks", [])
        self.patch("_extract_yolo", [yolo_candidate])
        result = self.extractor.extract_candidates(syn_image())
        self.assertEqual(result.method, "yolo")
        self.assertEqual(result.candidates, [yolo_candidate])

    def test_req_003_ac_003_6_falls_back_to_classic_and_none(self):
        """REQ-003 (AC-003-6, AC-003-3): YOLO もなければ従来手法（"classic"）、それもなければ "none"。"""
        extraction = load_extraction()
        classic = extraction.Candidate(**make_candidate_fields(source="classic", score=1.0))
        self.patch("_fastsam_regions", [])
        self.patch("_yolo_masks", [])
        self.patch("_extract_yolo", [])
        self.patch("_extract_classic", [classic])
        self.assertEqual(self.extractor.extract_candidates(syn_image()).method, "classic")
        self.patch("_extract_classic", [])
        result = self.extractor.extract_candidates(syn_image())
        self.assertEqual(result.method, "none")
        self.assertEqual(result.candidates, [])

    def test_req_003_without_fastsam_keeps_previous_behavior(self):
        """REQ-003 (DES-003): fastsam_model_path を渡さなければ FastSAM を使わない（CR-003 より前の動作）。"""
        extraction = load_extraction()
        extractor = extraction.Extractor(MODEL_PATH)
        result = extractor.extract_candidates(read_normalized(IN_NAMES[0]))
        self.assertIn(result.method, ("yolo", "classic", "none"))
        self.assertTrue(all(c.source in ("yolo", "classic") for c in result.candidates))


def read_extra(name):
    """data/test_images/extraction_extra/ の画像を読み、正規化して返す。"""
    import cv2

    image = cv2.imread(os.path.join(EXTRA_DIR, name))
    if image is None:
        raise FileNotFoundError(name)
    return load_extraction().normalize_capture(image)


def box_iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


class TestFastSamOnImages(unittest.TestCase):
    """T-114: 実際の画像での FastSAM の経路（REQ-003 AC-003-1, AC-003-5, AC-003-10 / DES-003）。"""

    @classmethod
    def setUpClass(cls):
        extraction = load_extraction()
        cls.extractor = extraction.Extractor(
            MODEL_PATH, fastsam_model_path=FASTSAM_MODEL_PATH, fastsam_params=make_fastsam_params(extraction))
        cls.results = {}

    def extract(self, name):
        if name not in self.results:
            image = read_extra(name) if name.startswith("extra") else read_normalized(name)
            self.results[name] = self.extractor.extract_candidates(image)
        return self.results[name]

    def test_req_003_ac_003_1_all_images_return_candidates_without_exception(self):
        """REQ-003 (AC-003-1, AC-003-5): 元の20枚と追加の10枚で、例外なく候補の一覧が返り、各候補の輪郭は3点以上。"""
        extraction = load_extraction()
        for name in IN_NAMES + OUT_NAMES + EXTRA_NAMES:
            with self.subTest(name=name):
                image = read_extra(name) if name.startswith("extra") else read_normalized(name)
                result = self.extract(name)
                self.assertIsInstance(result, extraction.ExtractionResult)
                self.assertIn(result.method, ("fastsam", "yolo", "classic", "none"))
                self.assertLessEqual(len(result.candidates), 8)
                for candidate in result.candidates:
                    self.assertGreaterEqual(len(candidate.contour), 3)
                    self.assertEqual(candidate.mask.shape, image.shape[:2])

    def test_req_003_ac_003_10_extracts_80_percent_of_objects_on_desk_images(self):
        """REQ-003 (AC-003-10): extraction_extra の物体16個のうち13個以上を、それぞれ1つの候補として抽出する（外接長方形の IoU 0.5 以上）。"""
        import json

        boxes = json.load(open(EXTRA_BOXES_PATH, encoding="utf-8"))
        found, total, missed = 0, 0, []
        for name in EXTRA_NAMES:
            key = name.split(".")[0]
            candidates = self.extract(name).candidates
            used = set()
            for target in boxes[key]:
                total += 1
                best = max(((box_iou(c.bbox, target), i) for i, c in enumerate(candidates) if i not in used), default=(0.0, None))
                if best[0] >= 0.5:
                    found += 1
                    used.add(best[1])
                else:
                    missed.append((key, target))
        self.assertEqual(total, 16)
        self.assertGreaterEqual(found, 13, missed)
