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
