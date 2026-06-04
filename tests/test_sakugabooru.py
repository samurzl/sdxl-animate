import unittest

from sdxl_animate.sakugabooru import (
    SceneSegment,
    dedupe_tags,
    extension_from_url,
    filter_segments,
    is_video_post,
    normalize_wd_result,
)


class FakeWdResult:
    rating = "general"
    character_tags = ("akane",)
    general_tags = ("running", "smile", "running")


class SakugabooruHelperTests(unittest.TestCase):
    def test_video_post_detection_uses_file_url_extension(self):
        self.assertTrue(is_video_post({"file_url": "https://example.test/a/b/clip.mp4"}))
        self.assertFalse(is_video_post({"file_url": "https://example.test/a/b/image.jpg"}))

    def test_extension_from_url_ignores_query_string(self):
        self.assertEqual(extension_from_url("https://example.test/clip.webm?download=1"), "webm")

    def test_filter_segments_respects_duration_bounds(self):
        segments = [
            SceneSegment(index=1, start=0.0, end=0.1),
            SceneSegment(index=2, start=0.0, end=1.0),
            SceneSegment(index=3, start=0.0, end=12.0),
        ]
        filtered = filter_segments(segments, min_duration=0.25, max_duration=10.0)
        self.assertEqual([segment.index for segment in filtered], [2])

    def test_normalize_wd_result_prefers_character_then_general_tags(self):
        caption = normalize_wd_result(FakeWdResult(), include_rating=False)
        self.assertEqual(caption.text, "akane, running, smile")
        self.assertEqual(caption.rating, "general")

    def test_dedupe_tags_keeps_order(self):
        self.assertEqual(dedupe_tags(["b", "a", "b", "", "a"]), ["b", "a"])


if __name__ == "__main__":
    unittest.main()
