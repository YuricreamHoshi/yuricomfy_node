import json
import unittest

from yuri_comfynode.artist_mixer import (
    ArtistMixerWithDrag,
    format_artist_router_json,
    format_artist_router_text,
)


class ArtistMixerWithDragTests(unittest.TestCase):
    def test_registration_interface(self):
        inputs = ArtistMixerWithDrag.INPUT_TYPES()
        self.assertIn("router_items", inputs["required"])
        default_item = json.loads(inputs["required"]["router_items"][1]["default"])[0]
        self.assertIs(default_item["enable"], True)
        self.assertEqual(default_item["weight"], 1.0)
        self.assertEqual(ArtistMixerWithDrag.RETURN_TYPES, ("STRING",))
        self.assertEqual(ArtistMixerWithDrag().mix("[]"), ("",))

    def test_formats_multiple_items_on_separate_lines(self):
        items = [
            {
                "enable": True,
                "weight": 0.8,
                "artist_name": "  alice  ",
                "layer_router": [2, 18],
                "time_router": [0.1, 0.75],
            },
            {
                "enable": True,
                "weight": 1,
                "artist_name": "bob",
                "layer_router": [63, 0],
                "time_router": [1, 0],
            },
        ]
        self.assertEqual(
            format_artist_router_text(items),
            "0.8::@alice@2-18%0.10-0.75::\n1::@bob@0-63%0.00-1.00::",
        )

    def test_clamps_and_quantises_ranges(self):
        items = [
            {
                "artist_name": "artist\nname",
                "layer_router": [-10.4, 100.6],
                "time_router": [0.126, 1.9],
            }
        ]
        self.assertEqual(format_artist_router_text(items), "1::@artist name@0-63%0.13-1.00::")

    def test_skips_blank_artist_names(self):
        items = [{"artist_name": " \n\t "}, {"artist_name": "valid"}]
        self.assertEqual(format_artist_router_text(items), "1::@valid@0-63%0.00-1.00::")

    def test_disabled_items_are_preserved_but_not_output(self):
        items = [
            {"enable": False, "weight": 2, "artist_name": "disabled"},
            {"enable": "false", "weight": 3, "artist_name": "also disabled"},
            {"enable": True, "weight": -1.25, "artist_name": "enabled"},
        ]
        self.assertEqual(
            format_artist_router_text(items),
            "-1.25::@enabled@0-63%0.00-1.00::",
        )

    def test_old_items_get_default_enable_and_weight(self):
        items = [{"artist_name": "legacy"}]
        self.assertEqual(
            format_artist_router_text(items),
            "1::@legacy@0-63%0.00-1.00::",
        )

    def test_json_input_and_invalid_json(self):
        payload = json.dumps([
            {
                "artist_name": "alice",
                "layer_router": [1, 2],
                "time_router": [0, 1],
            }
        ])
        self.assertEqual(format_artist_router_json(payload), "1::@alice@1-2%0.00-1.00::")
        self.assertEqual(format_artist_router_json("not json"), "")


if __name__ == "__main__":
    unittest.main()
