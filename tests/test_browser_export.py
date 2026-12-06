import tempfile
import unittest
from pathlib import Path

from training.export_whisper_browser import validate_destinations


class ExportDestinationTests(unittest.TestCase):
    def test_source_or_nested_destination_is_rejected(self):
        source = Path("/checkpoint/model")
        for output in [source, source / "export", source.parent]:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "non-nested"):
                validate_destinations(source, output)

    def test_nonempty_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "model", root / "export"
            source.mkdir()
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("existing export")
            with self.assertRaisesRegex(ValueError, "absent or empty"):
                validate_destinations(source, output)
            self.assertEqual(marker.read_text(), "existing export")

    def test_separate_new_or_empty_destination_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "model", root / "export"
            source.mkdir()
            validate_destinations(source, output)
            output.mkdir()
            validate_destinations(source, output)


if __name__ == "__main__":
    unittest.main()
