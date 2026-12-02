#!/usr/bin/env python3
"""Regression checks for note metric pitch units and offset tolerances."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import pretty_midi

spec = importlib.util.spec_from_file_location(
    "eval_f1", Path(__file__).resolve().parents[1] / "tools/eval_f1.py")
eval_f1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_f1)


class NoteMetricsTest(unittest.TestCase):
    def evaluate(self, pitch=60, end=1.0):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("ref.mid", "est.mid")]
            for path, note_pitch, offset in zip(paths, (60, pitch), (1.0, end)):
                midi = pretty_midi.PrettyMIDI(resolution=960)
                instrument = pretty_midi.Instrument(0)
                instrument.notes.append(pretty_midi.Note(90, note_pitch, 0.1, offset))
                midi.instruments.append(instrument)
                midi.write(str(path))
            return eval_f1.evaluate(*paths)

    def test_identical_notes(self):
        self.assertTrue(all(row["f1"] == 1.0 for row in self.evaluate()))

    def test_semitone_is_not_a_match(self):
        self.assertTrue(all(row["f1"] == 0.0 for row in self.evaluate(pitch=61)))

    def test_fixed_offset_tolerance(self):
        for row in self.evaluate(end=1.1):
            self.assertEqual(row["f1"], 0.0 if row["offsets"] else 1.0)


if __name__ == "__main__":
    unittest.main()
