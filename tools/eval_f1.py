#!/usr/bin/env python3
"""Compare MIDI notes with onset-only and fixed 50 ms offset mir_eval metrics.
Usage: python eval_f1.py ref_midi est_midi
"""
import sys


def evaluate(ref_path, est_path):
    import mir_eval
    import numpy as np
    import pretty_midi

    def notes(path):
        pm = pretty_midi.PrettyMIDI(str(path))
        rows = sorted((n.start, n.end, n.pitch)
                      for instrument in pm.instruments for n in instrument.notes)
        intervals = np.array([(s, e) for s, e, _ in rows], dtype=float).reshape(-1, 2)
        pitches = pretty_midi.note_number_to_hz(np.array([p for _, _, p in rows]))
        return intervals, pitches

    ref_intervals, ref_pitches = notes(ref_path)
    est_intervals, est_pitches = notes(est_path)
    results = []
    for window in (0.02, 0.05, 0.10):
        for offsets in (False, True):
            p, r, f, overlap = mir_eval.transcription.precision_recall_f1_overlap(
                ref_intervals, ref_pitches, est_intervals, est_pitches,
                onset_tolerance=window, pitch_tolerance=50,
                offset_ratio=0.0 if offsets else None, offset_min_tolerance=0.05)
            results.append(dict(onset_tolerance_s=window, offsets=offsets,
                                precision=p, recall=r, f1=f, overlap=overlap))
    return results


def main():
    for result in evaluate(*sys.argv[1:3]):
        metric = "onset+offset50ms" if result["offsets"] else "onset"
        print(f"{metric} onset={result['onset_tolerance_s'] * 1000:.0f}ms  "
              f"P={result['precision']:.4f} R={result['recall']:.4f} F1={result['f1']:.4f}")


if __name__ == "__main__":
    main()
