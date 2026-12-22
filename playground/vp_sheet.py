"""Convert transcribed MIDI notes into a Virtual Piano (virtualpiano.net) sheet.

Virtual Piano music sheets use the characters of a computer keyboard as notes.
The authoritative keyboard-to-note mapping covers 61 keys from C2 to C7; notes
outside that range are folded by whole octaves so no transcribed note is lost.
A group of notes starting together becomes a bracketed chord (``[tuo]``),
near-simultaneous notes become a quick sequence (``asdf``), short gaps become
spaces, longer gaps become ``|`` pauses, and lines wrap at a readable width,
each ending with a ``|`` bar mark.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

# virtualpiano.net keyboard labels -> note names (C2..C7).
VP_KEY_BY_NOTE: dict[str, str] = {
    "1": "C2", "!": "C#2", "2": "D2", "@": "D#2", "3": "E2", "4": "F2",
    "$": "F#2", "5": "G2", "%": "G#2", "6": "A2", "^": "A#2", "7": "B2",
    "8": "C3", "*": "C#3", "9": "D3", "(": "D#3", "0": "E3",
    "q": "F3", "Q": "F#3", "w": "G3", "W": "G#3", "e": "A3", "E": "A#3",
    "r": "B3",
    "t": "C4", "T": "C#4", "y": "D4", "Y": "D#4", "u": "E4", "i": "F4",
    "I": "F#4", "o": "G4", "O": "G#4", "p": "A4", "P": "A#4", "a": "B4",
    "s": "C5", "S": "C#5", "d": "D5", "D": "D#5", "f": "E5", "g": "F5",
    "G": "F#5", "h": "G5", "H": "G#5", "j": "A5", "J": "A#5", "k": "B5",
    "l": "C6", "L": "C#6",
    "z": "D6", "Z": "D#6", "x": "E6", "c": "F6", "C": "F#6", "v": "G6",
    "V": "G#6", "b": "A6", "B": "A#6", "n": "B6", "m": "C7",
}

_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _note_to_midi(name: str) -> int:
    return 12 * (int(name[-1]) + 1) + _SEMITONES[name[0]] + (1 if "#" in name else 0)


VP_KEY_BY_PITCH: dict[int, str] = {
    _note_to_midi(note): key for key, note in VP_KEY_BY_NOTE.items()
}
VP_MIN_PITCH = min(VP_KEY_BY_PITCH)  # C2, MIDI 36
VP_MAX_PITCH = max(VP_KEY_BY_PITCH)  # C7, MIDI 96

CHORD_ONSET_SECONDS = 0.05
QUICK_GAP_SECONDS = 0.18
PAUSE_SECONDS = 0.75
LONG_PAUSE_SECONDS = 2.0
LINE_WIDTH = 72


def fold_pitch(pitch: int) -> int:
    """Fold a MIDI pitch by whole octaves into the Virtual Piano range."""
    pitch = int(pitch)
    if pitch < VP_MIN_PITCH:
        pitch += 12 * ((VP_MIN_PITCH - pitch + 11) // 12)
    if pitch > VP_MAX_PITCH:
        pitch -= 12 * ((pitch - VP_MAX_PITCH + 11) // 12)
    return pitch


def pitch_to_vp_key(pitch: int) -> str:
    """Return the Virtual Piano key character for a MIDI pitch."""
    return VP_KEY_BY_PITCH[fold_pitch(pitch)]


def _normalized_notes(
    notes: Iterable[Mapping[str, Any]],
) -> list[tuple[float, int]]:
    normalized: list[tuple[float, int]] = []
    for note in notes:
        try:
            start = max(0.0, float(note["start"]))
            pitch = int(note["pitch"])
        except (KeyError, TypeError, ValueError):
            continue
        normalized.append((start, pitch))
    normalized.sort(key=lambda item: (item[0], item[1]))
    return normalized


def out_of_range_count(notes: Iterable[Mapping[str, Any]]) -> int:
    """Number of usable notes outside the Virtual Piano C2..C7 keyboard."""
    return sum(
        1 for _start, pitch in _normalized_notes(notes)
        if pitch < VP_MIN_PITCH or pitch > VP_MAX_PITCH
    )


def _chord_token(pitches: list[int]) -> str:
    keys = [
        VP_KEY_BY_PITCH[pitch]
        for pitch in sorted({fold_pitch(pitch) for pitch in pitches})
    ]
    return keys[0] if len(keys) == 1 else "[" + "".join(keys) + "]"


def notes_to_vp_sheet(
    notes: Iterable[Mapping[str, Any]],
    *,
    onset_tolerance: float = CHORD_ONSET_SECONDS,
    quick: float = QUICK_GAP_SECONDS,
    pause: float = PAUSE_SECONDS,
    long_pause: float = LONG_PAUSE_SECONDS,
    line_width: int = LINE_WIDTH,
) -> str:
    """Convert note dicts (``start``, ``pitch``) into Virtual Piano sheet text.

    Notes whose starts are within ``onset_tolerance`` seconds are grouped into
    one bracketed chord. Gaps below ``quick`` seconds concatenate without a
    space (fast sequence), gaps of at least ``pause`` seconds become ``|``
    (breath pause) and gaps of at least ``long_pause`` start a new line. Every
    line ends with a ``|`` bar mark.
    """
    normalized = _normalized_notes(notes)
    if not normalized:
        return ""

    groups: list[tuple[float, list[int]]] = []
    for start, pitch in normalized:
        if groups and start - groups[-1][0] <= onset_tolerance:
            groups[-1][1].append(pitch)
        else:
            groups.append((start, [pitch]))

    lines: list[str] = []
    current: list[str] = []
    current_length = 0
    previous_start = 0.0

    def push(token: str) -> None:
        nonlocal current, current_length
        current = [token]
        current_length = len(token)

    def flush() -> None:
        nonlocal current, current_length
        if current:
            lines.append("".join(current).rstrip() + " |")
            current = []
            current_length = 0

    for start, pitches in groups:
        token = _chord_token(pitches)
        if not current:
            push(token)
        else:
            gap = start - previous_start
            if gap >= long_pause:
                flush()
                push(token)
            else:
                separator = " | " if gap >= pause else (" " if gap >= quick else "")
                # Reserve two columns for the " |" bar mark added by flush().
                if current_length + len(separator) + len(token) + 2 > line_width:
                    flush()
                    push(token)
                else:
                    current.append(separator + token)
                    current_length += len(separator) + len(token)
        previous_start = start
    flush()
    return "\n".join(lines)
