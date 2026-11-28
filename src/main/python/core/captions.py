"""Turns a WebVTT caption file into transcript segments.

YouTube's files are plain WebVTT, but auto-generated tracks can repeat the previous line in every
cue and carry inline timing tags, so both are cleaned up here.
"""

import html
import re

from models.transcript_data import TranscriptSegment

_TAG = re.compile(r"<[^>]*>")
_TIMING = re.compile(r"^\s*([\d:.,]+)\s*-->\s*([\d:.,]+)")


class CaptionError(Exception):
    """Raised when a caption file cannot be read."""


def parse_vtt(text: str) -> list[TranscriptSegment]:
    """Segments in order. Header, NOTE and STYLE blocks are skipped; repeated lines are dropped."""
    blocks = re.split(r"\n\s*\n", text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n"))
    segments: list[TranscriptSegment] = []
    previous_line = ""
    for block in blocks:
        lines = block.strip().split("\n")
        timing_at = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_at is None:
            continue  # the WEBVTT header, NOTE, STYLE or REGION blocks
        match = _TIMING.match(lines[timing_at])
        if match is None:
            raise CaptionError(f"Unreadable cue timing: {lines[timing_at]!r}")
        start, end = _seconds(match.group(1)), _seconds(match.group(2))

        kept = []
        for raw in lines[timing_at + 1 :]:
            line = html.unescape(_TAG.sub("", raw)).strip()
            if line and line != previous_line:
                kept.append(line)
                previous_line = line
        if kept:
            segments.append(TranscriptSegment(start=start, end=max(end, start), text=" ".join(kept)))
    return segments


def _seconds(stamp: str) -> float:
    """``HH:MM:SS.mmm`` or ``MM:SS.mmm`` (a comma before the milliseconds is accepted too)."""
    parts = stamp.replace(",", ".").split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError as exc:
        raise CaptionError(f"Unreadable timestamp: {stamp!r}") from exc
    if not 2 <= len(numbers) <= 3:
        raise CaptionError(f"Unreadable timestamp: {stamp!r}")
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds
