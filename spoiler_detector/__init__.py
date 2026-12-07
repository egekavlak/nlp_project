"""Spoiler + rating detector for English movie reviews (production package).

    from spoiler_detector import SpoilerDetector
    det = SpoilerDetector.load("models/spoiler_detector")
    det.predict(["The hero dies at the end."])
"""
from .model import Config, SpoilerDetector, clean_text

__all__ = ["Config", "SpoilerDetector", "clean_text"]
