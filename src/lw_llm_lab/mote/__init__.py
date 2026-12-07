"""Mote engine (package version). Ported from milestone8_mote_v2_eval.py.

With gear3_aware_acceptance=False the engine reproduces milestone8 exactly;
with True, Gear 2 stops accepting drafts at the first position where Gear 3
would have fired, so Gear 2 can no longer silently skip Gear 3 decisions.
"""
