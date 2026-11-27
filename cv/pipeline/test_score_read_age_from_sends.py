"""Inherited board seconds are not fresh reads (TENNIS_SCORE_READ_AGE_FROM_SENDS, default off).

Sonego-Navone pt147 (atpdev-yield-gaps part C): the reader sent AD-40 at 5194 s and nothing until
5214 s; expand_board_reads carried AD-40 through 5213 s with age 0, and the ledger's gap fill took
5212 s as a fresh sighting after the point had ended, attaching a stale AD-40 to the next attempt.
"""

import pytest

from cv.pipeline import point_ledger
from cv.pipeline import score_grammar as sg


def _ages(monkeypatch, switch):
    if switch:
        monkeypatch.setenv(sg.READ_AGE_FROM_SENDS_SWITCH, "on")
    else:
        monkeypatch.delenv(sg.READ_AGE_FROM_SENDS_SWITCH, raising=False)
    row = sg.RowRead(columns=("7", "2"), points="AD", name="SONEGO")
    other = sg.RowRead(columns=("5", "1"), points="40", name="NAVONE")
    sent = [sg.BoardRead(t=5194.0, rows=(row, other)), sg.BoardRead(t=5214.0, rows=None)]
    expanded = sg.expand_board_reads(sent)
    return {r.t: age for r, age in zip(expanded, sg._stale_seconds(expanded))}


def test_default_keeps_inherited_seconds_at_age_zero(monkeypatch):
    ages = _ages(monkeypatch, switch=False)
    assert ages[5194.0] == 0.0 and ages[5212.0] == 0.0


def test_switch_ages_inherited_seconds_from_the_send(monkeypatch):
    ages = _ages(monkeypatch, switch=True)
    assert ages[5194.0] == 0.0 and ages[5212.0] == 18.0


@pytest.mark.xfail(strict=True, reason="default off: inherited seconds still count as observed")
def test_inherited_second_is_not_observed_by_default(monkeypatch):
    ages = _ages(monkeypatch, switch=False)
    rows = [{"t": t, "read_age_seconds": a} for t, a in ages.items()]
    assert [r["t"] for r in point_ledger._observed(rows)] == [5194.0]


def test_switch_observed_only_at_sends_and_missing_age_is_not_observed(monkeypatch):
    ages = _ages(monkeypatch, switch=True)
    rows = [{"t": t, "read_age_seconds": a} for t, a in ages.items()] + [{"t": 9.0}]
    assert [r["t"] for r in point_ledger._observed(rows)] == [5194.0]
