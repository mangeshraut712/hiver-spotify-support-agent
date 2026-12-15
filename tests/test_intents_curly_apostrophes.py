"""Customers on phones type curly apostrophes; the intent rules only matched ASCII ones."""

from spotify_agent.intents import keyword_intent, rule_based_intent


def test_curly_apostrophe_login_matches_the_straight_one():
    assert rule_based_intent("I can't log in to my account") == ("login_access", True)
    assert rule_based_intent("I can\u2019t log in to my account") == ("login_access", True)


def test_curly_apostrophe_playback_matches_the_straight_one():
    assert rule_based_intent("The app won't play my songs") == ("playback_bug", True)
    assert rule_based_intent("The app won\u2019t play my songs") == ("playback_bug", True)


def test_keyword_intent_folds_curly_apostrophes():
    assert keyword_intent("I can\u2019t sign in") == keyword_intent("I can't sign in")
