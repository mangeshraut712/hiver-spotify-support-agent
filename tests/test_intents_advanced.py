"""Advanced unit tests for intent classification and escalation heuristics."""

from spotify_agent.intents import (
    INTENT_DESCRIPTIONS,
    INTENT_KEYWORDS,
    INTENTS,
    _contains_keyword,
    keyword_intent,
    rule_based_intent,
    should_escalate_heuristic,
)


def test_intent_taxonomy_consistency():
    """Verify intent taxonomy completeness across descriptions and keyword tables."""
    assert len(INTENTS) == 8
    assert set(INTENTS) == set(INTENT_DESCRIPTIONS.keys())
    assert set(INTENTS) == set(INTENT_KEYWORDS.keys())
    for intent in INTENTS:
        assert len(INTENT_DESCRIPTIONS[intent]) > 0


def test_contains_keyword_token_boundaries():
    """Verify _contains_keyword distinguishes full tokens and allowed plurals from substrings."""
    assert _contains_keyword("check my playlist please", "playlist")
    assert _contains_keyword("organizing my playlists", "playlist")
    assert _contains_keyword("request a refund now", "refund")
    assert _contains_keyword("tracking refunds", "refund")

    # Substrings must not trigger false positives
    assert not _contains_keyword("my phone charger is broken", "charge")
    assert not _contains_keyword("staying at the shack tonight", "hack")
    assert not _contains_keyword("listen to podcasts", "cast")


def test_card_cancellation_routes_to_billing():
    """Verify cancelling payment cards routes to billing_charge rather than cancel_premium."""
    cases = [
        "I need to cancel my credit card on this account",
        "Please cancel my debit card immediately",
        "How do I update or cancel my card on file",
    ]
    for text in cases:
        intent, esc = rule_based_intent(text)
        assert intent == "billing_charge"
        assert esc is True


def test_lockout_priority_over_cancellation():
    """Verify login lockout takes precedence over cancel signals to restore access first."""
    text = "I am locked out and cannot log in to cancel my subscription"
    intent, esc = rule_based_intent(text)
    assert intent == "login_access"
    assert esc is True


def test_logged_out_reports_route_to_login_access():
    """Signed/logged-out reports should be treated as login access issues."""
    cases = [
        "It logged me out and now I can't get back in",
        "I got signed out of my account",
        "App keeps logging me out on my phone",
    ]
    for text in cases:
        intent, esc = rule_based_intent(text)
        assert intent == "login_access"
        assert esc is True


def test_empty_and_nan_fallback_to_other():
    """Verify null, empty, whitespace, and NaN strings resolve safely to other."""
    assert keyword_intent(None) == "other"
    assert keyword_intent("") == "other"
    assert keyword_intent("nan") == "other"
    assert keyword_intent("none") == "other"

    intent, esc = rule_based_intent("   ")
    assert intent == "other"
    assert esc is False


def test_escalation_heuristics():
    """Verify escalation heuristics accurately triage high-risk customer contacts."""
    # Critical security and billing intents must escalate
    assert should_escalate_heuristic("charged twice on receipt", "billing_charge") is True
    assert should_escalate_heuristic("account hacked someone else logged in", "account_security") is True
    assert should_escalate_heuristic("cannot reset password", "login_access") is True

    # Playback bug escalates only on recurring / persistent symptoms
    assert should_escalate_heuristic("app keeps crashing every time", "playback_bug") is True
    assert should_escalate_heuristic("how do I sort downloads", "playback_bug") is False

    # Other category triggers on legal/fraud keywords
    assert should_escalate_heuristic("contacting my lawyer about fraud", "other") is True
    assert should_escalate_heuristic("great app enjoying the music", "other") is False


def test_signout_questions_and_unrelated_words_are_not_lockouts():
    for text in (
        "How can I check that I have signed out of all devices?",
        "How do I sign out of all devices?",
        "How do I know if I'm logged out?",
        "How do I know if I’m logged out?",
        "How can I tell if im signed out?",
        "How can I check whether Ive signed out?",
        "How do I check if my account is fully signed out?",
        "How can I tell if I have been logged out?",
        "How do I know if I'm still logged out?",
    ):
        assert rule_based_intent(text) == ("feature_howto", False)
    assert rule_based_intent("My playlist was designed outdoors")[0] != "login_access"
    assert rule_based_intent("I was assigned out of town")[0] != "login_access"
    assert rule_based_intent("How can I get back in? It logged me out") == ("login_access", True)


def test_unrelated_status_questions_do_not_mask_an_access_problem():
    for text in (
        "I was logged out and can't get back in. How can I check my account?",
        "How can I check my account? I got signed out.",
        "How do I check if I'm signed out? The app keeps logging me out.",
    ):
        assert rule_based_intent(text) == ("login_access", True)


def test_playback_symptoms_in_questions():
    for text in (
        "how do I fix songs not playing",
        "where are my songs disappearing",
        "how do I stop tracks skipping",
        "my podcast keeps skipping",
        "it keeps skipping ahead",
        "tracks are randomly skipping",
        "the episode keeps skipping ahead",
        "how do I stop songs undownloading",
    ):
        assert rule_based_intent(text)[0] == "playback_bug", text


def test_deliberate_skips_are_not_playback_failures():
    for text in (
        "keep track of skipped episodes",
        "episodes I skipped",
        "I keep skipping tracks",
        "how do I skip tracks",
    ):
        assert rule_based_intent(text)[0] != "playback_bug", text


def test_duo_account_keyword_matches_rule():
    assert keyword_intent("duo account") == rule_based_intent("duo account")[0] == "family_duo_plan"


def test_qualified_skipping_routes_to_playback_escalation():
    for text in ("My playlist keeps skipping songs", "My podcast is constantly skipping ahead"):
        assert rule_based_intent(text) == ("playback_bug", True), text
    assert rule_based_intent("I am constantly skipping tracks")[0] != "playback_bug"


def test_skipping_with_a_pronoun_or_bounded_subject_qualifier():
    for text in (
        "This keeps skipping",
        "That keeps on skipping ahead",
        "My podcast from last week keeps skipping",
        "The tracks on my phone are randomly skipping",
    ):
        assert rule_based_intent(text) == ("playback_bug", True), text
    for text in (
        "I keep skipping tracks",
        "The podcast from last week I keep skipping",
        "The playlist on my phone. I keep skipping songs",
        "This is me skipping tracks",
    ):
        assert rule_based_intent(text)[0] != "playback_bug", text


def test_download_guidance_distinguishes_deliberate_skips_from_symptoms():
    for text in (
        "How can I download a playlist while skipping songs I dislike?",
        "How do I use offline mode while skipping intros?",
    ):
        assert rule_based_intent(text) == ("feature_howto", False), text
    assert rule_based_intent("How do I stop tracks skipping offline?")[0] == "playback_bug"


def test_polite_followup_keeps_an_unresolved_billing_issue():
    for text in (
        "Thanks for replying, but I was charged twice.",
        "Thank you! Can I get a refund?",
        "Thanks, my payment failed again.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True)


def test_resolved_billing_thanks_stay_resolved():
    for text in (
        "Thanks for the refund!",
        "Thank you for explaining why my payment failed.",
        "Thank you for fixing the double charge.",
        "Thanks, I was charged twice but it's all good now.",
    ):
        assert rule_based_intent(text) == ("other", False)


def test_billing_followups_respect_the_last_request_and_explicit_outcome():
    for text in (
        "Thanks, my payment failed at first but went through on retry",
        "Thanks, I was charged twice but received my refund.",
        "Thanks, I was charged twice but it's fixed.",
        "Thanks, all good now. I was charged twice yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text
    for text in (
        "Thanks, my payment failed and it's not fixed now.",
        "Thanks, my payment failed. Is it fixed now?",
        "Thanks, my payment failed, please get it fixed now.",
        "Thanks, I’ve been charged twice.",
        "Thanks, could I please get a full refund?",
        "Thanks, my payment failed but all good now. But you charged me twice.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_explicit_resolutions_with_context():
    for text in (
        "Thanks, my payment failed but went through on retry this morning.",
        "Thanks, I was charged twice but received my refund yesterday.",
        "Thanks, my payment failed but it's fixed now and working again.",
        "Thanks, all good now but I was charged twice yesterday.",
        "Thanks, all good now however my payment failed earlier.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_past_context_does_not_resolve_a_new_request():
    for text in (
        "Thanks, all good now. Can I get a refund for yesterday?",
        "Thanks, all good now. You charged me twice today for last week.",
        "Thanks, my payment failed but it's fixed now?",
        "  I was charged twice, thanks for replying.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_question_before_historical_incident_is_not_confirmation():
    for text in (
        "Thanks, all good now? I was charged twice yesterday.",
        "Thanks, it's fixed? My payment failed earlier.",
        "Thanks, received my refund ? You charged me twice last week.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_completed_billing_outcomes_can_be_passive_or_first_person():
    for text in (
        "Thanks, I was charged twice yesterday but it was refunded.",
        "Thanks, I was charged twice but it has been refunded, thanks!",
        "Thanks, my payment failed but I fixed it.",
        "Thanks, my payment failed but it's fixed. Thanks!",
        "Thanks, my payment failed but I resolved it and everything works.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_a_resolution_does_not_cover_a_continuing_charge():
    for text in (
        "Thanks, I was charged twice but it's fixed, and now I'm charged every month.",
        "Thanks, my payment failed but I fixed it. Why am I being billed again?",
        "Thanks, I was charged twice but it was refunded?",
        "Thanks, I was charged twice but it was not refunded.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_only_an_adjacent_general_confirmation_can_resolve_a_past_incident():
    for text in (
        "Thanks, I got my refund, but I was charged twice yesterday.",
        "Thanks, my payment went through. I was charged twice yesterday.",
        "Thanks, all good now. My plan changed. My payment failed earlier.",
        "Thanks, all good now. My payment failed earlier and I need a refund.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_billing_resolution_allows_a_polite_signoff():
    for ending in ("thank you so much", "thanks for your help", "thanks again", "thank you very much"):
        text = f"Thanks, my payment failed but went through on retry. {ending}!"
        assert rule_based_intent(text) == ("other", False), text


def test_adjacent_confirmations_share_resolution_qualifiers():
    for confirmation in ("it's fixed for me", "all good today", "resolved, thanks", "fixed and working again"):
        text = f"Thanks, {confirmation}. I was charged twice yesterday."
        assert rule_based_intent(text) == ("other", False), text


def test_historical_billing_incidents_allow_specific_times():
    for date in ("yesterday morning", "yesterday evening", "earlier today", "earlier this week"):
        text = f"Thanks, all good now. My payment failed {date}."
        assert rule_based_intent(text) == ("other", False), text


def test_contracted_refunds_are_explicit_outcomes():
    for outcome in ("it's been refunded", "I've been refunded", "I’ve been refunded", "it’s been refunded"):
        text = f"Thanks, I was charged twice but {outcome}."
        assert rule_based_intent(text) == ("other", False), text


def test_polite_or_dated_context_does_not_hide_new_billing_issues():
    for text in (
        "Thanks, I was charged twice but it's been refunded?",
        "Thanks, my payment failed but it's fixed, thanks for your help. Why am I billed again?",
        "Thanks, all good now. My payment failed earlier today and I need a refund.",
        "Thanks, I’ve been refunded. I was charged twice yesterday morning.",
        "Thanks, it's fixed for me? My payment failed earlier today.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_a_stale_confirmation_cannot_clear_a_later_billing_incident():
    for text in (
        "Thanks, it was fixed last week. My payment failed yesterday.",
        "Thanks, resolved yesterday morning. I was charged twice yesterday evening.",
        "Thanks, all good earlier this week, but my payment failed earlier today.",
        "Thanks, sorted yesterday. My payment failed earlier.",
        "Thanks, it was fixed this morning. You charged me twice earlier today.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_newer_confirmation_or_explicit_outcome_can_resolve_a_past_incident():
    for text in (
        "Thanks, it's fixed this morning. My payment failed yesterday.",
        "Thanks, sorted just now. I was charged twice earlier today.",
        "Thanks, I was charged twice last week but received my refund yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_trailing_outcome_must_not_predate_the_new_billing_incident():
    for text in (
        "Thanks, my payment failed today. It went through yesterday.",
        "Thanks, you charged me again this morning. I got my refund last week.",
        "Thanks, my payment failed yesterday evening. It went through yesterday morning.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment failed yesterday. It went through today.",
        "Thanks, my payment failed yesterday morning. It went through yesterday evening.",
        "Thanks, my payment failed today but it went through on retry today.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_dated_confirmation_before_an_older_incident_in_the_message():
    for text in (
        "Thanks, fixed yesterday. My payment failed last week.",
        "Thanks, sorted today. I was charged twice earlier this week.",
        "Thanks, resolved yesterday evening. My payment failed yesterday morning.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_successful_payment_only_resolves_a_failed_payment():
    for text in (
        "Thanks, you charged me twice. My payment went through.",
        "Thanks, I was charged twice and my payment succeeded.",
        "Thanks, can I get a refund, my payment went through.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment has failed but it succeeded on retry.",
        "Thanks, you charged me twice. My payment went through but I got a refund.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_incident_time_can_follow_a_modifier_or_punctuation():
    for text in (
        "Thanks, my payment failed again today. It went through yesterday.",
        "Thanks, I was charged twice, this morning. I got my refund last week.",
        "Thanks, my payment failed on renewal earlier today but it succeeded yesterday.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment failed again yesterday. It went through today.",
        "Thanks, my payment failed. I checked today. It went through yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_earlier_this_week_precedes_same_day_times_in_either_clause_order():
    for when in ("today", "this morning", "earlier today", "earlier this morning"):
        stale = f"Thanks, my payment failed {when}. It went through earlier this week."
        assert rule_based_intent(stale) == ("billing_charge", True), stale
        newer = f"Thanks, resolved {when}. My payment failed earlier this week."
        assert rule_based_intent(newer) == ("other", False), newer


def test_payment_success_preserves_an_adjacent_explicit_resolution():
    for text in (
        "Thanks, I was charged twice but received my refund and my payment went through.",
        "Thanks, I was charged twice. It's fixed. My payment succeeded.",
        "Thanks, can I get a refund? I got my refund, and my payment went through.",
    ):
        assert rule_based_intent(text) == ("other", False), text

    for text in (
        "Thanks, I was charged twice today. I got my refund yesterday and my payment succeeded.",
        "Thanks, I was charged twice. It went through and my payment succeeded.",
        "Thanks, I was charged twice. It's fixed? My payment succeeded.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_incident_dates_exclude_invoice_periods_and_later_clauses():
    for text in (
        "Thanks, my payment failed for last week's invoice today. It went through yesterday.",
        "Thanks, my payment failed today for last week. It went through yesterday.",
        "Thanks, my payment failed at 9 a.m. today. It went through yesterday.",
        "Thanks, I was charged twice at 3 p.m. yesterday. I got my refund last week.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment failed, I checked today. It went through yesterday.",
        "Thanks, my payment failed for today's invoice yesterday. It went through yesterday.",
        "Thanks, my payment failed at 9 a.m. I checked today. It went through yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_refund_must_cover_the_latest_linked_billing_event():
    for text in (
        "Thanks, I was charged twice for today's renewal. I got a refund yesterday.",
        "Thanks, my payment failed for today. It went through yesterday.",
        "Thanks, my payment failed yesterday, and again today. It went through yesterday.",
        "Thanks, my payment failed, but only today. It succeeded last week.",
        "Thanks, my payment failed last week and today. It went through yesterday.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment failed yesterday, and I checked today. It went through yesterday.",
        "Thanks, my payment failed for yesterday's renewal. It went through today.",
        "Thanks, I was charged twice for today's invoice yesterday. I got a refund yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_check_and_notice_dates_do_not_redate_a_resolved_incident():
    for text in (
        "Thanks, my payment failed yesterday and I checked today. It went through yesterday.",
        "Thanks, I was charged twice last week but only noticed today. I got a refund yesterday.",
        "Thanks, my payment failed yesterday according to today's notice. It succeeded yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text

    text = "Thanks, my payment failed again today and I checked today. It went through yesterday."
    assert rule_based_intent(text) == ("billing_charge", True)


def test_observation_can_refer_to_a_newer_billing_period():
    for text in (
        "Thanks, my payment failed according to today's invoice. It succeeded yesterday.",
        "Thanks, I was charged twice and checked today’s renewal. I got my refund yesterday.",
        "Thanks, I was charged twice and I checked today's invoice. I got my refund yesterday.",
        "Thanks, I was charged twice but I noticed this morning’s payment. My refund arrived yesterday.",
        "Thanks, I never got my refund and I saw today's bill. My refund arrived yesterday.",
        "Thanks, I was charged twice and saw this morning's charge. I got a refund last week.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, my payment failed according to today's notice. It succeeded yesterday.",
        "Thanks, my payment failed according to yesterday's invoice. It succeeded today.",
        "Thanks, I was charged twice yesterday and I checked today's invoice. I got my refund yesterday.",
        "Thanks, I was charged twice and I checked today's notice. I got my refund yesterday.",
        "Thanks, I was charged twice and I checked my bank today. I got my refund yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_completed_retry_full_refund_and_resolution_close_billing_followups():
    for text in (
        "Thanks, my payment failed but then it went through on retry.",
        "Thanks, my payment failed, then it went through on retry.",
        "Thanks, I was charged twice but it was refunded in full.",
        "Thanks, I was charged twice and it has been resolved.",
        "Thanks, my payment failed but it’s been resolved now.",
    ):
        assert rule_based_intent(text) == ("other", False), text

    for text in (
        "Thanks, my payment failed but then it went through on retry?",
        "Thanks, I was charged twice but it was not refunded in full.",
        "Thanks, I was charged twice but it has been resolved?",
        "Thanks, I was charged twice but it was refunded in full. You charged me again.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_refund_status_distinguishes_receipt_from_an_open_question():
    for text in (
        "Thanks, I have not received the refund.",
        "Thanks where’s my refund?",
        "Thank you I’ve not received my refund.",
        "Thanks, I never got the refund. My new card shipped. It arrived.",
        "Thanks, my payment failed. It arrived.",
        "Thanks, where is my refund? I checked my bank. It arrived.",
        "Thanks, where is my refund? I checked my bank. My refund arrived?",
        "Thanks, I was charged twice today. Where is my refund? I checked. My refund arrived yesterday.",
        "Thanks, I didn't get my refund today. It arrived yesterday.",
        "Thanks, I didn’t get my refund.",
        "Thanks, my refund has not arrived yet.",
        "Thanks, where is my refund? My payment went through.",
        "Thanks, I never got my refund. Has it arrived?",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks for the refund!",
        "Thank you for explaining where my refund is.",
        "Thanks, I haven't received my refund yet, but it's fixed now.",
        "Thanks, where is my refund? I got it now.",
        "Thanks, where is my refund? I just got it.",
        "Thanks, where is my refund? I checked my bank. My refund arrived.",
        "Thanks, my refund hasn't arrived. I checked my bank and my refund has now arrived. Thank you!",
        "Thanks, my refund hasn't arrived. It has now arrived.",
        "Thanks, I never got the refund yesterday but it arrived today.",
        "Thanks, my refund hadn't arrived, but I received my refund.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_refund_question_keeps_the_date_of_the_unresolved_charge():
    for text in (
        "Thanks, I was charged twice today. Where is my refund? I got it yesterday.",
        "Thanks, I was charged twice today. My payment went through. Where is my refund? I got it yesterday.",
        "Thanks, I was charged twice today. Where is my refund? My refund has not arrived. I got it yesterday.",
        "Thanks, I was charged twice today. I got my refund yesterday. Where is my refund? I got it yesterday.",
        "Thanks, I was charged twice today. My refund has not arrived. I got my refund yesterday.",
        "Thanks, my payment failed today. Where is my refund? I received my refund last week.",
        "Thanks, I was charged twice this morning. Where is my refund? It arrived yesterday and my payment succeeded.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, I was charged twice yesterday. Where is my refund? I got it today.",
        "Thanks, I was charged twice today. It was refunded. Where is my refund? I got it yesterday.",
        "Thanks, where is my refund? It arrived today and my payment went through.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_explicit_receipt_with_auxiliary_or_adverb():
    for receipt in (
        "I just received my refund.", "I've now received the refund.",
        "I have finally got my refund.", "I’ve just gotten my refund.",
    ):
        text = f"Thanks, where is my refund? I checked my bank. {receipt}"
        assert rule_based_intent(text) == ("other", False), text
    for receipt in ("I have not received my refund.", "I just received my refund?"):
        text = f"Thanks, where is my refund? {receipt}"
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_explicit_receipt_cannot_predate_a_later_missing_refund():
    for status in (
        "My refund was missing today.", "It hadn't arrived today.",
        "Today my refund was missing.", "I hadn't received it this morning.",
    ):
        text = f"Thanks, where is my refund? {status} My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_refund_dates_distinguish_bank_checks_from_missing_reports():
    assert rule_based_intent(
        "Thanks, I never got my refund at 9 a.m. today. My refund arrived yesterday."
    ) == ("billing_charge", True)
    assert rule_based_intent(
        "Thanks, I didn't get my refund last week after checking with the bank today. My refund arrived yesterday."
    ) == ("other", False)
    for context in ("I checked my bank today", "I called the bank today", "I looked again this morning"):
        text = f"Thanks, I never got my refund last week and {context}. My refund arrived yesterday."
        assert rule_based_intent(text) == ("other", False), text
        text = f"Thanks, I never got my refund today and {context}. My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_new_billing_reports_after_conjunctions_keep_their_dates():
    for report in (
        "and I never got it today", "and I didn't get my refund today",
        "but I did not get it today", "when my payment failed today",
        "after I was charged again today", "while I was charged twice today",
        "and you charged me again this morning", "but I was charged again today",
    ):
        text = f"Thanks, I never got my refund last week {report}. My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False), text


def test_unrelated_delivery_does_not_date_an_explicit_refund_receipt():
    for delivery in (
        "My card shipped. It hadn't arrived today.",
        "My package shipped. I hadn't received it today.",
        "My new card was mailed and it was missing today.",
    ):
        text = f"Thanks, where is my refund? {delivery} My refund arrived yesterday."
        assert rule_based_intent(text) == ("other", False), text
        explicit = f"Thanks, where is my refund? {delivery} My refund was missing today. My refund arrived yesterday."
        assert rule_based_intent(explicit) == ("billing_charge", True), explicit


def test_refund_remains_the_subject_across_billing_context():
    for context in (
        "I checked my bank.", "I called support.", "I was charged twice last week.",
        "I looked again and", "I checked my card statement.",
        "My parcel shipped. I called about my refund.",
    ):
        text = f"Thanks, where is my refund? {context} It hadn't arrived today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False), text


def test_bank_check_does_not_turn_a_delivery_back_into_a_refund():
    for context in (
        "My parcel shipped. I called support.", "My replacement card was mailed last week.",
        "My package shipped yesterday and I checked today.", "My order was dispatched.",
    ):
        text = f"Thanks, where is my refund? {context} It hadn't arrived today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("other", False), text


def test_refund_delivery_is_not_a_separate_shipment():
    for label in ("refund delivery", "refund package", "refund shipment", "refund's delivery"):
        for report in (
            f"Where is my refund? I checked the {label}. It hadn't arrived today.",
            f"Where is my {label}? It had not arrived today.",
            f"Where is my refund? My {label} was missing today.",
        ):
            text = f"Thanks, {report} My refund arrived yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False), text


def test_subject_changes_after_a_missing_report_are_read_in_order():
    for separator in (", then ", " before ", " and then "):
        text = (
            f"Thanks, where is my refund? It was missing last week{separator}my parcel shipped. "
            "It hadn't arrived today. My refund arrived yesterday."
        )
        assert rule_based_intent(text) == ("other", False), text
        text = (
            f"Thanks, where is my refund? My parcel shipped. It was missing last week{separator}"
            "my refund was missing today. My refund arrived yesterday."
        )
        assert rule_based_intent(text) == ("billing_charge", True), text
        dated_first = text.replace("my refund was missing today", "today my refund was missing")
        assert rule_based_intent(dated_first) == ("billing_charge", True), dated_first


def test_missing_receipt_preserves_a_compound_refund_subject():
    for label in ("refund package", "refund shipment", "refund delivery", "refund parcel"):
        text = (
            f"Thanks, where is my refund? I checked my bank and I hadn't received my {label}. "
            "It was missing today. My refund arrived yesterday."
        )
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False), text


def test_later_report_keeps_its_leading_date_in_the_same_sentence():
    for report in (
        "I called about my refund, today it was missing.",
        "My parcel shipped, today my refund was missing.",
        "My parcel shipped, this morning, my refund was missing.",
        "I checked on my refund, today, I never received my refund.",
        "I checked on my refund and then today, I never received my refund.",
        "Today, my refund has not arrived. Where is my refund?",
        "I called about my refund and as of today it was missing.",
    ):
        text = f"Thanks, where is my refund? {report} My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False), text


def test_check_time_after_invoice_is_not_a_new_charge_date():
    for wording in ("I checked", "I reviewed", "I noticed", "I saw"):
        for charge in ("I was charged twice", "I was charged twice last week"):
            text = f"Thanks, {charge} and {wording} last week's invoice today. I got my refund yesterday."
            assert rule_based_intent(text) == ("other", False), text
        text = f"Thanks, I was charged twice and {wording} today's invoice just now. I got my refund yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        text = f"Thanks, I was charged twice and {wording} today's invoice just now. I got my refund today."
        assert rule_based_intent(text) == ("other", False), text
    text = "Thanks, I was charged twice and I checked last week's invoice yesterday and again today. I got my refund yesterday."
    assert rule_based_intent(text) == ("billing_charge", True)


def test_card_qualifier_preserves_charge_date():
    for card in ("new card", "replacement card"):
        text = f"Thanks, I was charged twice on my {card} today. I got my refund yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("refund yesterday", "refund today")) == ("other", False), text


def test_past_missing_receipt_can_end_with_an_explicit_until_date():
    for text in (
        "Thanks, I had not received my refund until today.",
        "Thanks, I hadn't received my refund until yesterday. Thank you!",
        "Thanks, I didn't get my refund until this morning.",
    ):
        assert rule_based_intent(text) == ("other", False), text
    for text in (
        "Thanks, I haven't received my refund until today.",
        "Thanks, I had not received my refund until today?",
        "Thanks, I had not received my refund until today. I was charged again.",
        "Thanks, I was charged twice today. I hadn't received my refund until yesterday.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_historical_confirmation_checks_dates_in_either_position():
    for report in ("I was charged twice", "my payment failed", "you charged me again"):
        for historical in (f"Yesterday {report}", f"Yesterday, {report}", f"{report} yesterday"):
            assert rule_based_intent(f"Thanks, it's fixed today. {historical}.") == ("other", False)
            assert rule_based_intent(f"Thanks, fixed last week. {historical}.") == ("billing_charge", True)


def test_report_dates_survive_context_and_unrelated_pronouns():
    for text in (
        "Thanks, where is my refund? Today after work it hadn't arrived. My refund arrived yesterday.",
        "Thanks, where is my refund? My parcel shipped and I was charged twice today it was missing yesterday. My refund arrived yesterday.",
        "Thanks, I was charged twice and I checked yesterday's invoice, today after work my payment failed. I got my refund yesterday.",
        "Thanks, my payment failed and I checked yesterday's invoice, today after work my payment failed. It went through yesterday.",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_order_qualifier_keeps_the_billing_date_but_not_a_separate_delivery_date():
    for incident, outcome in (
        ("I was charged twice", "I got my refund"),
        ("my payment failed", "It went through"),
    ):
        for item in ("for my order", "on the order", "for delivery", "for my parcel", "for my order delivery"):
            report = f"Thanks, {incident} {item}"
            assert rule_based_intent(f"{report} today. {outcome} yesterday.") == ("billing_charge", True)
            assert rule_based_intent(f"{report} today. {outcome} today.") == ("other", False)
            separate = f"{report} last week, but my package shipped today. {outcome} yesterday."
            assert rule_based_intent(separate) == ("other", False)
    text = "Thanks, I was charged twice for my order yesterday. It was missing today. My refund arrived yesterday."
    assert rule_based_intent(text) == ("other", False)


def test_a_historical_payment_retry_does_not_clear_a_newer_charge():
    for link in ("and", "but", "then"):
        text = f"Thanks, I was charged twice today {link} yesterday my payment failed. It went through yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
    text = "Thanks, I was charged twice today. I got my refund today. Yesterday my payment failed. It went through yesterday."
    assert rule_based_intent(text) == ("other", False)


def test_renewal_times_date_the_transaction():
    for report, result in (("I was charged twice", "I got my refund"), ("my payment failed", "It went through")):
        for timing in (
            "when I renewed", "when my subscription renewed", "when I renewed my plan",
            "after I renewed", "after my subscription renewed", "while I tried to renew",
        ):
            text = f"Thanks, {report} {timing} today. {result} yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace("today", "last week")) == ("other", False), text


def test_order_context_distinguishes_observations_from_the_refund_subject():
    for context in ("and waited for my order", "while waiting for delivery", "and checked on my order"):
        text = f"Thanks, I was charged twice last week {context} today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("other", False), text
    for order in ("order 123", "my order", "the order"):
        text = f"Thanks, where is my refund for {order}? It was missing today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_separate_renewals_and_independent_closers_do_not_reopen_charges():
    for text in (
        "Thanks, I was charged twice last week and I renewed today. My refund arrived yesterday.",
        "Thanks, I was charged twice today. I got my refund today and yesterday my payment failed. It went through yesterday.",
    ):
        assert rule_based_intent(text) == ("other", False), text
    text = "Thanks, where is my refund? I checked on my refund for order 123. It was missing today. My refund arrived yesterday."
    assert rule_based_intent(text) == ("billing_charge", True)


def test_order_qualifiers_keep_dates_across_billing_details():
    for report, outcome in (("I was charged twice", "I got my refund"), ("my payment failed", "It went through")):
        for details in (
            "on my card for my order", "by mistake for the order", "for shipping on my order",
            "last week and again for delivery", "on my replacement card for order 123",
        ):
            text = f"Thanks, {report} {details} today. {outcome} yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace("today", "yesterday")) == ("other", False), text
        for observation in ("checking on my order", "then checked on my order", "while waiting for delivery"):
            text = f"Thanks, {report} last week {observation} today. {outcome} yesterday."
            assert rule_based_intent(text) == ("other", False), text


def test_a_newer_card_charge_survives_an_older_refund():
    for charge in (
        "my card was charged again", "my debit card got charged twice",
        "my credit card has been charged again", "my bank account was charged twice",
        "you charged my card again",
    ):
        for prefix in ("Thanks, ", "Thanks, I was charged twice last week and ", "Thanks, where is my refund? "):
            text = f"{prefix}{charge} today. I got my refund yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace("refund yesterday", "refund today")) == ("other", False), text
    for unrelated in ("my card was mailed", "my replacement card was shipped", "my phone was charged again"):
        text = f"Thanks, I was charged twice last week and {unrelated} today. I got my refund yesterday."
        assert rule_based_intent(text) == ("other", False), text


def test_compound_card_names_distinguish_charges_from_delivery_requests():
    for card in ("new debit card", "replacement credit card", "replacement card", "new credit card"):
        charge = f"Thanks, my {card} was charged twice today. I got my refund yesterday."
        assert rule_based_intent(charge) == ("billing_charge", True), charge
        for action in ("ordered", "requested", "asked for", "applied for"):
            text = f"Thanks, I was charged twice last week. I {action} a {card}. It has not arrived today. I got my refund yesterday."
            assert rule_based_intent(text) == ("other", False), text
            explicit = text.replace("It has", "My refund has")
            assert rule_based_intent(explicit) == ("billing_charge", True), explicit
    text = "Thanks, where is my refund? I checked my debit card. It has not arrived today. My refund arrived yesterday."
    assert rule_based_intent(text) == ("billing_charge", True)


def test_a_resolved_payment_does_not_hide_an_unresolved_charge():
    text = "Thanks, I was charged twice today. My payment failed last week but it went through last week. Where is my refund? I got it yesterday."
    assert rule_based_intent(text) == ("billing_charge", True)
    assert rule_based_intent(text.replace("got it yesterday", "got it today")) == ("other", False)


def test_separate_receipt_and_retry_dates_resolve_their_own_incidents():
    for status in ("My refund arrived", "I got it", "I received my refund"):
        text = f"Thanks, my payment failed today. Where is my refund? {status} yesterday and my payment went through today."
        assert rule_based_intent(text) == ("other", False), text
        assert rule_based_intent(text.replace("through today", "through")) == ("billing_charge", True)
        assert rule_based_intent(text.replace("through today", "through last week")) == ("billing_charge", True)
        assert rule_based_intent(text.replace("my payment failed", "I was charged twice")) == ("billing_charge", True)
        assert rule_based_intent(text.replace("Where is", "Today where is")) == ("billing_charge", True)


def test_historical_resolution_still_checks_the_newer_charge():
    for historical in ("Last week my payment failed", "My payment failed last week"):
        text = f"Thanks, I was charged twice today. It was fixed yesterday. {historical}."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("fixed yesterday", "fixed today")) == ("other", False)


def test_an_intervening_refund_dates_the_charge_independently_of_a_later_retry():
    for receipt in ("I got it", "My refund arrived", "I received my refund"):
        text = f"Thanks, I was charged twice today. Where is my refund? {receipt} today. My payment failed yesterday. It went through yesterday."
        assert rule_based_intent(text) == ("other", False), text
        stale = f"Thanks, I was charged twice today. Where is my refund? {receipt} yesterday. My payment failed today. It went through today."
        assert rule_based_intent(stale) == ("billing_charge", True), stale


def test_payment_retries_cannot_reverse_duplicate_charges():
    for retry in ("It went through", "It went through today", "My payment succeeded today"):
        text = f"Thanks, I was charged twice yesterday and today my payment failed. {retry}."
        assert rule_based_intent(text) == ("billing_charge", True), text
        refunded = text.replace("and today", ". I got my refund yesterday. Today")
        assert rule_based_intent(refunded) == ("other", False), refunded


def test_intervening_receipts_do_not_redate_payment_resolutions():
    for receipt in ("I got it", "My refund arrived"):
        text = f"Thanks, my payment failed today. Where is my refund? {receipt} today. I was charged twice last week. It was fixed yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("fixed yesterday", "fixed today")) == ("other", False)


def test_polite_openings_without_commas_preserve_billing_chronology():
    for opening in ("Thanks ", "Thank you ", "Thanks — ", "Thank you–", "Thanks\n"):
        history = "I was charged twice today. My payment failed last week but it went through last week."
        text = f"{opening}{history} Where is my refund? I got it yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("it yesterday", "it today")) == ("other", False)
        resolved = f"{opening}it's fixed today. Yesterday I was charged twice."
        assert rule_based_intent(resolved) == ("other", False), resolved
        assert rule_based_intent(f"{opening}where is my refund?") == ("billing_charge", True)
        assert rule_based_intent(f"{opening}for the refund!") == ("other", False)


def test_recurrence_pronouns_keep_the_later_transaction_date():
    for report, outcome in (("I was charged twice", "I got my refund"), ("my payment failed", "It went through")):
        for recurrence in ("and it happened again today", "but today it happened again", ". It happened again today"):
            text = f"Thanks, {report} yesterday {recurrence}. {outcome} yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace(f"{outcome} yesterday", f"{outcome} today")) == ("other", False)
    text = "Thanks, I was charged twice last week. My delivery was delayed and it happened again today. I got my refund yesterday."
    assert rule_based_intent(text) == ("other", False)


def test_a_preceding_confirmation_can_close_an_earlier_historical_report():
    for historical in ("My payment failed yesterday", "Yesterday my payment failed"):
        text = f"Thanks, it's fixed today. {historical}. I was charged twice last week but I got my refund last week."
        assert rule_based_intent(text) == ("other", False), text
        assert rule_based_intent(text.replace("fixed today", "fixed last week")) == ("billing_charge", True)
        assert rule_based_intent(text.replace("twice last week", "twice today")) == ("billing_charge", True)


def test_a_recurrence_keeps_the_subject_of_an_order_qualifier():
    for report in ("where is my refund?", "my refund has not arrived.", "where is my refund? I checked my refund."):
        text = f"Thanks, {report} It happened again for my order. It was missing today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("arrived yesterday", "arrived today")) == ("other", False)
    for report in ("I was charged twice yesterday.", "where is my refund? My package was delayed."):
        text = f"Thanks, {report} It happened again for my order. It was missing today. My refund arrived yesterday."
        assert rule_based_intent(text) == ("other", False), text


def test_a_later_renewal_does_not_redate_a_resolved_incident():
    for report, outcome in (("I was charged twice", "I got my refund"), ("my payment failed", "It went through")):
        for renewal in ("I renewed", "my subscription renewed", "I tried to renew"):
            text = f"Thanks, {report} last week before {renewal} today. {outcome} yesterday."
            assert rule_based_intent(text) == ("other", False), text
            stale = f"Thanks, {report} yesterday before {renewal} today. {outcome} last week."
            assert rule_based_intent(stale) == ("billing_charge", True), stale


def test_a_later_billing_report_keeps_its_own_date():
    for report in ("I was billed again", "you billed me twice", "my account was billed again", "I got charged again"):
        text = f"Thanks, I was charged twice last week and {report} today. I got my refund yesterday."
        assert rule_based_intent(text) == ("billing_charge", True), text
        assert rule_based_intent(text.replace("refund yesterday", "refund today")) == ("other", False)
    text = "Thanks, I was charged twice last week and I checked my bill today. I got my refund yesterday."
    assert rule_based_intent(text) == ("other", False)


def test_billing_whitespace_handling_does_not_hide_unrelated_reports():
    assert rule_based_intent("Thank  you, the app crashes") == ("playback_bug", True)


def test_leading_incident_dates_take_priority_over_invoice_periods():
    for report, resolution in (
        ("I was charged twice for today's invoice", "I got my refund yesterday."),
        ("my payment failed for today's invoice", "It went through yesterday."),
        ("I was charged twice and I checked today's invoice", "My refund arrived yesterday."),
    ):
        for date in ("yesterday", "yesterday,", "last week"):
            text = f"Thanks, {date} {report}. {resolution}"
            assert rule_based_intent(text) == ("other", False), text
        for date in ("", "today "):
            text = f"Thanks, {date}{report}. {resolution}"
            assert rule_based_intent(text) == ("billing_charge", True), text


def test_leading_date_applies_only_to_its_own_billing_report():
    opening = "Thanks, yesterday I was charged twice for today's invoice."
    for tail in (
        "Where is my refund? It arrived yesterday.",
        "My payment failed today. I got my refund yesterday. My payment succeeded today.",
    ):
        assert rule_based_intent(f"{opening} {tail}") == ("other", False), tail
    repeated = f"{opening} It happened again today. My refund arrived yesterday."
    assert rule_based_intent(repeated) == ("billing_charge", True)


def test_intervening_retry_keeps_its_date_after_a_separate_charge_is_resolved():
    for receipt in ("My refund arrived", "I received my refund", "I got it"):
        for retry in ("my payment went through", "my payment succeeded", "it went through on retry"):
            opening = f"Thanks, my payment failed today. Where is my refund? {receipt} yesterday and {retry}"
            text = f"{opening} today. I was charged twice last week. I got my refund last week."
            assert rule_based_intent(text) == ("other", False), text
            stale = f"{opening} yesterday. I was charged twice last week. I got my refund today."
            assert rule_based_intent(stale) == ("billing_charge", True), stale
            charge = text.replace("my payment failed", "I was charged twice")
            assert rule_based_intent(charge) == ("billing_charge", True), charge


def test_undated_retry_uses_the_same_context_before_a_historical_charge():
    for qualifier in ("", " for me"):
        text = f"Thanks, my payment failed today. Where is my refund? My refund arrived yesterday and it went through{qualifier}."
        historical = " I was charged twice last week. I got my refund today."
        assert rule_based_intent(text + historical) == ("billing_charge", True)
        current = text.replace("arrived yesterday", "arrived today")
        assert rule_based_intent(current + historical.replace("today", "last week")) == ("other", False)


def test_payment_actions_and_subscription_packages_date_the_incident():
    for report, result in (("I was charged twice", "I got my refund"), ("my payment failed", "It went through")):
        for detail in (
            "when my payment went through", "after the payment succeeded", "when my payment was processed",
            "when I paid", "when I tried to pay", "while I was trying to pay",
            "when I upgraded my plan using account settings", "when I upgraded my subscription by changing settings",
            "when I started a Family plan in London", "when I upgraded my plan in settings",
            "when I upgraded to Family through the app", "when I upgraded my plan from account settings",
            "when I upgraded my plan through the website", "when I started my subscription for the first time",
            "when I upgraded my Premium package in the app", "when I signed up for Spotify via a partner",
            "after I subscribed to the Family plan from my phone", "when I upgraded to Premium through the app",
            "when I subscribed", "when I upgraded", "after I subscribed to Spotify Premium",
            "when I upgraded my plan to Premium", "while I was subscribing",
            "when I subscribed to Spotify", "when I upgraded my Premium Family plan",
            "when I signed up for Spotify", "when I upgraded my account to Premium",
            "when I upgraded my Spotify account", "when I subscribed to Spotify on my phone",
            "when I upgraded my Premium package", "when I upgraded to a Family package",
            "when I subscribed to Spotify Premium with my card", "when I subscribed again",
            "when I signed up for a monthly plan", "when I upgraded my annual subscription",
            "when I upgraded to Premium using PayPal", "when I started my Premium subscription",
            "when I tried to upgrade", "after I signed up for Premium", "when I started my subscription",
            "after I made a payment", "for my Premium package", "on the family package",
            "for my subscription package", "when I paid for my Premium Family package",
        ):
            text = f"Thanks, {report} {detail} today. {result} yesterday."
            assert rule_based_intent(text) == ("billing_charge", True), text
            assert rule_based_intent(text.replace("today", "last week")) == ("other", False), text
            assert rule_based_intent(text.replace("yesterday", "today")) == ("other", False), text


def test_unrelated_payment_or_delivery_does_not_redate_an_older_charge():
    for detail in (
        "before my payment went through", "and the payment succeeded",
        "before I paid", "and I tried to pay", "while I waited for my package",
        "and my package shipped", "when I checked on my family package",
        "before I subscribed", "and I upgraded", "when I upgraded my phone",
        "when I subscribed to a newsletter", "when I signed up for yoga",
        "when I upgraded the Spotify app", "when I upgraded my family computer",
        "when I signed up for a monthly newsletter", "when I upgraded my browser",
        "when I upgraded Spotify", "when I upgraded Spotify to the latest version",
        "when I upgraded Spotify on my phone", "after I started Spotify",
        "when I upgraded my account settings", "when I started my account deletion",
        "while I was upgrading my Spotify account settings", "when I upgraded my package manager",
        "when I started my subscription cancellation",
        "when I upgraded my student laptop", "when I started my Premium subscription cancellation",
        "when I upgraded my plan settings", "when I upgraded my Spotify account’s settings",
        "when I started my subscription cancellations", "when I upgraded my Premium plan privacy settings",
        "when I started my subscription renewal cancellation", "when I started a family in London",
        "when I started a family through adoption", "when I started a duo with my friend",
    ):
        text = f"Thanks, I was charged twice last week {detail} today. I got my refund yesterday."
        assert rule_based_intent(text) == ("other", False), text


def test_repeated_payment_failures_keep_their_retry_before_an_unrelated_refund():
    for retry in ("it went through", "my payment succeeded", "it went through on retry"):
        text = f"Thanks, my payment failed yesterday. My payment failed again today but {retry} today."
        history = " I was charged twice last week. I got my refund last week."
        assert rule_based_intent(text) == ("other", False)
        assert rule_based_intent(text + history) == ("other", False)
        stale = text.replace(f"{retry} today", f"{retry} last week")
        assert rule_based_intent(stale + history) == ("billing_charge", True)
        separate = text.replace("my payment failed yesterday", "I was charged twice yesterday")
        assert rule_based_intent(separate + history) == ("billing_charge", True)
        earlier = f"Thanks, my payment failed today. My payment failed again yesterday but {retry} yesterday."
        assert rule_based_intent(earlier + " I was charged twice today. I got my refund today.") == ("billing_charge", True)


def test_settled_reports_retain_the_latest_compatible_resolution():
    for report, outcome in (("I was charged twice", "I got my refund"), ("my payment failed", "it went through")):
        for first, second in (("today", "last week"), ("last week", "today")):
            text = (
                f"Thanks, {report} yesterday. {report} {first} but {outcome} {first}. "
                f"{report} {second}. {outcome} {second}."
            )
            assert rule_based_intent(text) == ("other", False), text
            stale = text.replace("yesterday", "just now")
            assert rule_based_intent(stale) == ("billing_charge", True), stale


def test_intervening_refund_can_settle_a_charge_before_a_separate_retry():
    text = (
        "Thanks, I was charged twice yesterday. I was charged twice today but I got my refund today. "
        "My payment failed last week. It went through last week."
    )
    assert rule_based_intent(text) == ("other", False)
    assert rule_based_intent(text.replace("twice yesterday", "twice just now")) == ("billing_charge", True)


def test_general_resolutions_keep_the_latest_date_for_failed_payments():
    for confirmation in ("it's fixed", "it was resolved", "all good", "I fixed it", "I resolved it"):
        first = "Thanks, my payment failed yesterday."
        recent = f"My payment failed today but {confirmation} today."
        historical = "My payment failed last week. It was fixed last week."
        for reports in ((recent, historical), (historical, recent)):
            text = " ".join((first, *reports))
            assert rule_based_intent(text) == ("other", False), text
            assert rule_based_intent(text.replace("yesterday", "just now")) == ("billing_charge", True), text


def test_general_resolutions_do_not_override_an_explicit_retry_or_inherit_a_receipt():
    first = "Thanks, my payment failed today."
    general = "My payment failed today but it's fixed today."
    retry = "My payment failed yesterday. It went through yesterday."
    receipt = "I was charged twice today. I received my refund today."
    for reports in ((general, retry), (retry, general), (receipt, "My payment failed yesterday. It was fixed yesterday.")):
        text = " ".join((first, *reports))
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_undated_general_confirmation_does_not_erase_a_known_payment_date():
    for suffix in ("", " for me"):
        text = (
            f"Thanks, my payment failed today. My payment failed last week but it's fixed{suffix}. "
            "My payment failed yesterday. It was fixed yesterday."
        )
        assert rule_based_intent(text) == ("billing_charge", True), text


def test_earlier_dated_report_does_not_replace_a_later_undated_resolution():
    for report, outcome in (
        ("I was charged twice", "I got my refund"),
        ("my payment failed", "it went through"),
        ("my payment failed", "it's fixed"),
    ):
        for suffix in ("", " for me"):
            text = (
                f"Thanks, {report} today. {report} last week but {outcome} last week. "
                f"{report} today but {outcome}{suffix}."
            )
            assert rule_based_intent(text) == ("other", False), text


def test_refund_status_accepts_yet_before_the_verb_without_losing_the_receipt_date():
    for text in (
        "Thanks, I have not yet received my refund.",
        "Thank you, I haven’t yet gotten the refund.",
        "Thanks, my refund has not yet arrived.",
        "Thanks, my refund hasn't yet arrived today. It arrived yesterday.",
        "Thanks, I've not yet received my refund. It arrived?",
    ):
        assert rule_based_intent(text) == ("billing_charge", True), text

    for text in (
        "Thanks, I haven't yet received my refund. It arrived today.",
        "Thanks, I have not yet received my refund, but now it’s fixed.",
        "Thank you, my refund has not yet arrived, but I just got it.",
    ):
        assert rule_based_intent(text) == ("other", False), text


def test_successful_retry_and_refund_keep_their_dates_in_either_order():
    history = " My payment failed last week. It went through last week."
    for first, second in (("today", "yesterday"), ("yesterday", "today")):
        retry = f"It went through {first}"
        receipt = f"I got my refund {second}"
        for pair in (f"{retry} and {receipt}", f"{receipt} and {retry}"):
            for report, date in (("my payment failed", first), ("I was charged twice", second)):
                text = f"Thanks, {report} today. {pair}."
                expected = ("other", False) if date == "today" else ("billing_charge", True)
                assert rule_based_intent(text) == expected, text
                assert rule_based_intent(text + history) == expected, text


def test_short_refund_receipt_accepts_only_an_adjacent_payment_retry():
    question = "Thanks, my payment failed today. Where is my refund?"
    for receipt in ("I got it", "it arrived", "I just received it"):
        for day in ("today", "yesterday"):
            retry = f"My payment succeeded {day}"
            expected = ("other", False) if day == "today" else ("billing_charge", True)
            for pair in (f"{retry} and {receipt} today", f"{receipt} today and {retry}"):
                text = f"{question} {pair}."
                assert rule_based_intent(text) == expected, text
                history = " I was charged twice last week. I got my refund last week."
                assert rule_based_intent(text + history) == expected, text

        for prefix in ("I checked my bank. My payment succeeded", "My payment succeeded. I ordered a book"):
            text = f"{question} {prefix} and {receipt}."
            assert rule_based_intent(text) == ("billing_charge", True), text


def test_general_confirmation_after_a_retry_preserves_the_retry_date():
    for retry in ("it went through", "my payment succeeded"):
        for confirmation in ("it's fixed", "I resolved it"):
            for day in ("today", "last week"):
                text = (
                    "Thanks, my payment failed yesterday. "
                    f"My payment failed {day} but {retry} {day} and {confirmation} today. "
                    "My payment failed last week. It went through last week."
                )
                expected = ("other", False) if day == "today" else ("billing_charge", True)
                assert rule_based_intent(text) == expected, text


def test_stale_retry_can_be_followed_by_a_current_payment_fix():
    for retry in ("it went through", "my payment succeeded"):
        for confirmation in ("it's fixed", "I resolved it"):
            text = f"My payment failed today. {retry} last week and {confirmation} today."
            for prefix in ("Thanks, ", "Thanks, my payment failed yesterday. "):
                assert rule_based_intent(prefix + text) == ("other", False), text
                stale = text.replace(f"{confirmation} today", f"{confirmation} yesterday")
                assert rule_based_intent(prefix + stale) == ("billing_charge", True), stale
                receipt = text.replace(confirmation, "I got my refund")
                assert rule_based_intent(prefix + receipt) == ("billing_charge", True), receipt


def test_stale_retry_does_not_give_a_general_confirmation_retry_priority():
    current = "My payment failed today. It's fixed today."
    for retry in ("it went through", "my payment succeeded"):
        history = f"My payment failed yesterday. {retry} last week and it's fixed yesterday."
        for pair in ((current, history), (history, current)):
            reports = " ".join(pair)
            assert rule_based_intent(f"Thanks, my payment failed today. {reports}") == ("other", False)
            assert rule_based_intent(f"Thanks, my payment failed just now. {reports}") == ("billing_charge", True)

        for suffix in ("", " for me"):
            earlier = history.replace("fixed yesterday", f"fixed{suffix}")
            text = f"Thanks, my payment failed just now. {earlier} {current}"
            assert rule_based_intent(text) == ("billing_charge", True), text


def test_newer_refund_does_not_redate_an_older_payment_confirmation():
    charge = "I was charged twice last week. I got my refund today."
    for retry in ("", "It went through last week and "):
        for confirmation in ("it's fixed", "I resolved it"):
            payment = f"My payment failed yesterday. {retry}{confirmation} yesterday."
            for pair in ((charge, payment), (payment, charge)):
                text = "Thanks, my payment failed today. " + " ".join(pair)
                assert rule_based_intent(text) == ("billing_charge", True), text
                current = text.replace(f"{confirmation} yesterday", f"{confirmation} today")
                assert rule_based_intent(current) == ("other", False), current


def test_neutral_bank_check_does_not_hide_a_settlement_before_another_report():
    for report, fix, history in (
        ("my payment failed", "it went through", "I was charged twice last week. I got my refund last week."),
        ("I was charged twice", "I received my refund", "My payment failed last week. It went through last week."),
    ):
        for context in ("I checked my bank", "I checked my card statement today", "I called support"):
            prefix = f"Thanks, {report} yesterday but {fix}"
            assert rule_based_intent(f"{prefix} today. {context}. {history}") == ("other", False)
            for suffix in ("last week.", "today?", "today. It failed again today."):
                text = f"{prefix} {suffix} {context}. {history}"
                assert rule_based_intent(text) == ("billing_charge", True), text


def test_successful_retry_survives_multiple_trailing_confirmations():
    history = " My payment failed last week. It went through last week."
    for suffix in (
        ". I got my refund yesterday. All good yesterday.",
        " and it's fixed yesterday. I received my refund yesterday. Thanks!",
        ". It was resolved yesterday. My refund arrived yesterday. All good yesterday.",
    ):
        text = f"Thanks, my payment failed today. It went through today{suffix}"
        for tail in ("", history):
            assert rule_based_intent(text + tail) == ("other", False), text
            stale = text.replace("through today", "through last week")
            assert rule_based_intent(stale + tail) == ("billing_charge", True), stale
            question = text.replace("through today", "through today?")
            assert rule_based_intent(question + tail) == ("billing_charge", True), question


def test_multiple_retries_cannot_replace_or_hide_a_refund_date():
    tail = " It went through yesterday. My payment succeeded today."
    current = "Thanks, I was charged twice today. I got my refund today."
    assert rule_based_intent(current + tail) == ("other", False)
    assert rule_based_intent(current.replace("refund today", "refund yesterday") + tail) == ("billing_charge", True)
    assert rule_based_intent(current + " It failed again today." + tail) == ("billing_charge", True)
