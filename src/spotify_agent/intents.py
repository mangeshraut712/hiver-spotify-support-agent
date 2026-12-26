"""Intent taxonomy for SpotifyCares Twitter support."""

from __future__ import annotations

import re

# Locked after exploratory review of SpotifyCares customer messages.
INTENTS: tuple[str, ...] = (
    "billing_charge",
    "cancel_premium",
    "login_access",
    "playback_bug",
    "family_duo_plan",
    "account_security",
    "feature_howto",
    "other",
)

INTENT_DESCRIPTIONS: dict[str, str] = {
    "billing_charge": "Unexpected charges, refunds, failed payments, pricing disputes.",
    "cancel_premium": "Cancel Premium, stop subscription, still charged after cancel.",
    "login_access": "Can't log in, password reset, wrong account, Facebook/Apple login.",
    "playback_bug": "App won't play, buffering, downloads failing, device/platform glitches.",
    "family_duo_plan": "Family/Duo invites, household verification, plan member issues.",
    "account_security": "Hacked account, unauthorized activity, stolen credentials.",
    "feature_howto": "How to use a feature, playlists, offline mode, settings tips.",
    "other": "Unclear, off-topic, praise/complaint without actionable ask, or multi-issue muddle.",
}

# Keyword hints used for stratified sampling and the simple baseline.
INTENT_KEYWORDS: dict[str, list[str]] = {
    "billing_charge": [
        "charge",
        "charged",
        "charges",
        "charging",
        "billing",
        "refund",
        "payment",
        "receipt",
        "money",
        "invoice",
        "price",
        "subscription fee",
    ],
    "cancel_premium": [
        "cancel",
        "cancelled",
        "canceled",
        "unsubscribe",
        "stop premium",
        "end subscription",
    ],
    "login_access": [
        "login",
        "log in",
        "password",
        "can't sign",
        "cannot sign",
        "locked out",
        "password reset",
        "reset password",
        "reset my pw",
        "facebook",
        "apple id",
    ],
    "playback_bug": [
        "won't play",
        "cant play",
        "can't play",
        "not playing",
        "buffering",
        "crash",
        "freezing",
        "download",
        "offline",
        "glitch",
        "bug",
        "cutting out",
        "cuts out",
        "no sound",
        "battery drain",
        "draining battery",
    ],
    "family_duo_plan": [
        "family",
        "duo plan",
        "duo account",
        "premium duo",
        "spotify duo",
        "household",
        "invite",
        "plan member",
        "premium family",
        "family plan",
        "family account",
        "family premium",
        "pff",
        "add my family",
        "family member",
    ],
    "account_security": [
        "hacked",
        "hacker",
        "hacking",
        "stolen",
        "unauthorized",
        "compromised",
        "someone else",
        "fraud",
    ],
    "feature_howto": [
        "how do i",
        "how to",
        "where can i",
        "playlist",
        "shuffle",
        "lyrics",
        "podcast",
        "settings",
    ],
    "other": [],
}

ESCALATE_KEYWORDS: list[str] = [
    "refund",
    "hacked",
    "stolen",
    "unauthorized",
    "charged twice",
    "lawyer",
    "fraud",
    "scam",
    "disabled",
    "banned",
    "still charged",
    "money back",
    "credit card",
    "csrf",
    "password",
]


def _contains_keyword(text: str, keyword: str) -> bool:
    """Match a keyword at both token boundaries so ``charge`` does not hit ``charger`` or ``shack``."""
    # Optional es/s so "playlist" still hits "playlists" and "refund" still hits
    # "refunds", without letting "charge" match "charger".
    pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?:es|s)?(?![a-z0-9])"
    return re.search(pattern, text) is not None


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "`": "'"})


def _fold_apostrophes(text: str) -> str:
    """Phone keyboards type curly apostrophes; the rules below match ASCII ones."""
    return text.translate(_APOSTROPHES)


def keyword_intent(text: str) -> str:
    """Return the first matching intent by keyword priority, else other."""
    lowered = _fold_apostrophes(str(text if text is not None else "")).lower()
    if lowered in {"nan", "none"}:
        return "other"
    priority = [
        "account_security",
        "billing_charge",
        "cancel_premium",
        "family_duo_plan",
        "login_access",
        "playback_bug",
        "feature_howto",
    ]
    for intent in priority:
        for kw in INTENT_KEYWORDS[intent]:
            if _contains_keyword(lowered, kw):
                return intent
    return "other"


def _billing_time_before(first: str, second: str) -> bool:
    """Compare relative dates only when their order is clear."""
    if first == second or "for me" in (first, second):
        return False
    if second == "just now":
        return True
    if "earlier" in (first, second) or first == "just now":
        return False
    if first == "last week":
        return True
    if first.startswith("yesterday") and second.startswith("yesterday"):
        parts = ["morning", "afternoon", "evening", "night"]
        a, b = first.split()[-1], second.split()[-1]
        return a in parts and b in parts and parts.index(a) < parts.index(b)
    return (first.startswith("yesterday") or first == "earlier this week") and second in {
        "today", "this morning", "earlier today", "earlier this morning",
    }


_PAST_TIME = (
    r"(?:yesterday(?: morning| afternoon| evening| night)?|"
    r"earlier(?: today| this morning| this week)?|last week)"
)
_BILLING_TIME = rf"(?:{_PAST_TIME}|today|this morning|just now)"
_BILLING_PERIOD_SUFFIX = r"'s\s+(?:invoice|renewal|charge|bill|payment|transaction)s?\b"


def _outcome_predates_clause(text: str, time_label: str, outcome: str) -> bool:
    """Compare linked incidents, using the billing period only if no event date is given."""
    # Keep "yesterday, and again today" together, but stop at "I checked today".
    linked = rf"\s*(?:(?:and|but)\s+)?(?:(?:again|only)\s+)?{time_label}\b"
    clause = re.split(rf"[.!?;]|,(?!{linked})", text, maxsplit=1)[0]
    observation = re.compile(
        r"\b(?:checked|reviewed|noticed|saw|found out|got a notice|received a notice|according to)\s+"
        r"(?:(?:it|this|that)\s+)?$"
    )
    events, periods = [], []
    check_time_start = None
    for date in re.finditer(rf"\b{time_label}\b", clause):
        before, after = clause[:date.start()], clause[date.end():]
        # In "checked today's invoice" the date describes the bill. In
        # "checked today" or "today's notice" it only dates the observation.
        if observation.search(before):
            bill = re.match(_BILLING_PERIOD_SUFFIX, after)
            if not bill:
                continue
            # In "checked last week's invoice today", only the invoice
            # period dates the bill. The last date belongs to the check.
            check_time_start = date.end() + bill.end()
        if after.startswith("'s") or re.search(r"\bfor\s+(?:the\s+)?$", before):
            periods.append(date[0])
        elif check_time_start is None or clause[check_time_start:date.start()].strip(" ,"):
            events.append(date[0])
    return any(_billing_time_before(outcome, when) for when in events or periods)


_CARD = r"(?:(?:new|replacement) )?(?:(?:credit|debit) )?card"
_BILLING_TARGET = rf"(?:my|the) (?:{_CARD}|(?:bank )?account)"
_CHARGE_VERB = r"(?:charged|billed)"
_REPEATED_CHARGE = (
    rf"(?:i(?: was| got| have been|'ve been) {_CHARGE_VERB}|"
    rf"{_BILLING_TARGET} (?:was|got|has been) {_CHARGE_VERB}|"
    rf"you {_CHARGE_VERB} (?:me|{_BILLING_TARGET})) (?:twice|again)"
)
_FAILED_PAYMENT = r"my payment (?:has )?failed"
_NOT_ARRIVED = r"(?:(?:has not|hasn't)(?: yet)?|never) arrived"
_MISSING_RECEIPT = (
    r"i(?: never (?:got|received)| (?:did not|didn't) (?:get|receive)|"
    r"(?:(?: have not| haven't|'ve not)(?: yet)?| had not| hadn't) (?:got|gotten|received))"
)


# Match whole reports before individual nouns so "refund delivery" is
# one subject, and the pronoun in a later report follows the last subject.
_REFUND_SUBJECT = r"refund(?:'s)?(?:[ -](?:delivery|shipment|package|parcel))?"
# A plan name can separate "for my" from "package" without introducing a shipment.
_PLAN_NAME = r"(?:(?:premium )?(?:family|duo|student|individual|subscription)|premium)"
_PLAN_PACKAGE = rf"{_PLAN_NAME} package"
_REFUND_EVENT = re.compile(
    r"\b(?:"
    rf"(?P<missing>(?:(?:my|the) {_REFUND_SUBJECT}|it) (?:(?:is|was) (?:still )?missing|"
    rf"(?:{_NOT_ARRIVED}|(?:had not|hadn't) arrived))|"
    rf"{_MISSING_RECEIPT} (?:it|(?:my|the) {_REFUND_SUBJECT}))|"
    rf"(?P<incident>{_REPEATED_CHARGE}|{_FAILED_PAYMENT})|"
    r"(?P<recurrence>it (?:happened|failed) again)|"
    rf"(?P<refund>{_REFUND_SUBJECT})|"
    rf"(?P<item>(?:upgraded?|upgrading|started|subscribed to) (?:to )?"
    rf"(?:(?:my|the|an|a) )?(?:spotify )?{_PLAN_PACKAGE}|"
    rf"(?:for|on) (?:(?:my|the|an|a) )?(?:{_PLAN_PACKAGE}|"
    r"order(?: delivery)?|delivery|package|parcel|shipment))|"
    r"(?P<other>package|parcel|shipment|delivery|(?:my|the|an) order|"
    rf"(?:ordered|requested|asked for|applied for) (?:a|my|the) {_CARD}|"
    r"card (?:was |has been )?(?:shipped|mailed|sent|dispatched))"
    r")\b"
)


def _billing_outcome_predates_incident(
    text: str,
    time_label: str,
    outcome: str,
    *,
    reported: str | None,
    refund: bool = False,
    receipt: bool = False,
) -> bool:
    """Compare the receipt with the original report and subsequent missing reports."""
    # The caller sliced off the report itself. Restore its leading date to
    # the first clause so an invoice period cannot override the event date.
    if reported:
        text = f"{reported} {text}"
    text = re.sub(rf"[ap]\.m\.(?=\s+{time_label}\b)", " ", text)
    # Keep "I checked today's invoice" attached to the incident so the
    # invoice can supply a missing date. A plain bank check stands alone.
    period_check = rf"i (?:checked|noticed|saw|reviewed)\s+{time_label}{_BILLING_PERIOD_SUFFIX}"
    # "When I paid" dates the charge. "Before I paid" describes a later action.
    # Require a billing target, not a prefix of "account settings" or
    # "package manager". Bare Spotify is a service for signup, but "upgraded
    # Spotify" and "started Spotify" can just describe the app.
    # A complete plan noun can have intervening details before its date.
    # Only ambiguous standalone labels like "family" need a boundary
    # that rules out unrelated objects such as "my family computer".
    label_end = rf"(?=$|[,.;!?]| (?:{time_label}|again|online|with|using|on|to|via|through|in|at|for|from)\b)"
    plan_noun = r"(?:plan|membership|subscription|account|package)"
    # Distinguish the object ("plan privacy settings") from the place
    # where the change happened ("upgraded my plan in settings").
    nonbilling_object = (
        r"(?:'s)?(?: (?!(?:in|at|on|from|through|via|using|by|and|but|with|when|after|before|while)\b)[a-z-]+)*"
        r" (?:settings?|cancellations?|deletions?|managers?|recovery)\b"
    )
    plan = (
        r"(?:(?:my|the|a|an) )?(?:(?:monthly|annual|yearly|paid) )?"
        r"(?:spotify account|(?:spotify )?(?:plan|membership|subscription|"
        rf"{_PLAN_NAME} {plan_noun}|{_PLAN_NAME}{label_end}))"
        rf"(?!{nonbilling_object})"
    )
    attempt = r"(?:tried to|was trying to|attempted to)"
    signup = rf"(?:subscribed|signed up|{attempt} (?:subscribe|sign up)|was (?:subscribing|signing up))"
    upgrade = rf"(?:upgraded|{attempt} upgrade|was upgrading)"
    subscription_detail = (
        rf"(?:(?:to|for|from) )?{plan}|{time_label}|again|"
        r"(?:with|using) (?:paypal|(?:my |a )?(?:credit |debit )?card)"
    )
    # "Started a family" and "started a duo" need an explicit plan noun.
    started = rf"started (?!(?:(?:my|the|a|an) )?(?:family|duo|student|individual){label_end}){plan}"
    subscription = (
        rf"i (?:{started}|{signup} (?:to|for) spotify{label_end}|"
        rf"{upgrade} (?:my |the )?account to {plan}|"
        rf"(?:{signup}|{upgrade}) (?:{subscription_detail}))"
    )
    transaction = (
        r"(?:i (?:renewed|paid|made (?:a|the|my) payment|"
        r"(?:tried to|was trying to|attempted to) (?:renew|pay)|was (?:paying|renewing))|"
        r"(?:my|the) payment (?:went through|succeeded|was processed)|"
        rf"{subscription}|my (?:plan|subscription|membership) renewed)\b"
    )
    clauses = re.split(
        rf"[.!?;]|\b(?!(?:when|after|while)\s+{transaction})(?:and|but|after|before|when|while|then)\s+"
        rf"(?!{period_check})(?=(?:{time_label}\s+)?(?:i|my|the|it|you|checking|calling)\b)|"
        rf"\b(?!{period_check})(?=i (?:checked|called|looked)\b)",
        text,
    )
    refers_to_refund = refund or receipt
    # A receipt can clarify a missing pronoun, but a repeated transaction
    # still refers to its own subject, even across a sentence boundary.
    subject = "refund" if refund else "transaction"
    for index, clause in enumerate(clauses):
        # Keep dates with the event they qualify. A date after a charge
        # remains its date unless punctuation introduces a new report.
        start = 0
        active = index == 0
        qualifier_start = 0
        refund_report = active and refund
        for event in _REFUND_EVENT.finditer(clause):
            if event["item"] and (active or refund_report):
                # Billing details can precede "for my order today". Only
                # detach the date if a separate action governs the order.
                prefix = clause[qualifier_start:event.start()].strip()
                if not re.search(
                    r"\b(?:(?:wait|check|look|call|ask|follow|search)(?:ed|ing)?|[ie]nquir(?:e|ed|ing))"
                    r"(?: up)?(?: again)?$",
                    prefix,
                ):
                    if not refund_report:
                        refers_to_refund = False
                    continue
            if event["other"] or event["item"]:
                subject = "other"
                refers_to_refund = False
                refund_report = False
            elif event["incident"]:
                subject = "transaction"
            elif event["refund"] or "refund" in event[0]:
                subject = "refund"
                refers_to_refund = True
                refund_report = True
                qualifier_start = event.end()
            if event["missing"] or event["incident"] or event["recurrence"]:
                if event["recurrence"]:
                    linked = subject != "other"
                else:
                    linked = bool(event["incident"] or refers_to_refund)
                    if event["missing"] and linked:
                        subject = "refund"
                prefix = clause[start:event.start()]
                # In "invoice, today, it was missing" the first comma
                # separates the check from the dated report.
                boundary = prefix.rstrip().removesuffix(",").rfind(",")
                previous = prefix[:boundary] if boundary >= 0 else prefix
                if active and _outcome_predates_clause(previous, time_label, outcome):
                    return True
                if boundary >= 0:
                    start += boundary + 1
                elif active:
                    start = event.start()
                active = linked
                qualifier_start = event.end()
                refund_report = linked and subject == "refund"
            else:
                if active and _outcome_predates_clause(clause[start:event.start()], time_label, outcome):
                    return True
                start = event.end()
                active = False
        if active and _outcome_predates_clause(clause[start:], time_label, outcome):
            return True
    return False


def rule_based_intent(text: str) -> tuple[str, bool]:
    """Stronger regex rules for the agent. Returns (intent, escalate_hint)."""
    t = _fold_apostrophes(str(text if text is not None else "")).lower()
    original = str(text if text is not None else "")

    # A wrapped question or receipt confirmation is still one billing phrase.
    gratitude_text = " ".join(t.split())
    # Resolved / gratitude — even if the tweet casually mentions past hacking.
    gratitude = re.compile(
        r"^(thanks|thank you|done thanks|sure! will do)|"
        r"thanks (mate|spotify|for (helping|now|replying))|"
        r"(that )?seems to have worked,? thanks|"
        r"you('re| are) (a )?lifesaver|all good now",
    )
    if gratitude.search(gratitude_text):
        # Treat a greeting without a comma as a clause boundary for both
        # the first report and any resolution before a historical report.
        billing_text = re.sub(r"^(thanks|thank you)(?:\s*[-–—]\s*|\s+)", r"\1, ", gratitude_text)
        # Keep question marks in the preceding text when checking for resolution.
        refund_status = (
            rf"(?:where(?: is|'s) my {_REFUND_SUBJECT}|"
            rf"{_MISSING_RECEIPT} (?:my|the) {_REFUND_SUBJECT}|"
            rf"my {_REFUND_SUBJECT} {_NOT_ARRIVED})"
        )
        followups = list(re.finditer(
            r"(?:^|[.!,;:]|(?<=\?)|\bbut\b|\bhowever\b|"
            rf"\b(?:then|and|after|before|when|while)(?=\s+{_BILLING_TIME}\b))\s*"
            rf"(?:(?P<reported>{_BILLING_TIME}),?\s+)?"
            rf"(?:(?P<incident>{_REPEATED_CHARGE}|(?P<failed_payment>{_FAILED_PAYMENT}))|"
            rf"(?P<refund_status>(?:(?:thanks|thank you)\s+)?{refund_status})|"
            r"(?:can|could|how do) i (?:please )?(?:get|request) (?:a |my )?(?:full )?refund)\b",
            billing_text,
        ))
        if followups:
            # Match offsets and outcome slices must use the same text.
            t = billing_text
            last = followups[-1]
            # Only a closing confirmation describes the final incident. A
            # comma or full stop can introduce another billing complaint.
            boundary = r"(?:^|[,.!;:]|(?<=\?)|\bbut\b|\band\b)\s*"
            general = (
                r"(?:(?:now )?(?:it is |it's )|it was |it has been |it's been |now )?"
                r"(?:all good|resolved|fixed|sorted)(?: now)?"
            )
            past_time = _PAST_TIME
            time_label = _BILLING_TIME
            qualifier = rf"(?:\s+(?P<when>{time_label}|for me))?"
            # Consume only known closers. Free text after a thank-you may be
            # a new charge or refund request, even in the same sentence.
            closing = (
                r"(?:[,.!;]?\s+(?:and )?(?:working again|everything works))?"
                r"(?:[,.!;]?\s+(?:and )?(?:thanks|thank you)"
                r"(?: so much| very much| again)?(?: for (?:your |the )?help)?)?"
                r"[.!]*$"
            )
            arrived = r" (?:has )?(?:now |just )?arrived"
            received = (
                r"i(?: have|'ve)? (?:just |now |finally )?"
                r"(?:got|gotten|received) (?:my|the|a) refund"
            )
            payment_success = r"(?P<payment_success>(?:then )?(?:it |my payment )?(?:went through|succeeded)(?: on retry)?)"
            receipt_prefix = rf"(?:\s+(?:yet|{time_label}))?[.,!?;:]*\s*(?:but |and )?"
            outcome = re.compile(
                boundary
                + rf"(?:(?P<general>{general}|i (?:fixed|resolved) it)|"
                rf"{payment_success}|"
                rf"(?P<receipt>(?:my refund{arrived}|{received})(?: now)?|"
                r"(?:i )?(?:received|got) (?:a |my |the )?refund)|"
                r"(?:it was|it has been|it's been|i was|i have been|i've been) refunded(?: in full)?)"
                + qualifier + closing
            )

            def preceding_outcome(message: str, match: re.Match, *, payment: bool) -> re.Match | None:
                # Only walk consecutive confirmations. An unanswered question
                # or intervening complaint breaks the chain.
                while match.start():
                    stop = match.start()
                    while stop and message[stop - 1] in " ,;:":
                        stop -= 1
                    preceding = outcome.search(message, 0, stop)
                    if not preceding or bool(preceding["payment_success"]) == payment:
                        return preceding
                    match = preceding
                return None

            def closing_outcome(
                incident: re.Match, message: str, match: re.Match | None
            ) -> re.Match | None:
                if match and match["payment_success"] and not incident["failed_payment"]:
                    preceding = preceding_outcome(message, match, payment=False)
                    message = message[:match.start()].rstrip(" ,;:")
                    match = preceding
                if not match and incident["refund_status"] and re.search(
                    r"\bi (?:had not|hadn't|did not|didn't) (?:get|receive|received|gotten) ",
                    incident["refund_status"],
                ):
                    match = re.fullmatch(rf"\s+until (?P<when>{time_label})" + closing, message)
                if not match and incident["refund_status"]:
                    # Without a sentence boundary, only accept a receipt
                    # immediately after the question. "It" may refer to another item.
                    receipt = (
                        rf"(?:i (?:just )?(?:got|received) it|(?:it|my refund){arrived}|{received})"
                        r"(?: now)?" + qualifier + closing
                    )
                    prefix = re.match(receipt_prefix, message)
                    match = re.compile(receipt).match(message, prefix.end())
                if not match and incident["incident"]:
                    # An adjacent confirmation can precede a historical report,
                    # even when a different transaction follows it.
                    description = f" {incident['reported']}{message}" if incident["reported"] else message
                    historical = re.fullmatch(rf"\s+({past_time})" + closing, description)
                    if historical:
                        prefix = t[:incident.start()].rstrip(" ,;")
                        confirmation = re.search(boundary + rf"(?P<general>{general})" + qualifier + closing, prefix)
                        if confirmation and (
                            confirmation["when"] in (None, "for me")
                            or _billing_time_before(historical[1], confirmation["when"])
                        ):
                            return confirmation
                if match and match["when"] and _billing_outcome_predates_incident(
                    message[:match.start()], time_label, match["when"], reported=incident["reported"],
                    refund=bool(incident["refund_status"]), receipt=bool(match.groupdict().get("receipt")),
                ):
                    return None
                return match

            def retry_date(retry: re.Match, settlement: re.Match) -> str | None:
                # An undated retry inherits the accompanying resolution date,
                # never a date from a separate report later in the message.
                return retry["when"] if retry["when"] not in (None, "for me") else settlement["when"]

            def newer(candidate: str | None, current: str | None) -> bool:
                # Prefer the later statement unless the dates prove otherwise.
                return bool(candidate and current and _billing_time_before(current, candidate))

            # Visit reports backwards so only subsequent outcomes can settle
            # an earlier report. A retry takes precedence over a fallback date.
            end = len(t)
            charge_resolution = None
            general_resolution = None
            payment_date = None
            has_retry = False
            # A completed check between reports does not change the outcome.
            # Keep questions, new complaints and the final report intact.
            observation = re.compile(
                r"(?:[.!;] i (?:(?:checked|reviewed) (?:my|the) "
                r"(?:bank(?: account| statement)?|(?:credit |debit )?card(?: statement)?|statement|invoice|bill)"
                rf"|called (?:support|(?:my|the) bank))(?: {time_label})?)+[.!]*$"
            )
            for previous in reversed(followups):
                prior_tail = t[previous.end():end].rstrip()
                end = previous.start()
                if previous is not last:
                    prior_tail = observation.sub("", prior_tail)
                ending = outcome.search(prior_tail)
                # A confirmation and retry may appear in either order. Check the
                # failure against the retry and the charge against the receipt.
                retry = ending if ending and ending["payment_success"] else None
                if ending and not retry:
                    retry = preceding_outcome(prior_tail, ending, payment=True)
                elif not ending and previous["refund_status"]:
                    # A short receipt ("it arrived") needs the refund question
                    # as context. Allow one intervening retry, never free text.
                    prefix = re.match(receipt_prefix, prior_tail)
                    retry = re.compile(payment_success + qualifier + r"(?=[,.!;:]|\s+(?:and|but) )").match(
                        prior_tail, prefix.end()
                    )
                    if retry:
                        prior_tail = prior_tail[:retry.start()].rstrip() + prior_tail[retry.end():]
                relevant = retry if previous["failed_payment"] and retry else ending
                settled = closing_outcome(previous, prior_tail, relevant)
                # An old retry cannot settle a newer failure. A subsequent
                # confirmation for this failure can, even if a refund cannot.
                if not settled and previous["failed_payment"] and retry and ending and ending["general"]:
                    # Only the confirmation settled this report. The stale
                    # retry must not outrank other dated confirmations.
                    retry = None
                    settled = closing_outcome(previous, prior_tail, ending)
                if previous is last:
                    if not settled:
                        return "billing_charge", True
                    payment_date = settled["when"]
                if settled:
                    # Reports need not be in chronological order. Keep the
                    # newest comparable date within each kind of outcome.
                    receipt = settled
                    if retry:
                        date = retry_date(retry, settled)
                        if not has_retry or newer(date, payment_date):
                            payment_date = date
                        has_retry = True
                        if previous["failed_payment"]:
                            receipt = (
                                preceding_outcome(prior_tail, retry, payment=False)
                                if retry is ending else ending
                            )
                    if receipt:
                        date = receipt["when"]
                        # Compare confirmations only with other confirmations.
                        # A refund may be newer but applies to a different event.
                        if receipt.groupdict().get("general") and (
                            not general_resolution or newer(date, general_resolution["when"])
                        ):
                            general_resolution = receipt
                        if not charge_resolution or newer(date, charge_resolution["when"]):
                            charge_resolution = receipt
                    continue
                if previous["failed_payment"]:
                    when = general_resolution["when"] if general_resolution and not has_retry else payment_date
                elif charge_resolution:
                    when = charge_resolution["when"]
                else:
                    return "billing_charge", True
                if not when:
                    continue
                if _billing_outcome_predates_incident(
                    prior_tail, time_label, when, reported=previous["reported"],
                    refund=bool(previous["refund_status"]),
                ):
                    return "billing_charge", True
        # Without a billing follow-up, preserve the original gratitude check.
        if (followups or gratitude.search(t.strip())) and not re.search(
            r"\bstill\b|please help|can't|cannot|need (help|to)", t
        ):
            return "other", False

    billing_signal = bool(
        re.search(
            r"(?<![a-z])charg(?:es|ed|ing|e)\b|refund|payment|debit card|credit card|billed|money back|"
            r"student (membership|discount|premium)|\$\d|£\d|rm\d|"
            r"pay my monthly bill|won'?t go through|payment.*(fail|wrong|approved)|"
            r"trying to pay|change my (credit |debit )?card|card info|payment method|"
            r"unauthorized charg|transaction",
            t,
        )
    )

    # Billing before security when money/payment is the actionable ask
    # (e.g. "card got hacked… charged 6 times", "refund of unauthorized charges").
    if billing_signal and re.search(
        r"charg|refund|payment|billed|transaction|card info|payment method|"
        r"trying to (fix|pay|update)|won'?t go through",
        t,
    ):
        esc = not bool(
            re.search(r"accept debit|when i become a student|does the month|annual premium", t)
        )
        return "billing_charge", esc

    if re.search(
        r"\bhacked\b|\bhacking\b|\bhacker\b|compromised|unauthorized|"
        r"devices i don't recognize|spotiamb|unknown (app|client|device)",
        t,
    ):
        return "account_security", True
    if re.search(r"someone (is |has |keeps )?(using|changed|listening)", t) and "account" in t:
        return "account_security", True
    if "playlist" in t and re.search(r"hacker|hacked", t):
        return "account_security", True

    # Playback before cancel (Portuguese cancelados ≠ unsubscribe).
    skipping_symptom = re.search(
        r"\b(?:playlists?|songs?|podcasts?|episodes?|tracks?|spotify|app|music|it) "
        # Keep qualifiers inside the noun phrase, away from a new sentence or speaker.
        r"(?:(?:(?:from|on|in|with) (?:(?!(?:i|we|you|they)\b)[\w-]{1,20} ){1,4})?"
        r"(?:keeps? (?:on )?|is |are ))?(?:(?:randomly|constantly|repeatedly) )?(?:skipping|skips)\b|"
        r"(?:^|\b(?:this|that) )keeps (?:on )?skipping\b",
        t,
    )
    if (
        skipping_symptom
        or re.search(
            r"won'?t play|not playing|does not want to play|crash|glitch|buffering|freezing|"
            r"undownload|download(s|ed|ing)?|"
            r"songs (delete|disappear|skip\b)|"
            r"app crashes|keeps (on )?glitch|music stop|"
            r"offline|dispositivos|cancelados|baix|"
            r"cuts? out|cutting out|no sound|audio is (completely )?silent|sound (drops?|cutting)|"
            r"(draining|drain|eats?|eating) (my )?battery|overheating",
            t,
        )
    ) and re.search(
        r"download|play|crash|glitch|offline|buffer|skip|disappear|delet|clear|wipe|dispositivo|cancelad|cut|sound|silent|audio|battery|overheat",
        t,
    ):
        if (
            not skipping_symptom
            and re.search(r"how (do|can|to)|where (do|can|is|are)", t)
            and not re.search(
                r"won'?t|can'?t|cannot|crash|glitch|buffer|freezing|keep|still|gone|delet|fail|every|not playing|disappear|undownload",
                t,
            )
        ):
            return "feature_howto", False
        esc = True
        if re.search(
            r"how (do|can|to)|where (is|are)|sort downloads|stop the .*download", t
        ) and not re.search(r"keep|every|still|gone|delet|crash|glitch|cancelad", t):
            esc = False
        return "playback_bug", esc

    if re.search(
        r"family plan|premium family|premium for family|\bpff\b|"
        r"family (account|invite|member|premium)|add (my )?family|household|premium duo|\bduo plan\b|\bduo account\b|spotify duo|"
        r"spotify family|invitation to my|invite.*(family|sis|dad|mom|wife|member)|"
        r"error 3|address (verify|verification)|kicked (out|off).*(family|plan)|"
        r"welcoming me to .+family|premium for family",
        t,
    ):
        return "family_duo_plan", True
    if re.search(
        r"added my (dad|mom|wife|son|daughter|sister|brother).*(member|premium|family)", t
    ):
        return "family_duo_plan", True
    if "premium cancelled" in t and re.search(r"member|dad|family", t):
        return "family_duo_plan", True

    # Checking sign-out status is a how-to request. Independent lockout
    # signals (such as being unable to sign in) still take priority.
    # Ignore only the status phrase itself. A separate report in the same
    # message still needs escalation.
    reports = re.sub(
        r"\bhow (?:do i|can i|to) (?:check|tell|know|confirm|verify|see|ensure|make sure) "
        r"(?:(?:if|whether|that) )?"
        r"(?:i(?:['’]?(?:m|ve)| am| have| was)?|my account (?:is|was|has)) "
        r"(?:been )?(?:(?:still|fully|already|really|actually) )?(?:signed|logged)[ -]out\b",
        "",
        t,
    )
    login_signal = bool(
        re.search(r"\b(?:logg|sign)(?:ed|ing)(?: me)?[ -]?out\b", reports)
        or re.search(
            r"can'?t (log|sign) ?in|cannot (log|sign) ?in|password|locked out|csrf|"
            r"reset (my )?password|reset my pw|get my account back|unable to log|"
            r"won'?t let me (log|sign)|log ?in (with|using|via|through)|"
            r"trying to do is log|sign-?in|"
            r"don'?t know (my )?(password|email)",
            t,
        )
    )
    cancel_signal = bool(
        re.search(
            r"\bcancel(led|ling|ed)?\b|\bunsubscribe\b|stop (auto-?renew|premium)|#cancel|"
            r"subscription canceled|suspend rather than cancel|"
            r"automatically renewed.*cancel|renewed itself after i cancel|"
            r"can'?t even cancel|help to cancel|want to cancel|need to cancel",
            t,
        )
        and "cancelad" not in t
    )

    # Lockout + cancel SOS: restore access first.
    if login_signal and cancel_signal and re.search(
        r"password|email|locked|log ?in|sign ?in|hack", t
    ):
        return "login_access", True

    # "Cancel my card" / card update is billing, not Premium cancel.
    if re.search(
        r"change my (credit |debit )?card|card info|update.*(card|payment)|"
        r"cancel my (original )?(credit |debit )?card|"
        r"cancel my (original )?one.*(fraud|card)",
        t,
    ):
        return "billing_charge", True

    if cancel_signal:
        esc = not bool(
            re.search(
                r"if i cancel now|does it end|can we choose to unsubscribe|so after the 3 months",
                t,
            )
        )
        if re.search(r"subscription canceled|laziness", t):
            esc = True
        return "cancel_premium", esc

    if billing_signal:
        esc = not bool(
            re.search(r"accept debit|when i become a student|does the month|annual premium", t)
        )
        return "billing_charge", esc

    if login_signal:
        return "login_access", True
    if re.search(r"how (do|can|to)|where (do|can|is)|what('s| is) the (best )?way", t):
        return "feature_howto", False
    if re.search(r"playlist|shuffle|podcast|settings|filter|curator|alphabet", t) and (
        "?" in original or "please" in t or "can you" in t or "can we" in t
    ):
        return "feature_howto", False

    if "premium" in t and any(w in t for w in ("help", "assist", "problem", "issue", "dm me")):
        return "other", True
    if re.search(r"subscription|account", t) and any(
        w in t for w in ("help", "assist", "problem", "issue", "please")
    ):
        return "other", True

    return "other", False


def should_escalate_heuristic(text: str, intent: str) -> bool:
    """Conservative escalate heuristic for the simple baseline."""
    lowered = str(text if text is not None else "").lower()
    if intent in {
        "billing_charge",
        "account_security",
        "cancel_premium",
        "login_access",
        "family_duo_plan",
    }:
        return True
    if intent == "playback_bug":
        return bool(
            re.search(
                r"keep|every|still|gone|delet|crash|glitch|cancelad|again|week|day",
                lowered,
            )
        )
    return any(kw in lowered for kw in ESCALATE_KEYWORDS)
