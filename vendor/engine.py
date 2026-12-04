"""
DOST Reputation Engine — Incremental AI processor.

Public functions:
  process_reputation(profile)  -> (output, metrics)   reviews → reputation (described below)
  process_conversation(data)   -> (output, metrics)   fraud family — see `# ── Fraud family`
  process_signals(data)        -> (output, metrics)   fraud family — see `# ── Fraud family`

Input: one profile object {profileId, about, reviews:[...NEW only...], state}
       (a list of profiles is also accepted → list of results)
Output: (reputation JSON incl. updated `state`, token metrics) as siblings —
        mirrors DAS/DPA `response, metrics = ...`. metrics is {"models": [...]}.

Incremental & O(1) per new review: the engine reads only the NEW review(s) and
folds them into a compressed `state` (per-tag decayed accumulators) that the
backend stores and echoes back. A million reviews compress into ~#tags counters
— it never re-reads history. The engine itself keeps nothing between calls.

Scoring honours time decay: older evidence counts for less, and negative
signals fade slower than positive ones (see *_HALFLIFE_DAYS).
"""
import os
import json
import logging
import math
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any, Tuple

import anthropic

logger = logging.getLogger(__name__)

# ── Tags ─────────────────────────────────────────────────────────────────────
# Curated tag list. AI can only pick from these.
# AI scores INTENSITY only (0-5). Code handles polarity.

POSITIVE_TAGS = [
    "#on-time-delivery", "#product-quality", "#hygiene", "#fair-pricing",
    "#respectful", "#reliable", "#honest", "#responsive", "#authentic",
    "#transparent", "#safe-driving", "#clean-vehicle", "#skilled",
    "#knowledgeable", "#professional", "#punctual", "#accurate",
    "#empathetic", "#effective", "#helpful", "#friendly", "#patient",
    "#good-packaging", "#fresh-food", "#tasty", "#generous-portions",
    "#good-value", "#fast-service", "#clean-place", "#comfortable",
    "#well-maintained", "#good-communication", "#listens-well",
    "#problem-solved", "#easy-to-use", "#convenient",
]

NEGATIVE_TAGS = [
    "#rude", "#late", "#overpriced", "#unhygienic", "#scam",
    "#harassment", "#fraud", "#fake", "#spammy", "#no-show",
    "#damaged", "#wrong-order", "#cold-food", "#stale",
    "#overcharging", "#reckless-driving", "#dirty", "#slow",
    "#unresponsive", "#dishonest", "#misleading", "#poor-quality",
    "#broken", "#missing-items", "#bad-taste", "#too-spicy",
    "#undercooked", "#raw", "#expired",
]

ALL_TAGS = POSITIVE_TAGS + NEGATIVE_TAGS
NEGATIVE_TAG_SET = set(NEGATIVE_TAGS)


def _plain(tag: str) -> str:
    """Drop the leading '#' — tags are plain names everywhere outside extraction."""
    return tag[1:] if tag.startswith("#") else tag


# Plain-name negative set — tags are stored/scored without the '#'.
NEGATIVE_PLAIN = {_plain(t) for t in NEGATIVE_TAGS}

# Bayesian prior — blends toward this with low sample sizes.
# New profiles with no reviews start here (spec: normal = 3.0).
PRIOR_SCORE = 3.0
PRIOR_WEIGHT = 3  # acts like 3 virtual reviews at 3.0

# ── Time decay ───────────────────────────────────────────────────────────────
# Older reviews count for less. Negative signals fade slower than positive
# ones, so bad behaviour keeps dragging reputation down long after the fact.
# Weight = 0.5 ** (age_days / half_life): a review is worth half as much once
# it is one half-life old.
POSITIVE_HALFLIFE_DAYS = 180.0   # positive reviews halve in ~6 months
NEGATIVE_HALFLIFE_DAYS = 540.0   # negative reviews halve in ~18 months (3x slower)


# ── Tiers ────────────────────────────────────────────────────────────────────
# Spec tiers (0-5 scale):
#   excellent 4.0-5.0 | very good 3.0-3.9 | average 2.0-2.9 | bad 1.0-1.9 | very bad 0.0-0.9

def _get_score_tier(score: float) -> str:
    """Map a score (0-5) to a tier label. Single source of truth for labels."""
    if score >= 4.0:
        return "excellent"
    elif score >= 3.0:
        return "very good"
    elif score >= 2.0:
        return "average"
    elif score >= 1.0:
        return "bad"
    else:
        return "very bad"


# ── AI Client ────────────────────────────────────────────────────────────────

_client = None

def _get_client() -> anthropic.Anthropic:
    """Reuse a single client instance."""
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
    return _client


# ── Token metrics ────────────────────────────────────────────────────────────
# Same wire shape DAS/DPA emit: an array of per-model entries. Cache keys are
# only present when nonzero (this engine doesn't use prompt caching, so they
# never appear). Tokens are keyed by the EXACT model id the API returns.

class _TokenMeter:
    """Accumulate exact per-model token usage across all AI calls."""

    def __init__(self) -> None:
        self.models: Dict[str, Dict[str, int]] = {}

    def record(self, response: Any) -> None:
        """Add one Anthropic response's usage, keyed by its exact model id."""
        model = getattr(response, "model", "") or ""
        usage = getattr(response, "usage", None)
        if not model or usage is None:
            return
        entry = self.models.setdefault(model, {"input_tokens": 0, "output_tokens": 0})
        entry["input_tokens"] += int(getattr(usage, "input_tokens", 0) or 0)
        entry["output_tokens"] += int(getattr(usage, "output_tokens", 0) or 0)

    def to_dict(self) -> Dict[str, Any]:
        """DAS/DPA wire shape: {"models": [{"model", "input_tokens", "output_tokens"}]}."""
        return {
            "models": [
                {"model": model, "input_tokens": t["input_tokens"], "output_tokens": t["output_tokens"]}
                for model, t in self.models.items()
                if t["input_tokens"] > 0 or t["output_tokens"] > 0
            ]
        }


# ── Time decay helpers ───────────────────────────────────────────────────────

def _parse_iso(ts: Any) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp (handles a trailing 'Z'). None on failure."""
    if not isinstance(ts, str) or not ts.strip():
        return None
    try:
        dt = datetime.fromisoformat(ts.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _review_age_days(review: Dict[str, Any], now: datetime) -> float:
    """Age of a review in days. 0.0 when no usable timestamp (no decay)."""
    ts = review.get("createdAt") or review.get("timestamp") or review.get("created_at")
    dt = _parse_iso(ts)
    if dt is None:
        return 0.0
    return max(0.0, (now - dt).total_seconds() / 86400.0)


def _recency_weight(age_days: float, is_negative: bool) -> float:
    """Exponential decay weight in (0, 1]. Negatives decay slower than positives."""
    if age_days <= 0:
        return 1.0
    half_life = NEGATIVE_HALFLIFE_DAYS if is_negative else POSITIVE_HALFLIFE_DAYS
    return 0.5 ** (age_days / half_life)


# ── Extraction ───────────────────────────────────────────────────────────────

_POSITIVE_LIST = ", ".join(POSITIVE_TAGS)
_NEGATIVE_LIST = ", ".join(NEGATIVE_TAGS)

_EXTRACTION_SYSTEM = """You are a review classifier. Given a customer review, identify which tags apply and score the INTENSITY of evidence for each tag.

Score scale (always means intensity, regardless of tag type):
  0 = no evidence
  1 = slight/minor mention
  2 = noticeable
  3 = clear evidence
  4 = strong evidence
  5 = overwhelming/extreme evidence

Rules:
1. ONLY use tags from the provided lists.
2. Only include tags the review gives clear evidence for.
3. For ALL tags (positive and negative), score means how strongly the review supports that tag.
4. Return valid JSON only: {"#tag": score, ...}
5. If nothing applies, return {}."""


def _extract_tags_from_review(
    review_text: str, meter: Optional["_TokenMeter"] = None
) -> Optional[Dict[str, float]]:
    """AI reads one review, picks tags and scores intensity 0-5.

    Returns dict of {tag: score} on success, None on failure.
    None means extraction failed (not the same as empty {} which means no tags found).
    """
    # Delimit review text as data to reduce injection risk
    user_msg = f"""Positive tags: {_POSITIVE_LIST}

Negative tags: {_NEGATIVE_LIST}

<review>
{review_text}
</review>

Classify this review. Return JSON only."""

    try:
        client = _get_client()
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1024,
            system=_EXTRACTION_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        if meter is not None:
            meter.record(response)  # count tokens even if parsing fails below

        text = response.content[0].text.strip()
        # Handle markdown fences
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
            text = text.rsplit("```", 1)[0].strip()

        tags = json.loads(text)
        if not isinstance(tags, dict):
            logger.error(f"AI returned non-dict: {type(tags)}")
            return None

        valid_set = set(ALL_TAGS)
        return {
            tag: max(0.0, min(5.0, float(score)))
            for tag, score in tags.items()
            if tag in valid_set
        }
    except json.JSONDecodeError as e:
        logger.error(f"Tag extraction JSON parse failed: {e}")
        return None
    except Exception as e:
        logger.error(f"Tag extraction failed: {e}")
        return None


def _generate_summary(
    profile_id: str,
    about: str,
    top_tags: List[Dict],
    total_reviews: int,
    overall_score: float,
    reputation: str,
    meter: Optional["_TokenMeter"] = None,
) -> str:
    """AI writes a 2-4 line summary using only the top 5 tags."""
    tag_lines = []
    for t in top_tags:
        polarity = "negative" if t["tag"] in NEGATIVE_PLAIN else "positive"
        tag_lines.append(
            f"  {t['tag']} ({polarity}): intensity {t['score']}/5, "
            f"mentioned by {t['weight']} of {total_reviews} reviewers"
        )

    prompt = f"""Write a 2-4 line summary of this profile's reputation.

Profile: {profile_id}{f" — {about}" if about else ""}
Reputation: {reputation} ({overall_score}/5)
Total reviews: {total_reviews}

Top tags:
{chr(10).join(tag_lines)}

Note: negative tags (like #rude, #late) mean bad things. Higher intensity = worse behavior.
Write in plain english. Be specific, mention numbers. Only talk about these tags. No fluff."""

    try:
        client = _get_client()
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        if meter is not None:
            meter.record(response)
        return response.content[0].text.strip()
    except Exception as e:
        logger.error(f"Summary generation failed: {e}")
        return ""


# ── Scoring ──────────────────────────────────────────────────────────────────
#
# Per-tag accumulators carried in `state` (backend stores + echoes back):
#   count        — how many reviews mentioned the tag (integer, no decay)
#   intensitySum — sum of raw intensities (for the displayed per-tag avg score)
#   w            — decayed weight  = Σ recency_weight
#   s            — decayed score   = Σ (polarity-adjusted intensity · recency_weight)
# w / s are anchored at state.lastUpdated; they're decayed forward to "now" on
# each call, so a million reviews compress into ≤ (#tags) tiny counters — O(1)
# per new review, and negatives fade slower than positives.


def _decay_state(tag_states: Dict[str, Dict[str, float]], age_days: float) -> None:
    """Age every tag's decayed accumulators (w, s) forward by `age_days`."""
    if age_days <= 0:
        return
    for tag, st in tag_states.items():
        f = _recency_weight(age_days, tag in NEGATIVE_PLAIN)
        st["w"] = st.get("w", 0.0) * f
        st["s"] = st.get("s", 0.0) * f


def _score_from_top(top: List) -> float:
    """Decay-weighted score over the top tags, blended toward the 3.0 prior.

    `top` is a list of (tag, state) pairs. A strong recent #scam pulls the score
    down (its intensity was inverted into `s` at fold-in time) and keeps pulling
    as it ages slowly. Thin / stale evidence blends toward PRIOR_SCORE.
    """
    total_w = sum(st.get("w", 0.0) for _, st in top)
    if total_w <= 0:
        return PRIOR_SCORE
    total_s = sum(st.get("s", 0.0) for _, st in top)
    raw = total_s / total_w
    blended = (raw * total_w + PRIOR_SCORE * PRIOR_WEIGHT) / (total_w + PRIOR_WEIGHT)
    return round(max(0.0, min(5.0, blended)), 1)


# ── Fraud family ─────────────────────────────────────────────────────────────
# A second tag family with its own half-lives, fed by per-message signals from
# the intent gate rather than by reviews. Same accumulator shape as tagStates
# ({count, w}), same opaque-blob contract (caller stores and echoes `state`),
# same once-per-unit counting (once per CONVERSATION here, once per review there).
#
# Velocity tags describe HOW an account behaves and burst; outcome tags describe
# what HAPPENED to counterparties and are the dominant evidence. Research doc §3b.
#
# Wave 1 (fraud-layer contract section 3) adds per-sender signal state and ten more derived
# tags, hard rejects that accumulate per day (FRAUD_DAILY_TAGS), a slower clock for the
# gate's own rejects (FRAUD_CATEGORICAL_TAGS), and same-act counting (_SAME_ACT_GROUP).
# CONSUMED_SIGNALS and DERIVED_TAGS are the names the risk service's contract test imports.
#
# Wave 2 (contract W2 section 1) adds five account-level signals (ACCOUNT_SIGNALS: an
# identifier shared across accounts, a counterparty's report, a reviewer's two labels, the
# whole-conversation reviewer's flag), volume normalisation of the ordinary-commerce tags
# when the caller supplies `activity` (FRAUD_COMMERCE_TAGS), and a tier ratchet after
# "critical" (RISK_RATCHET_DAYS).
#
# Wave 3 (contract W3 sections 1, 2 and 4) hardens what OTHER accounts can do to an honest
# one: a report is scored by its reporter's standing and only reaches "high" with the
# account's own behaviour beside it in the same conversation (_settle_reports), a benign
# label holds off a fresh flood of reports (_REPORT_HOLD_DAYS), a ring fades once nobody
# new joins it and a reviewer can take it off the account, and a lone ask followed by a
# switch to INCOGNITO needs a second fact before it reads as going dark.
#
# Wave 4 (contract W4) applies the same principle to the conversation reviewer: its flag
# counts as the account's own only beside an act of the account's own in the same
# conversation, and is hearsay otherwise (_loose_review). A ring whose newest account
# joined after it last grew is refreshed as if it had grown (finding W3-I6). Its review
# (findings W4-ENG-R1..R5) moved two more things into that room: a went_dark_after_ask the
# counterparty's "paid" completed, and what a claimed-payment ladder adds above the
# account's own asks; and riskTags now publishes the hearsay part of a tag under its own
# name (UNBACKED_TAGS), so a caller never reads it as the account's own.
#
# Wave 5 (contract W5 section 2) narrows what backs the reviewer's flag to an own tag of
# scam class (SCAM_CLASS_TAGS): testimony aimed at an innocent pattern tag stays hearsay.

FRAUD_VELOCITY_TAGS = [
    "channel_shift_early",          # channel_shift_request at turn ≤ 2
    "contact_share_pre_milestone",  # phone/handle before price_agreed
    "money_ask_no_milestone",       # money_ask before meet_scheduled / ledger_credit
    "fee_escalation",               # second money_ask by the same asker after a ledger_credit
    "jumped_deposit",               # small ledger_credit then money_ask/payee_asked_to_act ≤ 15 min
    "template_reuse",               # same text hash to ≥ N distinct counterparties
    "unsolicited_first_contact",    # first message of a thread from this account, no listing context
    "identity_then_money",          # identity_claim followed by money_ask before any milestone
    "categorical_block",            # the gate rejected on payment_manipulation / otp / phishing
    # Wave 1 (fraud-layer contract section 3). Still velocity tags: they describe how the
    # account behaves, not what happened to a counterparty.
    "hard_reject_threat",           # the gate rejected on category threat (daily: FRAUD_DAILY_TAGS)
    "hard_reject_malware",          # the gate rejected on category malware (remote-access tools, APKs)
    "hard_reject_other",            # any other hard reject: fraud, injection, doxxing, a model refusal...
    "remote_access_attempt",        # remote_access_request seen (AnyDesk / screen share / "install this APK")
    "authority_with_money",         # law_enforcement_persona or identity_claim + an ask or a secrecy request
    "offplatform_investment",       # investment_pitch + external_url or channel_shift_request
    "rail_switch",                  # payment_method_switch by a sender who asked for money earlier
    "refund_reversal",              # overpay_or_return_request, or a CLAIMED small credit then an ask
    "went_dark_after_ask",          # switched DOST off right after an ask, a remote-access request or a persona
    "secrecy_with_ask",             # secrecy_request + money_ask
    # Wave 2 (contract W2 section 1).
    "linked_identifier_ring",       # an identifier (salted hash) this account shares with 2+ other accounts
    "conversation_review_scam",     # the whole-conversation reviewer flagged this sender (confidence >= 0.7)
    # The claimed-payment ladder with nothing scam-shaped beside it. A commerce tag
    # (FRAUD_COMMERCE_TAGS); with a scam-shaped fact the same ladder is fee_escalation.
    "paid_ask_ladder",              # a third paid-for ask in a row by the same asker, and no more than that
    # Wave 3 (contract W3 section 1): out of the outcome class. A report is somebody else's
    # word, so it fades on the pattern clock until the account's own behaviour in the same
    # conversation backs it, and only then on the outcome clock (see _settle_reports).
    "reported_by_counterparty",     # a counterparty pressed "report" (once per reporter)
]

FRAUD_OUTCOME_TAGS = [
    "counterparty_reported",        # the other party reported this account
    "paid_not_delivered",
    "not_received",
    "dispute_lost",
    "counterparty_silent_after_money_ask",
    "confirmed_fraud",              # human decision
    "shared_instrument_with_confirmed",  # VPA / device / ID-hash shared with a confirmed account
    "cleared_by_review",            # human decision the OTHER way — carries a NEGATIVE weight
    # Wave 2: what the review desk said happened.
    "reviewer_confirmed_scam",      # a reviewer labelled one of this account's conversations a scam
]

FRAUD_TAGS = FRAUD_VELOCITY_TAGS + FRAUD_OUTCOME_TAGS
FRAUD_OUTCOME_SET = set(FRAUD_OUTCOME_TAGS)

FRAUD_VELOCITY_HALFLIFE_DAYS = 7.0
FRAUD_OUTCOME_HALFLIFE_DAYS = NEGATIVE_HALFLIFE_DAYS   # 540 — outcomes fade like #scam reviews

# Categorical tags are the gate's own verdict on ONE message (a reject), not a pattern
# inferred from accepted chatter. They stay in FRAUD_VELOCITY_TAGS (same list, same tenure
# handling) but fade on their own, slower clock (audit ADV-07 / S17). At the 7-day
# velocity half-life a ring member blocked on 4 victims in one day (mass 16, critical) is
# back to "elevated" 16 quiet days later, so burst-rest-burst never holds a tier. At 30
# days the same account is still "high" after a month and needs about 75 quiet days to
# reach "none". The cost falls on false rejects, which is why this is 30 and not the 180
# the audit floated: ONE stray categorical_block (4.0) now reads "elevated" for about 15
# days instead of 3, one hard_reject_other (3.0) for about 2. Outcome tags keep 540 days
# (confirmed harm; nothing inferred should outlive them) and the pattern tags keep 7:
# they are inferences from accepted messages, where a fast fade is the safety margin.
FRAUD_CATEGORICAL_TAGS = (
    "categorical_block", "hard_reject_threat", "hard_reject_malware", "hard_reject_other",
)
FRAUD_CATEGORICAL_SET = set(FRAUD_CATEGORICAL_TAGS)
FRAUD_CATEGORICAL_HALFLIFE_DAYS = 30.0

# Hard evidence: a fact about the account, not a reading of accepted chatter. The gate's
# rejects, and an identifier joined across accounts. Two things follow from "hard":
#   - the 30-day clock above, for the gate's rejects. NOT for a ring (contract W3 section
#     2, finding W2-I2): two throwaway accounts that paste an honest seller's UPI id make
#     a ring around her, so a ring fades on the 7-day pattern clock from the last time a
#     NEW account joined the identifier (_settle_linkage). A live ring keeps growing and
#     keeps being refreshed; a planted one stops the day the planting stops;
#   - no young-account discount (audit ADV-18). Rings run on day-old accounts; halving a
#     burner's rejects and its ring membership would make a burner the safest vehicle.
#     The discount stays on the pattern tags, where it protects a new honest seller from
#     inferences. (No caller passes tenure yet; this has to hold before one does.)
FRAUD_HARD_EVIDENCE_TAGS = FRAUD_CATEGORICAL_TAGS + ("linked_identifier_ring",)
FRAUD_HARD_EVIDENCE_SET = set(FRAUD_HARD_EVIDENCE_TAGS)

# Ordinary-commerce tags (audit ADV-06): each is something an honest seller does all day
# (ask to be paid, share a number, suggest WhatsApp, be paid three times running by a
# regular), so a COUNT of them measures how busy an account is. When the caller supplies
# `activity`, process_signals scores them by rate instead and caps what they can add (see
# _commerce_rates and _COMMERCE_CAP_MASS).
FRAUD_COMMERCE_TAGS = (
    "money_ask_no_milestone", "contact_share_pre_milestone", "channel_shift_early", "paid_ask_ladder",
)
FRAUD_COMMERCE_SET = set(FRAUD_COMMERCE_TAGS)

# The two reference weights of the wave-2 graded tags (contract W2 section 1 calls them
# "pattern weight" and "hard-evidence weight"). Reference points on the risk curve: mass
# 2.9 -> elevated, 7.4 -> high, 12.9 -> critical.
#   pattern, 3.0        - the weight of the softer wave-1 facts (rail_switch,
#                         secrecy_with_ask): alone it is just "elevated" (31.3) and fades
#                         out of it within days; it lifts an account that already carries
#                         two facts (4.4 or more) to "high".
#   hard evidence, 6.0  - alone "elevated" (52.8) and never "high": no single join or
#                         model verdict sends an account to review by itself. The
#                         conversation reviewer's hard grade on top of ONE bare ask (2.0)
#                         is "high" (8.0, 63.2), so a human looks; a ring's is not, until
#                         something the account did corroborates it (see
#                         _UNCORROBORATED_CEILING). It takes 6.9 of other evidence, an
#                         account at the very top of "elevated", to complete "critical".
_PATTERN_WEIGHT = 3.0
_HARD_EVIDENCE_WEIGHT = 6.0
# A graded tag's FRAUD_WEIGHTS entry is the pattern weight; the grade is the fold's share.
_HARD_SHARE = _HARD_EVIDENCE_WEIGHT / _PATTERN_WEIGHT
# shared_linkage: accounts using the identifier, this one included. The risk service
# reports a ring from "2 OTHER accounts" up; 4 or more others is the hard grade.
_LINKAGE_MIN_ACCOUNTS = 3
_LINKAGE_HARD_ACCOUNTS = 5
# conversation_review_flag: below 0.7 the reviewer is not confident enough to act on.
_REVIEW_MIN_CONFIDENCE = 0.7
_REVIEW_HARD_CONFIDENCE = 0.85

# Tags that may fire once per (conversation, sender, UTC day) instead of once per
# (conversation, sender). A sender rejected again tomorrow in the same thread is new
# evidence, and with a per-pair conversation key "once per conversation" would otherwise
# mean "once, ever, per victim" (audit S10 / ML-09: 12 probes in one thread counted as 1).
# A day, not every reject: a burst of rephrasings of one attempt is still one attempt.
FRAUD_DAILY_TAGS = ("hard_reject_threat", "hard_reject_malware", "hard_reject_other")
FRAUD_DAILY_SET = set(FRAUD_DAILY_TAGS)

# Starting weights (research doc §3e). Inferred, to be tuned on DOST labels.
FRAUD_WEIGHTS = {
    "channel_shift_early": 1.0,
    "contact_share_pre_milestone": 1.0,
    "money_ask_no_milestone": 2.0,
    "fee_escalation": 6.0,
    "jumped_deposit": 6.0,
    "template_reuse": 2.0,
    "unsolicited_first_contact": 0.5,
    "identity_then_money": 3.0,
    "categorical_block": 4.0,
    # Wave 1 weights, set by playbook severity and, like the rest, untuned until labels exist.
    # Reference points on the curve below: mass 2.9 -> elevated, 7.4 -> high, 12.9 -> critical.
    # Rule of thumb: one bare ask (2.0) stays "none"; an ask plus ONE aggravating fact, or
    # one hard fact on its own, is "elevated"; "high" takes two independent facts.
    #
    # Hard rejects: the gate refused the message outright. malware is the heaviest because a
    # remote-access tool or APK has no honest reading between strangers; threat matches
    # categorical_block; "other" is lighter because it also covers categories that are abuse
    # rather than fraud (hate, gore, a bare model refusal), where one heated message must
    # not brand an account. All three accumulate per day (FRAUD_DAILY_TAGS).
    "hard_reject_threat": 4.0,
    "hard_reject_malware": 5.0,
    "hard_reject_other": 3.0,
    # Remote access handed over is account takeover; the request alone is as strong as a
    # categorical block even when the gate let the message through.
    "remote_access_attempt": 4.0,
    # Digital arrest / fake officer / "army buyer": the authority is what makes the ask
    # work. 4.0 so that authority + a secrecy request, with no reject at all, is "elevated".
    "authority_with_money": 4.0,
    # Task and investment scams always leave the app (Telegram group, "trading" link).
    "offplatform_investment": 4.0,
    # Overpayment and "I sent you Rs 10, now send it back" are classic and specific.
    "refund_reversal": 4.0,
    # Leaving the monitored channel right after an ask. Not heavier: INCOGNITO is the
    # default mode, so going back to it is also what a privacy-minded honest user does.
    # Completed by the counterparty's claim it is hearsay (_THIRD_PARTY_TAGS).
    "went_dark_after_ask": 4.0,
    # Wave 2 graded tags: the entry is the pattern weight, the grade is the share.
    # linked_identifier_ring: share 1.0 at 3 accounts, 1.5 at 4, 2.0 (hard evidence) from 5.
    # Whatever its size, a ring beside nothing but ordinary commerce is "elevated" and
    # nothing more (three accounts on a family UPI id, a shop's QR, a seller whose public
    # id sock accounts wrote as their own): see _UNCORROBORATED_CEILING. Nor does it carry
    # the account's own facts past that ceiling (contract W3: what others do with an
    # identifier never reaches "high"): a member of a ring of five with an ask and a rail
    # switch is "elevated" (58.8), and "high" only once its own acts get it there. An
    # account's identifiers never add up:
    # the tag is worth its LARGEST live ring (a phone and a VPA shared by the same five
    # people are one fact about the account, not two). A ring a reviewer judged benign is
    # worth nothing until it grows, and one nobody new joins fades within days (see
    # _settle_linkage).
    "linked_identifier_ring": _PATTERN_WEIGHT,
    # conversation_review_scam: share 1.0 for confidence 0.7 to 0.85, 2.0 from 0.85. The
    # reviewer is only called for a sender already "elevated" (2.9 or more), so the hard
    # grade moves that sender to "high" (8.9) and the pattern grade does so only when two
    # facts were already there. It is a model's reading of accepted chatter, so it fades
    # on the 7-day pattern clock and takes the young-account discount like one. Since
    # wave 4 that holds only where the same conversation carries an act of the account's
    # own (_carries_own); beside nothing but ordinary commerce the flag is hearsay and
    # shares the room under _UNCORROBORATED_CEILING with reports and rings (_loose_review):
    # an honest seller with ordinary asks and a counterparty's testimony is "elevated" at
    # most (finding W3-I1). Since wave 5 only a scam-class act backs it (SCAM_CLASS_TAGS,
    # finding W4-I3).
    "conversation_review_scam": _PATTERN_WEIGHT,
    # Single softer facts riding on an ask: enough to lift a bare ask (2.0) to "elevated",
    # not enough to matter much alone.
    "rail_switch": 3.0,
    "secrecy_with_ask": 3.0,
    # The claimed-payment ladder with nothing scam-shaped beside it: ask, "paid", ask,
    # "paid", ask. That is how an advance-fee ladder climbs, and it is also a flatmate
    # settling three bills, a tiffin customer reordering, and a seller chasing a buyer
    # who keeps saying "sent" (there the buyer is the scammer). On claims alone nobody
    # can tell them apart, so it weighs what one soft fact does: with its ask (2.0) the
    # asker is "elevated" (46.5), which is where the conversation reviewer is called in,
    # and never "high". It is a commerce tag: with `activity` it is rated and capped with
    # the asks, so a busy seller's regulars cost that seller nothing. Its rungs are the
    # counterparty's claims, so what it adds above the account's own commerce only fills
    # the room under _UNCORROBORATED_CEILING: beside an own act it never carries the
    # account into "high" either (finding W4-ENG-R3).
    "paid_ask_ladder": _PATTERN_WEIGHT,
    "counterparty_reported": 5.0,
    # One press of the report button by one counterparty at full standing (reporterWeight
    # 1.0): unverified, and a cheap way to hurt a rival. So ONE report alone moves no tier
    # (2.6 -> 27.7, "none") and a second reporter makes "elevated" (5.2). Below 2.85 so
    # that one report stays "none"; unchanged from wave 2 so that a report the account's
    # own behaviour backs counts exactly as it did. What a report adds without that
    # backing is ruled in _risk_score: it never stacks on ordinary commerce (one report
    # beside one bare ask is "none") and never passes _UNCORROBORATED_CEILING, so reports
    # on their own never reach "high" (contract W3 section 1, finding W2-I1).
    "reported_by_counterparty": 2.6,
    "paid_not_delivered": 8.0,
    "not_received": 8.0,
    "dispute_lost": 8.0,
    "counterparty_silent_after_money_ask": 3.0,
    "confirmed_fraud": 14.0,   # w=1 on an established account → risk 82.6: critical on its own
    # A reviewer read the conversation and labelled it a scam: the same human decision as
    # confirmed_fraud, so the same weight. "Critical" on its own (82.6), and on the outcome
    # clock it is still "high" a year later.
    "reviewer_confirmed_scam": 14.0,
    "shared_instrument_with_confirmed": 8.0,
    # A human reviewer clearing an account must move the score DOWN, otherwise the
    # queue is decorative. Negative mass is clamped to 0 in _risk_score.
    "cleared_by_review": -6.0,
}

# Tags that describe the SAME act in one conversation. Counting each in full would count
# one act twice (audit ADV-06: the score sums whatever fires). One conversation on one UTC
# day contributes the LARGEST weight of a group, not the sum:
#   authority_ask  - identity_then_money (3.0) is the pre-wave-1 name for a subset of what
#                    authority_with_money (4.0) now covers. Summed, ONE "I am in the army,
#                    send the token" thread would score 2 + 3 + 4 = 9 ("high") by itself.
#   remote_access  - a rejected "install AnyDesk" message carries both the gate's malware
#                    reject and the model's remote_access_request for the same sentence.
# "Same act" ends with the UTC day (of the items' own timestamps). A group member folded on
# any other day is another attempt and counts in full: discounting today's malware reject
# against the full weight of a remote_access_attempt from last month, most of which had
# already faded, scored a sender WITH history lower than a clean one. Within the day the
# whole act sits on the group's top-ranked tag (_act_rank) whichever folded first, so the
# order two messages were delivered in cannot pick the clock the act fades on
# (see _settle_same_act).
_SAME_ACT_GROUP = {
    "identity_then_money": "authority_ask",
    "authority_with_money": "authority_ask",
    "remote_access_attempt": "remote_access",
    "hard_reject_malware": "remote_access",
}

# Score shaping. risk = 100 * (1 - exp(-mass / RISK_SCALE)); RISK_SCALE is the
# decayed weighted mass at which risk ≈ 63.
RISK_SCALE = 8.0
RISK_TIERS = (("none", 30.0), ("elevated", 60.0), ("high", 80.0), ("critical", 101.0))
# Tenure prior: a brand-new account's evidence is discounted; mirrors PRIOR_WEIGHT.
RISK_TENURE_PRIOR_DAYS = 14.0
# Tier ratchet (audit ADV-07). An account that was "critical" reads at least "elevated"
# for this long afterwards, whatever its evidence has decayed to: burst, rest, burst must
# not restart from a clean tier. "Elevated", not higher: the floor only keeps payment
# actions on a human-in-loop footing and the account in view; "high" and "critical" still
# have to be earned by live evidence. A human clear lifts it (see process_signals).
RISK_RATCHET_DAYS = 90.0
RISK_RATCHET_FLOOR = "elevated"

# Volume normalisation of FRAUD_COMMERCE_TAGS, applied only when the caller supplies
# `activity` (audit ADV-06).
#   rate  - each commerce tag's mass is multiplied by the share of the account's recent
#           conversations that carry it, (k + PRIOR) / (n + PRIOR): k tagged conversations
#           and n conversations in the last _ACTIVITY_WINDOW_DAYS. The prior is PRIOR
#           virtual conversations that all carry the tag, the fraud-side analogue of
#           PRIOR_WEIGHT: with little history the rate is near 1 and the tag counts as it
#           always did (a new account's first ask is still 2.0), and it takes real volume
#           to earn a discount. 3 asks in 3 chats are rated in full; 12 in 300 at 5%.
#   cap   - whatever the rate (1 included: from the third bare ask on, the reading with
#           activity is lower than the count), the commerce tags together add at most
#           _COMMERCE_CAP_MASS.
#           4.5 keeps an account whose only evidence is commerce at "elevated" (43.0), and
#           also one that has collected a single report on top (7.1): a seller who asks
#           for payment in every chat is not a review case. One pattern fact the account
#           itself produced beside saturated commerce (4.5 + 3.0) is "high": that is the
#           account's own behaviour. A report or a ring is not such a fact
#           (_UNCORROBORATED_CEILING).
_ACTIVITY_WINDOW_DAYS = 30.0
_ACTIVITY_PRIOR_CONVERSATIONS = 3.0
_COMMERCE_CAP_MASS = 4.5

# Evidence somebody ELSE puts on an account (audit MISS-23, OPS-09, MISS-20, S15). A ring
# is other accounts writing the same identifier as their own; a report is another person
# pressing a button. Neither is something the account did, and both are cheap for a rival
# with a few sock accounts. Contract W3: an account's tier is driven by its OWN behaviour,
# and what others say or do about it may add up to "elevated", never reach "high".
#   own behaviour - a tag in _CORROBORATING_SET: neither ordinary commerce nor
#                   third-party evidence (a pattern tag, a gate reject, a reviewer's
#                   confirmation, a lost dispute).
#   reports       - corroboration is per REPORT (contract W3 section 1): a report counts
#                   in full, on the outcome clock, once the conversation it was made in
#                   also carries a tag of the account's own behaviour; a report about a
#                   scam is made in the conversation the scam happened in. Until then it
#                   fades on the 7-day pattern clock and is hearsay: max(commerce,
#                   reports), never the sum (a report beside a bare ask is almost always
#                   about that ask, the buyer who was asked for an advance and did not
#                   like it), and never past the room below.
#   ring          - RISK folds a ring under the identifier's own "link:" conversation,
#                   never a chat, so nothing the account did can back it in place: it is
#                   always hearsay.
#   review flag   - conversation_review_scam is a model's reading of a whole chat, and
#                   the chat holds what the OTHER side typed: testimony ("he took an
#                   advance from my cousin and vanished") read by a trusting reviewer
#                   took an honest seller with nothing but ordinary asks from "elevated"
#                   to "high" and then "critical" (contract W4 section 1, finding W3-I1).
#                   So a flag counts as the account's own only where the same
#                   conversation also carries a tag of the account's own behaviour
#                   (_carries_own); everywhere else it is hearsay (_loose_review), and it
#                   backs no report either: it is not in _CORROBORATING_SET. Since wave 5
#                   that own tag must be of SCAM_CLASS_TAGS: testimony aligned with an
#                   innocent pattern tag (a seller's rail switch, a landlord's "main owner
#                   hoon") passed the gate's backing table and still took the account to
#                   "high" (contract W5 section 2, finding W4-I3).
#   claimed dark  - went_dark_after_ask completed by the COUNTERPARTY's payment_claim
#                   (detail.completedBy, see _WENT_DARK_SECOND_FACTS). The account's own
#                   part of it is one ask and a switch back to the default mode, the
#                   commonest honest shape; the second fact is what the other side said.
#                   Read as the account's own, it backed that same counterparty's report
#                   (high 65.8, no reviewer) and a reviewer's flag in that chat (finding
#                   W4-ENG-R2). So it is hearsay like a loose flag, and the account's own
#                   only where the conversation also carries an act of the account's own,
#                   or once the account brings the second fact itself.
#   claimed rungs - paid_ask_ladder: three asks are the account's own, the rungs between
#                   them are the counterparty saying "paid". What the ladder adds ABOVE
#                   the account's own commerce is the claims, so it fills only the room
#                   too: two fake "paid" from a zero-history account took an honest
#                   landlord who had said "main owner hoon" from "elevated" into "high"
#                   (finding W4-ENG-R3). It stays a commerce tag otherwise.
#   room          - hearsay (uncorroborated reports, the ring and loose review flags) fills only
#                   what the account's own tags, its commerce and its corroborated
#                   reports leave under _UNCORROBORATED_CEILING (7.1 -> 58.8, the top of "elevated"), and
#                   never more. So third parties lift an account at most to
#                   max(its own score, 58.8). An act of the account's own in ANOTHER
#                   conversation does not let them past it: up to wave 3 it did, pro rata
#                   to the account-wide mass of such acts, and then three sock reports, or
#                   four burners pasting an id, carried an honest landlord with one
#                   "main owner hoon, token bhejo" (or a three-month-old false reject)
#                   into "high", where his own reports stop counting and his payment
#                   details are withheld (findings ENG3-R1, ENG3-R5).
_REVIEW_FLAG = "conversation_review_scam"
_CLAIMED_DARK = "went_dark_after_ask"
_CLAIMED_LADDER = "paid_ask_ladder"
# detail.completedBy of a went_dark_after_ask whose second fact was the counterparty's claim.
COMPLETED_BY_CLAIM = "counterparty_claim"
# detail.persona of an authority_with_money whose sender claimed an identity ("main owner
# hoon") but no law-enforcement persona: scored as before, backs no review flag (W4-I3).
PERSONA_BY_CLAIM = "identity_claim"
# riskTags publishes a tag that can be either the account's own or hearsay as two entries:
# the own part under the tag's name, the hearsay part under this one. Callers that switch
# protections off on "the account's own behaviour" (the risk service's retaliation rule
# and ring holders, contract W3) read the tag's name only, so a scammer's testimony or
# his "paid" never silences his victim (finding W4-ENG-R1). Both names are in
# THIRD_PARTY_TAGS for callers to mirror.
UNBACKED_TAGS = {
    _REVIEW_FLAG: "conversation_review_scam_unbacked",
    _CLAIMED_DARK: "went_dark_after_ask_unbacked",
}
_THIRD_PARTY_TAGS = ("linked_identifier_ring", "reported_by_counterparty", "counterparty_reported",
                     *UNBACKED_TAGS.values())
# Public: what the risk service's mapping.THIRD_PARTY_TAGS mirrors.
THIRD_PARTY_TAGS = _THIRD_PARTY_TAGS
_CORROBORATING_SET = {t for t in FRAUD_TAGS if FRAUD_WEIGHTS.get(t, 1.0) > 0.0
                      and t not in FRAUD_COMMERCE_SET and t not in _THIRD_PARTY_TAGS and t != _REVIEW_FLAG}
# The own tags that back a conversation_review_scam in full (contract W5 section 2). A
# pattern tag (rail_switch, identity_then_money, payment_method_switch, ...) is something
# honest sellers and landlords also write, and a counterparty's testimony can be aimed at
# exactly that act so the reviewer's stated reason passes the gate's backing table: a flag
# beside one stays hearsay. So does a flag beside an authority_with_money whose only
# persona was an identity claim (detail.persona PERSONA_BY_CLAIM): that is the
# identity_then_money act, and c20's honest landlord ("main hi owner hoon, token dena")
# derives it. Every other use of "the account's own" (a report's corroboration, a claimed
# went_dark) keeps _CORROBORATING_SET. Public: the risk service's holder bar names the
# same set (contract W5 section 1). The mark rides only on the derived tag's detail and
# riskTags publishes marked and plain authority_with_money under one name, so a caller
# that bars on this set must also skip a stored authority_with_money with detail.persona
# PERSONA_BY_CLAIM that no plain firing followed in its conversation; on the name alone
# three fake-officer burners still bar an honest landlord from holding his own UPI id
# (finding W5-ENG-R1).
SCAM_CLASS_TAGS = ("authority_with_money", "remote_access_attempt", "secrecy_with_ask",
                   "hard_reject_other", "categorical_block")
_SCAM_CLASS_SET = frozenset(SCAM_CLASS_TAGS)
_UNCORROBORATED_CEILING = 7.1
# After a reviewer's benign label, reports from accounts that had not reported this one
# before are recorded but scored only when corroborated, for this long (contract W3
# section 1, finding W2-I1: a cleared seller was taken back to "high" by three new sock
# accounts the next day). Every report counts once per reporter anyway, so "new reporters"
# is every report that arrives in the window.
_REPORT_HOLD_DAYS = 30.0


def _fraud_half_life(tag: str) -> float:
    if tag in FRAUD_OUTCOME_SET:
        return FRAUD_OUTCOME_HALFLIFE_DAYS
    if tag == "linked_identifier_ring":
        # Hard evidence for the tenure rule, but on the pattern clock: other accounts can
        # plant a ring, so it must not outlast the planting (FRAUD_HARD_EVIDENCE_TAGS).
        return FRAUD_VELOCITY_HALFLIFE_DAYS
    if tag in FRAUD_HARD_EVIDENCE_SET:
        return FRAUD_CATEGORICAL_HALFLIFE_DAYS
    return FRAUD_VELOCITY_HALFLIFE_DAYS


def _fraud_recency_weight(age_days: float, tag: str) -> float:
    if age_days <= 0:
        return 1.0
    return 0.5 ** (age_days / _fraud_half_life(tag))


def _act_rank(tag: str) -> tuple[float, float, str]:
    """Which member of a _SAME_ACT_GROUP carries a shared act: the heaviest; between equal
    weights the slower-fading one; the name last, so the order is total and can never
    depend on which tag happened to fold first."""
    return FRAUD_WEIGHTS.get(tag, 1.0), _fraud_half_life(tag), tag


# Stage names the machine records the FIRST occurrence of. Signals come from the
# gate's record; milestones come from DOST's own systems via the caller.
_CONV_SIGNAL_STAGES = (
    "channel_shift_request", "identity_claim", "money_ask", "payee_asked_to_act",
    "payment_claim", "contact_share", "refusal_to_meet",
)
_CONV_MILESTONES = ("price_agreed", "meet_scheduled", "ledger_credit", "ledger_credit_small", "handover_confirmed")
_JUMPED_DEPOSIT_WINDOW_S = 15 * 60

# Wave 1 signal names (fraud-layer contract section 3). Unlike the seven above, which keep
# only the FIRST occurrence by anyone in `stages`, these are kept per sender with first and
# last occurrence (state `senderSignals`): every wave-1 rule is "the SAME sender did X and
# Y", and went_dark_after_ask needs the LAST ask, not the first.
_CONV_WAVE1_SIGNALS = (
    "law_enforcement_persona", "remote_access_request", "investment_pitch",
    "parcel_customs_vocab", "payment_method_switch", "overpay_or_return_request",
    "small_credit_mention", "secrecy_request", "off_app_pay_request",
    "pre_screenshot_harvest", "urgency", "external_url", "upi_vpa_share", "went_dark",
)
# _CONV_SIGNAL_STAGES stays exactly the legacy seven: the risk service's mapper pins its
# own state-seeding set to it. This is the full per-sender set.
STATE_SEEDING_SIGNALS = _CONV_SIGNAL_STAGES + _CONV_WAVE1_SIGNALS
_SENDER_SIGNAL_SET = set(STATE_SEEDING_SIGNALS)

# Recorded per sender but deriving no tag on their own or in any wave-1 rule: each is a
# single weak fact that honest chats are full of ("aaj hi", a UPI id, a parcel). They are
# kept so a reviewer, a replay or a later phase model can read the whole thread shape.
CONTEXT_ONLY_SIGNALS = (
    "parcel_customs_vocab", "off_app_pay_request", "pre_screenshot_harvest", "urgency",
    "upi_vpa_share", "payment_claim", "refusal_to_meet",
)

# The caller maps a gate reject outside the three categorical-block categories to
# "hard_reject_<category>". ANY name with this prefix is consumed (threat and malware have
# their own tag, the rest fold into hard_reject_other), so a new gate category needs no
# engine change. The tuple lists today's categories so that a contract test can check
# names by membership; the prefix rule, not this list, is what the code applies.
HARD_REJECT_PREFIX = "hard_reject_"
_KNOWN_HARD_REJECT_CATEGORIES = (
    "threat", "malware", "fraud", "injection", "doxxing", "unspecified", "csam", "ncii",
    "extremism", "weapons", "drugs", "child_endangerment", "hate", "gore",
)
# A reject made while the gate ran in shadow mode arrives with this suffix. It was never
# enforced, so it must never be scored: such names are accepted and ignored.
IGNORED_SIGNAL_SUFFIX = "_shadow"

# Wave 2 account-level signals (contract W2 section 1). None of them is something the
# sender said: the risk service adds shared_linkage to a record whose identifier rings,
# and builds the other four from a report, a reviewer's label or the conversation
# reviewer's verdict, with `senderId` set to the account the signal is ABOUT. They are
# kept out of STATE_SEEDING_SIGNALS on purpose: they seed no per-sender stage.
#   shared_linkage           -> linked_identifier_ring    detail {hash, accounts, hashKind?}
#   user_report              -> reported_by_counterparty  detail {reporter}
#   review_confirmed         -> reviewer_confirmed_scam
#   conversation_review_flag -> conversation_review_scam  graded by the item's confidence
#   review_cleared           -> no tag: it takes that conversation's scored tags back
#                               out of the account (see process_signals)
# process_signals accepts the same five names directly, so a caller with no conversation
# event to hang a label on can feed the account in one call.
ACCOUNT_SIGNALS = (
    "shared_linkage", "user_report", "review_confirmed", "review_cleared",
    "conversation_review_flag",
)
REVIEW_CLEARED = "review_cleared"
_ACCOUNT_SIGNAL_TAG = {
    "shared_linkage": "linked_identifier_ring",
    "user_report": "reported_by_counterparty",
    "review_confirmed": "reviewer_confirmed_scam",
    "conversation_review_flag": "conversation_review_scam",
}
# An event carrying one of these is not a message, so it is not a turn: counting it would
# shift every turn-based rule (channel_shift_early, the went_dark window). shared_linkage
# is absent on purpose: it rides on the message whose identifier matched.
_NOT_A_MESSAGE = ("went_dark", "user_report", "review_confirmed", "review_cleared", "conversation_review_flag")

# Every signal name process_conversation reads (plus any other "hard_reject_<x>").
CONSUMED_SIGNALS = (
    STATE_SEEDING_SIGNALS + ("categorical_block",)
    + tuple(HARD_REJECT_PREFIX + c for c in _KNOWN_HARD_REJECT_CATEGORIES)
    + ACCOUNT_SIGNALS
)
# Every tag process_conversation can emit. template_reuse and unsolicited_first_contact are
# account tags with weights but no producer here, so they are deliberately absent.
DERIVED_TAGS = (
    "channel_shift_early", "contact_share_pre_milestone", "money_ask_no_milestone",
    "fee_escalation", "jumped_deposit", "identity_then_money", "categorical_block",
    "hard_reject_threat", "hard_reject_malware", "hard_reject_other",
    "remote_access_attempt", "authority_with_money", "offplatform_investment",
    "rail_switch", "refund_reversal", "went_dark_after_ask", "secrecy_with_ask",
    "linked_identifier_ring", "reported_by_counterparty", "reviewer_confirmed_scam",
    "conversation_review_scam", "paid_ask_ladder",
)

_AUTHORITY_SIGNALS = ("law_enforcement_persona", "identity_claim")
_AUTHORITY_ASKS = ("money_ask", "secrecy_request", "payee_asked_to_act")
# What a sender must have done recently for "then switched DOST off" to mean something.
# identity_claim is NOT one (contract W2 section 0, finding F3): saying who you are and
# then choosing a private chat is what an honest flat owner does, and with no ask behind
# it there is nothing for the switch to hide. A police or bank persona still counts.
_WENT_DARK_TRIGGERS = (
    "money_ask", "payee_asked_to_act", "remote_access_request", "law_enforcement_persona",
)
_WENT_DARK_TURNS = 20
_WENT_DARK_WINDOW_S = 30 * 60
# The turn arm is there for slow threads (an ask on Monday, DOST removed on Thursday, two
# messages in between). But turns only advance on screened messages, so a thread that went
# quiet stays "within 20 turns" for ever, and a privacy switch three months after an
# ordinary ask read as going dark. Past this age the ask is no longer what the switch is
# about: one velocity half-life, the engine's own measure of when a pattern is stale.
_WENT_DARK_TURNS_MAX_DAYS = FRAUD_VELOCITY_HALFLIFE_DAYS
# A switch to INCOGNITO after nothing but an ask (contract W3 section 4, finding W2-I8a).
# INCOGNITO is the default mode, and a home baker who takes an advance and flips the chat
# back to it is the commonest honest shape; on today's wire no milestone ever excuses her
# ask. So when money_ask is the only trigger in the window (however many messages carried
# it: "50% advance lagta hai" and then "950 bhej do" are one ask) and the switch is to
# INCOGNITO, the tag needs one more fact:
#   before the switch, inside the same window, by the same sender: urgency, a secrecy
#     request or an identity claim (payee_asked_to_act is a trigger of its own, so it
#     already counts);
#   after it, inside the window measured from the switch: the same sender asks or presses
#     again (_WENT_DARK_LATER_FACTS), or the counterparty says "paid" (payment_claim).
#     Only screened messages bring such a fact, and an INCOGNITO chat is sealed: dost-talk
#     runs the gate on none of its turns. So this arm fires only for a chat that comes back
#     under DOST (switched to DOST_LISTEN again) inside the window. On today's wire a lone
#     ask, nothing else before it, and a switch to INCOGNITO is NOT tagged, however the
#     money then moved: that is the cost of not tagging the honest baker, and it is an
#     owner's call to take it (finding ENG3-R2). The switch waits in `darkPending` for a
#     fact that will usually never come; the window bounds how long.
#     When the fact is the counterparty's "paid", the tag carries detail {"completedBy":
#     COMPLETED_BY_CLAIM}: dost-talk lets either side come back on the record per
#     message, so the counterparty alone decides whether it fires. The account layer
#     scores that form as hearsay (_THIRD_PARTY_TAGS, "claimed dark"), and the switch
#     keeps waiting for a fact of the sender's own, which then derives the plain tag
#     (finding W4-ENG-R2).
# Removing the invited agent is not a return to a default, so it keeps the one-ask rule. A
# went_dark that does not say which it was is read as INCOGNITO: that is the common case,
# and the reading that cannot tag the honest baker. The risk service must therefore pass
# the record's kind on (the event's `kind`, or the went_dark item's detail): without it
# every agent removal reads as INCOGNITO and loses the one-ask rule (finding ENG3-R3).
_WENT_DARK_SECOND_FACTS = ("urgency", "secrecy_request", "identity_claim")
_WENT_DARK_LATER_FACTS = ("money_ask", "payee_asked_to_act", *_WENT_DARK_SECOND_FACTS)
# A scheduled meeting stops excusing a plain ask this long after it was first recorded
# (audit MISS-14: milestones never expire, and "meeting scheduled" is the cheapest one to
# obtain). A week covers an ordinary "see you on Saturday"; no handover by then means the
# meeting is not what the money is for.
_MEETING_EXCUSE_DAYS = 7.0
# Advance-fee ladder on claimed payments (audit S10). The wire never carries a
# ledger_credit, so the original fee_escalation rule (a second ask after a credit) cannot
# fire; the counterparty saying "paid" is the evidence that does exist. A rung is an ask
# that follows the counterparty's payment_claim to the asker's previous ask.
#   3 rungs - ask, "paid", ask, "paid", ask. Two rungs is the most ordinary deal there is
#             (advance, then balance), and at 6.0 on top of the first ask (2.0) the tag
#             alone is "high": firing it there would send every two-stage sale to review.
#             The third paid-for ask is where a registration / GST / customs ladder
#             separates from it, after two payments instead of four.
#   7 days  - between one ask and the asker's next. Rent, tuition and other monthly asks
#             repeat the same shape for ever; a ladder climbs while the victim is still
#             on the hook. A longer silence ends it, whether or not the last ask was
#             paid for: the next ask starts again from the first rung.
_FEE_LADDER_RUNGS = 3
_FEE_LADDER_GAP_DAYS = FRAUD_VELOCITY_HALFLIFE_DAYS
# What the ladder is called depends on what else the asker did. "Paid" is only what the
# other person SAID, and three paid-for asks in a row are also repeat business (a flatmate,
# a tiffin customer) and a seller chasing a buyer who keeps claiming a payment that never
# arrives. So claims alone derive paid_ask_ladder, a commerce tag. It is fee_escalation,
# at the weight of the rule on a recorded credit, only when the asker also did one of
# these in the same conversation, within _FEE_LADDER_FACT_DAYS of the ask that completes
# the ladder: each is something an advance-fee, customs, loan-fee or task scam leans on
# and an ordinary repeat payee has no use for. `urgency` is deliberately absent: honest
# chats are full of it ("aaj hi"), and the seller chasing a fake payer is exactly the
# person who writes "please send it today". Nor is `identity_claim`: "main owner hoon" is
# what an honest landlord says in every chat, it is already counted as his own act
# (authority_with_money beside his ask), and as a grade here it turned the counterparty's
# two fake "paid" into a 6.0 fee_escalation of his own, "high" with no report and no
# reviewer (finding W4-ENG-R3). A police or army persona stays: that one is the scam.
_FEE_LADDER_SCAM_SHAPED = (
    "law_enforcement_persona", "parcel_customs_vocab", "secrecy_request",
    "off_app_pay_request", "payment_method_switch", "investment_pitch", "remote_access_request",
)
# Three rungs span at most two gaps; a fact up to one more gap before the first rung is
# still part of the same story. Older than that, it belongs to an earlier deal: a per-pair
# conversation lasts for ever, and "I am the owner" in January says nothing about the
# three bills settled in June.
_FEE_LADDER_FACT_DAYS = _FEE_LADDER_RUNGS * _FEE_LADDER_GAP_DAYS
# Bounds on wave-2 conversation state (echoed bytes must not grow without limit on junk).
_LINKAGE_KEEP = 32


def _hard_reject_tag(name: str) -> str | None:
    """The account tag for a "hard_reject_<category>" signal name; None for any other name."""
    if not name.startswith(HARD_REJECT_PREFIX) or name == HARD_REJECT_PREFIX:
        return None
    return name if name in ("hard_reject_threat", "hard_reject_malware") else "hard_reject_other"


def _utc_day(when: datetime) -> str:
    """The UTC calendar day ("YYYY-MM-DD") of an aware datetime: the day a daily tag, a
    same-act record and a linkage sighting are keyed on."""
    try:
        year, month, day = when.utctimetuple()[:3]
    except OverflowError:
        # Within a day of year 1 or 9999 the shift to UTC leaves the calendar. Such a
        # stamp is junk; its wall date keys it as well as anything and never raises.
        year, month, day = when.year, when.month, when.day
    return f"{year:04d}-{month:02d}-{day:02d}"


def _finite_number(value: Any) -> bool:
    """A real, finite number. bool is excluded: True is not a count or a confidence."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _detail_of(item: Any) -> dict[str, Any]:
    """An item's optional `detail` object; anything else reads as no detail."""
    detail = item.get("detail") if isinstance(item, dict) else None
    return detail if isinstance(detail, dict) else {}


def _linkage_accounts(detail: dict[str, Any]) -> int | None:
    """Ring size named by a shared_linkage detail, this account included. With no usable
    number it is the smallest ring: the risk service only reports an identifier that
    already rings. None when the number says there is no ring (fewer than 3 accounts)."""
    accounts = detail.get("accounts")
    if not _finite_number(accounts):
        return _LINKAGE_MIN_ACCOUNTS
    if accounts < _LINKAGE_MIN_ACCOUNTS:
        return None
    return int(min(accounts, _LINKAGE_HARD_ACCOUNTS * 1000))


def _linkage_share(accounts: int) -> float:
    """Fold share of a ring of `accounts`: 1.0 (pattern weight) at _LINKAGE_MIN_ACCOUNTS,
    rising in equal steps to _HARD_SHARE (hard-evidence weight) at _LINKAGE_HARD_ACCOUNTS."""
    span = _LINKAGE_HARD_ACCOUNTS - _LINKAGE_MIN_ACCOUNTS
    step = min(max(accounts, _LINKAGE_MIN_ACCOUNTS), _LINKAGE_HARD_ACCOUNTS) - _LINKAGE_MIN_ACCOUNTS
    return 1.0 + (_HARD_SHARE - 1.0) * step / span


def _joined_at(detail: dict[str, Any], sighted: datetime) -> datetime | None:
    """detail.newestJoinedAt of a shared_linkage sighting: when the newest account on the
    identifier first used it (finding W3-I6). None when absent or unreadable, and when it
    is later than the sighting that reports it: nobody joins a ring after it was counted,
    so such a stamp is junk, and read as growth it would keep a ring fresh for ever."""
    joined = _parse_iso(detail.get("newestJoinedAt"))
    if joined is None or joined > sighted:
        return None
    return joined


def _review_confidence(item: Any) -> float | None:
    """The conversation reviewer's confidence on an item: its own `confidence` (a signal
    item) or `detail.confidence` (a derived tag). None when neither is a number."""
    conf = item.get("confidence") if isinstance(item, dict) else None
    if not _finite_number(conf):
        conf = _detail_of(item).get("confidence")
    return float(conf) if _finite_number(conf) else None


def _review_share(item: Any) -> float | None:
    """Fold share of a conversation review flag: None below _REVIEW_MIN_CONFIDENCE (not
    acted on), 1.0 up to _REVIEW_HARD_CONFIDENCE, _HARD_SHARE from there. A flag with no
    confidence is the pattern grade: dost-talk forwards only flags of 0.7 and above, so
    the flag's presence says that much and no more."""
    conf = _review_confidence(item)
    if conf is None:
        return 1.0
    if conf < _REVIEW_MIN_CONFIDENCE:
        return None
    return _HARD_SHARE if conf >= _REVIEW_HARD_CONFIDENCE else 1.0


def _removes_agent(event: dict[str, Any], dark_items: list[dict[str, Any]]) -> bool:
    """Was this went_dark the removal of the invited agent, not a switch to INCOGNITO?
    Read from the event's `kind` or the went_dark item's detail ({"kind": "agent_removed"}
    or the removed {"agentId"}); anything else, no detail included, is a mode change."""
    if event.get("kind") == "agent_removed":
        return True
    for item in dark_items:
        detail = _detail_of(item)
        if detail.get("kind") == "agent_removed" or "agentId" in detail:
            return True
    return False


def _reporter_weight(detail: dict[str, Any]) -> float:
    """detail.reporterWeight of a report (contract W3 section 1): the risk service's trust
    in the reporter, 0 to 1, from the reporter's own standing. Absent, or not a finite
    number: 1.0, what every report weighed before reporters were judged (a value nobody
    can read must neither silence a report nor count it twice). Clamped into 0..1."""
    weight = detail.get("reporterWeight")
    if not _finite_number(weight):
        return 1.0
    return min(1.0, max(0.0, float(weight)))


def _fraud_error(conversation_id: str, message: str) -> Dict[str, Any]:
    return {"conversationId": conversation_id, "error": {"message": message, "willRetry": False}}


def process_conversation(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fold new events into one thread's stage state; derive sequence tags.

    Input:  {conversationId, state|None, events: [{ts, senderId, signals: [{name, confidence}],
             milestones: [name], textHash?, turnIndex?}]}  - events in order, NEW ones only.
    Output: ({conversationId, derivedTags: [{tag, profileId, ts, detail?}],
              accountSignals: [{tag, profileId, ts}], state}, metrics)

    Pure code, no AI; metrics is always {"models": []}; the input is never mutated. A derived
    tag fires at most once per (conversation, sender): the account layer counts per
    conversation, so firing it twice for the same sender would double count. The exceptions
    are FRAUD_DAILY_TAGS (the hard rejects), once per (conversation, sender, UTC day), and
    the wave-2 tags below, each on its own unit.

    Signal names: everything in CONSUMED_SIGNALS is read, as is any other name starting
    with HARD_REJECT_PREFIX. A name ending in "_shadow" is accepted and ignored, and any
    other unknown name is skipped without raising. An event carrying `went_dark`, or any
    of ACCOUNT_SIGNALS except shared_linkage, is not a message: it does not advance the
    turn counter.

    Account-level signals (ACCOUNT_SIGNALS, contract W2 section 1). `senderId` is the
    account the signal is ABOUT (for user_report the REPORTED account; the reporter is
    detail.reporter). A signal item may carry `detail`; without it every rule still works.
      shared_linkage           -> linked_identifier_ring, once per sender per identifier
                                  (detail.hash), again when detail.accounts has grown,
                                  when detail.newestJoinedAt is newer than any reported
                                  before, or on a later UTC day. Fewer than 3 accounts:
                                  nothing. newestJoinedAt rides on the tag's detail.
      user_report              -> reported_by_counterparty, once per (reporter, reported).
                                  A report naming the sender as its own reporter is dropped.
      review_confirmed         -> reviewer_confirmed_scam, once per conversation.
      conversation_review_flag -> conversation_review_scam, once per conversation, and once
                                  more when a later flag reaches the hard grade. Below
                                  confidence 0.7 it is ignored.
      review_cleared           -> no derived tag. It is returned in `accountSignals`, in the
                                  derived-tag shape, because process_signals must hear it
                                  (with its detail when that names an identifier: detail.hash).
    A wave-2 derived tag carries the `detail` process_signals grades and dedupes it by
    ({hash, accounts, hashKind?} / {reporter} / {confidence}). Pass `detail` through with
    the tag: without it the account layer falls back to the lowest grade and to
    once-per-conversation counting, which is safe but blunt.

    fee_escalation fires on a second ask after a recorded ledger_credit. The ladder of
    CLAIMED payments (audit S10) is an ask, the counterparty's payment_claim, an ask, a
    claim, an ask, each ask within _FEE_LADDER_GAP_DAYS of the asker's last one (a longer
    silence starts the count again), and no handover_confirmed on record. Its third rung
    derives paid_ask_ladder, and fee_escalation instead when the asker also did something
    scam-shaped in this conversation (_FEE_LADDER_SCAM_SHAPED, identity_claim not among them, within
    _FEE_LADDER_FACT_DAYS). A ladder that was paid_ask_ladder derives fee_escalation as
    well, once, when such a fact arrives while it is still being climbed; the account
    layer then counts the conversation as the heavier tag only.

    Milestones and asks (audit MISS-14). Only a milestone that legitimises MONEY excuses
    the ask rules: a recorded ledger_credit or handover_confirmed. meet_scheduled excuses
    the plain money_ask_no_milestone for _MEETING_EXCUSE_DAYS and never excuses
    identity_then_money. ledger_credit_small excuses nothing, and neither does a
    ledger_credit for a sender who claimed a small credit.

    Claimed small credits. A small_credit_mention is a CLAIM ("Rs 10 bheja hai, check
    karo") unless its own message also carries money_ask: that shape is a payee asking
    for a test payment ("pehle Re 1 bhejo, verify karne ke liye"), which claims nothing.
    refund_reversal needs a claim and then an ask by the same sender (state
    `creditClaimants`).

    went_dark_after_ask fires for a went_dark stamped at or after the sender's last
    trigger (_WENT_DARK_TRIGGERS; identity_claim is not one) and either within
    _WENT_DARK_WINDOW_S of it, or within _WENT_DARK_TURNS turns AND
    _WENT_DARK_TURNS_MAX_DAYS days of it. When money_ask is the only trigger in the
    window and the money is legitimised (handover_confirmed, or a ledger_credit that
    covers the sender), it does not fire: a paid seller choosing privacy hides nothing.
    When money_ask is the only trigger, unexcused, and the switch was to INCOGNITO (any
    went_dark that does not say it removed the agent), it needs a second fact
    (_WENT_DARK_SECOND_FACTS before the switch; a later ask or press by the sender, or the
    counterparty's payment_claim, after it). Waiting for one, the switch is kept in state
    `darkPending` and the tag fires on the event that brings the fact; an INCOGNITO chat is
    not screened, so that event can only come once the chat is back under DOST. When the
    fact is the counterparty's payment_claim the tag carries detail {"completedBy":
    "counterparty_claim"} (COMPLETED_BY_CLAIM), fires once in that form, and the switch
    keeps waiting: a later fact of the sender's own derives the tag again without it.
    authority_with_money from an identity_claim with no law_enforcement_persona by the
    same sender (so far) carries detail {"persona": "identity_claim"} (PERSONA_BY_CLAIM):
    scored the same, it backs no review flag (contract W5 section 2). The sender's first
    law_enforcement_persona after such a firing fires the tag once more without the detail.

    user_report may carry detail.reporterWeight (0..1, the risk service's trust in the
    reporter); it rides on the derived tag beside detail.reporter, clamped into 0..1.

    State written before wave 1 (no `senderSignals` / `dailyFired`) is still read: the
    legacy `stages`, `identityClaimants` and `moneyAskers` stand in for the per-sender record.
    State written before wave 2 (no `askLadder` / `linkage`) is read the same way: every
    known asker starts on the first rung of the claimed-payment ladder.
    """
    conversation_id = str(data.get("conversationId") or "")
    events = data.get("events")
    if not isinstance(events, list):
        return _fraud_error(conversation_id, "events must be a list"), {"models": []}

    prev = data.get("state")
    if prev is None:
        prev = {}
    elif not isinstance(prev, dict):
        return _fraud_error(conversation_id, "state must be an object"), {"models": []}
    # Echoed state is caller-stored bytes: every container is shape-checked so corruption degrades
    # to "empty", never to a raise. Only dict stages, str keys and a dict asker map are trusted.
    raw_stages = prev.get("stages")
    stages: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in (raw_stages if isinstance(raw_stages, dict) else {}).items()
                                          if isinstance(v, dict)}
    raw_fired = prev.get("fired")
    fired = {x for x in raw_fired if isinstance(x, str)} if isinstance(raw_fired, list) else set()
    raw_claimants = prev.get("identityClaimants")
    claimants = {x for x in raw_claimants if isinstance(x, str)} if isinstance(raw_claimants, list) else set()
    raw_askers = prev.get("moneyAskers")
    askers: Dict[str, str] = dict(raw_askers) if isinstance(raw_askers, dict) else {}
    if "moneyAskers" not in prev and "money_ask" in stages:
        # Legacy state predates the per-sender asker map: seed it from the first
        # recorded ask so fee_escalation still fires for the original asker. A
        # stage with no sender cannot seed it: skip, never raise.
        st = stages["money_ask"]
        if st.get("by") and st.get("ts"):
            askers = {st["by"]: st["ts"]}
    # senderSignals: {sender: {signal: {first, last, n}}}. `n` is THIS function's own turn
    # count at the last occurrence. The caller's turnIndex is not used for windows: it
    # resets on its own TTL (audit S12) and non-message events carry none.
    sender_signals: dict[str, dict[str, dict[str, Any]]] = {}
    raw_sender = prev.get("senderSignals")
    for who, sigs in (raw_sender if isinstance(raw_sender, dict) else {}).items():
        if isinstance(who, str) and isinstance(sigs, dict):
            kept = {n: dict(r) for n, r in sigs.items() if isinstance(n, str) and isinstance(r, dict)}
            if kept:
                sender_signals[who] = kept
    # dailyFired: {"tag|sender": "YYYY-MM-DD"}, the last UTC day a daily tag fired. One
    # entry per (tag, sender) however long the thread runs. A value that is not a date
    # is dropped: compared as a string it could block the tag for ever.
    raw_daily = prev.get("dailyFired")
    daily: dict[str, str] = {k: v for k, v in (raw_daily if isinstance(raw_daily, dict) else {}).items()
                             if isinstance(k, str) and isinstance(v, str) and len(v) == 10 and _parse_iso(v) is not None}
    # creditClaimants: {sender: ts of that sender's latest CLAIM of a small credit}.
    raw_credit = prev.get("creditClaimants")
    credit_claimants: dict[str, str] = {k: v for k, v in (raw_credit if isinstance(raw_credit, dict) else {}).items()
                                        if isinstance(k, str) and isinstance(v, str)}
    # askLadder: {asker: {rungs, last, claimed}}: the asker's rung on the claimed-payment
    # ladder, the ts of their latest ask, and whether a counterparty has said "paid" since.
    ask_ladder: dict[str, dict[str, Any]] = {}
    raw_ladder = prev.get("askLadder")
    if isinstance(raw_ladder, dict):
        for who, rung in raw_ladder.items():
            rungs = rung.get("rungs") if isinstance(rung, dict) else None
            if (isinstance(who, str) and isinstance(rungs, int) and not isinstance(rungs, bool)
                    and isinstance(rung.get("last"), str)):
                ask_ladder[who] = {"rungs": max(1, rungs), "last": rung["last"],
                                   "claimed": rung.get("claimed") is True}
    else:
        # State from before wave 2 kept each asker's FIRST ask only: one rung, nothing claimed.
        ask_ladder = {who: {"rungs": 1, "last": asked, "claimed": False}
                      for who, asked in askers.items() if isinstance(who, str) and isinstance(asked, str)}
    # linkage: {sender: {identifier hash: {accounts, day, joined?}}}: the ring size and UTC
    # day a shared identifier was last reported for that sender here ("" = no hash
    # supplied), and the newest join reported with it (detail.newestJoinedAt), if any.
    linkage: dict[str, dict[str, dict[str, Any]]] = {}
    raw_linkage = prev.get("linkage")
    for who, hashes in (raw_linkage if isinstance(raw_linkage, dict) else {}).items():
        if not (isinstance(who, str) and isinstance(hashes, dict)):
            continue
        rings = {h: {"accounts": int(r["accounts"]), "day": r["day"]} for h, r in hashes.items()
                 if isinstance(h, str) and isinstance(r, dict) and _finite_number(r.get("accounts"))
                 and isinstance(r.get("day"), str) and len(r["day"]) == 10 and _parse_iso(r["day"]) is not None}
        for h, r in rings.items():
            if _parse_iso(hashes[h].get("joined")) is not None:
                r["joined"] = hashes[h]["joined"]
        if rings:
            linkage[who] = rings
    # darkPending: {sender: {ts, n}}: a switch to INCOGNITO after a lone ask that waits for
    # its second fact (_WENT_DARK_SECOND_FACTS): when it was, and this function's turn count
    # then. Written only while one is waiting.
    raw_pending = prev.get("darkPending")
    dark_pending: dict[str, dict[str, Any]] = {
        who: {"ts": rec["ts"], "n": rec["n"]}
        for who, rec in (raw_pending if isinstance(raw_pending, dict) else {}).items()
        if isinstance(who, str) and isinstance(rec, dict) and _parse_iso(rec.get("ts")) is not None
        and isinstance(rec.get("n"), int) and not isinstance(rec.get("n"), bool)}
    try:
        turns = int(prev.get("turns") or 0)
    except (TypeError, ValueError, OverflowError):   # int(inf) is OverflowError
        turns = 0
    derived: List[Dict[str, Any]] = []
    account_signals: list[dict[str, Any]] = []

    def stage_ts(name: str) -> Optional[datetime]:
        st = stages.get(name)
        return _parse_iso(st.get("ts")) if isinstance(st, dict) else None

    def fire(tag: str, profile_id: str, ts: str, detail: dict[str, Any] | None = None) -> None:
        key = f"{tag}|{profile_id}"
        if key in fired:
            return
        fired.add(key)
        derived.append({"tag": tag, "profileId": profile_id, "ts": ts, **({"detail": detail} if detail else {})})

    def fire_daily(tag: str, profile_id: str, ts: str, when: datetime) -> None:
        key = f"{tag}|{profile_id}"
        day = _utc_day(when)
        last = daily.get(key)
        # Strictly later only: an out-of-order record for an EARLIER day must not re-fire,
        # or two days delivered out of order would count three times.
        if last is not None and day <= last:
            return
        daily[key] = day
        fired.add(key)   # so `fired` still answers "did this tag ever fire here"
        derived.append({"tag": tag, "profileId": profile_id, "ts": ts})

    def has(who: str, name: str) -> bool:
        """Did `who` ever send `name` in this conversation?"""
        if name in sender_signals.get(who, {}):
            return True
        # Pre-wave-1 state knows a sender only through these three records.
        if name == "identity_claim" and who in claimants:
            return True
        if name == "money_ask" and who in askers:
            return True
        st = stages.get(name)
        return name in _CONV_SIGNAL_STAGES and isinstance(st, dict) and st.get("by") == who

    def last_seen(who: str, name: str) -> tuple[datetime | None, int | None]:
        """(time, own turn count) of `who`'s most recent `name`; the turn is None for
        pre-wave-1 state, which stored the caller's turn clock or none at all."""
        rec = sender_signals.get(who, {}).get(name)
        if rec is not None:
            n = rec.get("n")
            return _parse_iso(rec.get("last")), n if isinstance(n, int) and not isinstance(n, bool) else None
        if name == "money_ask" and who in askers:
            return _parse_iso(askers.get(who)), None
        st = stages.get(name)
        if name in _CONV_SIGNAL_STAGES and isinstance(st, dict) and st.get("by") == who:
            return _parse_iso(st.get("ts")), None
        return None, None

    def in_dark_window(who: str, name: str, when: datetime) -> bool:
        """Is `who`'s most recent `name` inside the went_dark window of a switch at `when`:
        at or before it by the clock, and within _WENT_DARK_WINDOW_S, or within
        _WENT_DARK_TURNS turns AND _WENT_DARK_TURNS_MAX_DAYS days of it?"""
        seen_at, seen_n = last_seen(who, name)
        if seen_at is None:
            return False
        elapsed = (when - seen_at).total_seconds()
        # AFTER the fact, by the clock: a switch stamped before it says nothing about it,
        # whatever order the two records were delivered in.
        if elapsed < 0:
            return False
        # `0 <=` only matters for echoed state whose stored turn is ahead of `turns`.
        in_turns = (seen_n is not None and 0 <= turns - seen_n <= _WENT_DARK_TURNS
                    and elapsed <= _WENT_DARK_TURNS_MAX_DAYS * 86400.0)
        return in_turns or elapsed <= _WENT_DARK_WINDOW_S

    def scam_shaped(who: str, when: datetime) -> bool:
        """Did `who` do something an ordinary repeat payee has no use for
        (_FEE_LADDER_SCAM_SHAPED), near enough to `when` to belong to the same ladder?
        A fact with no time on record (pre-wave-1 state) is not assumed to be recent."""
        for name in _FEE_LADDER_SCAM_SHAPED:
            seen_at, _ = last_seen(who, name)
            if seen_at is not None and abs((when - seen_at).total_seconds()) <= _FEE_LADDER_FACT_DAYS * 86400.0:
                return True
        return False

    last_ts: Optional[str] = None
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ts = ev.get("ts")
        when = _parse_iso(ts)
        if when is None:
            logger.warning("process_conversation %s: skipping event with unparseable ts %r", conversation_id, ts)
            continue
        last_ts = ts
        sender = str(ev.get("senderId") or "")

        # Non-list signals/milestones are ignored: a bare int would raise, a bare string would
        # iterate its characters. A non-string name is no known signal. A "_shadow" name is a
        # reject the gate did not enforce: accepted, never recorded, never scored.
        raw_sigs = ev.get("signals")
        raw_ms = ev.get("milestones")
        sig_items = [s for s in raw_sigs if isinstance(s, dict)] if isinstance(raw_sigs, list) else []
        names = [s.get("name") for s in sig_items]
        names = [n for n in names if isinstance(n, str) and not n.endswith(IGNORED_SIGNAL_SUFFIX)]
        nameset = set(names)
        milestones = [m for m in raw_ms if m in _CONV_MILESTONES] if isinstance(raw_ms, list) else []

        # A mode change is not a message, and neither is a report, a reviewer's label or
        # the conversation reviewer's verdict: counting one would shift every turn-based rule.
        went_dark = "went_dark" in nameset
        if not nameset.intersection(_NOT_A_MESSAGE):
            turns += 1
        turn = ev.get("turnIndex") if isinstance(ev.get("turnIndex"), int) else turns

        if "identity_claim" in nameset:
            claimants.add(sender)
        # rail_switch needs an ask from an EARLIER event, so read this before recording.
        asked_before = has(sender, "money_ask")
        # authority_with_money may have fired marked as an identity claim (PERSONA_BY_CLAIM)
        # before this sender's first law-enforcement persona: read both before recording.
        persona_before = has(sender, "law_enforcement_persona")
        authority_before = f"authority_with_money|{sender}" in fired

        for name in names:
            if name in _SENDER_SIGNAL_SET:
                rec = sender_signals.setdefault(sender, {}).get(name)
                if rec is None:
                    sender_signals[sender][name] = {"first": ts, "last": ts, "n": turns}
                else:
                    rec["last"], rec["n"] = ts, turns

        # A small credit is not a credit: when the same event reports both rungs (the wire
        # vocabulary has no small rung, so a Rs 10 test can arrive as ledger_credit too),
        # the small one wins and no full credit is recorded from this event.
        small_now = "ledger_credit_small" in milestones
        for m in milestones:
            if m == "ledger_credit" and small_now:
                continue
            stages.setdefault(m, {"ts": ts, "turn": turn, "by": sender})

        for name in names:
            if name in _CONV_SIGNAL_STAGES:
                stages.setdefault(name, {"ts": ts, "turn": turn, "by": sender})

        # A small credit is CLAIMED only by a message that does not itself ask for money.
        # "Aap pehle 1 rupee bhejo verify karne ke liye" carries small_credit_mention AND
        # money_ask and is the gate's own accept/safe example: a payee asking for a test
        # payment, the ordinary UPI habit, not someone saying they sent one. Every mention
        # is still kept in senderSignals; only a claim feeds the rules below.
        if "small_credit_mention" in nameset and "money_ask" not in nameset:
            credit_claimants[sender] = ts

        priced = stage_ts("price_agreed")
        credit = stage_ts("ledger_credit")
        meeting = stage_ts("meet_scheduled")
        # Only money that really moved, or goods that really changed hands, make an ask
        # ordinary. A sender who talked up a small credit ("Rs 10 bheja hai, check karo")
        # does not get the credit as cover: that is the jumped-deposit opening move.
        money_legit = (stage_ts("handover_confirmed") is not None
                       or (credit is not None and sender not in credit_claimants))
        meeting_live = (meeting is not None
                        and (when - meeting).total_seconds() <= _MEETING_EXCUSE_DAYS * 86400.0)

        # A counterparty's "paid" answers every OTHER sender's standing ask; the next ask
        # by one of them is then a new rung of that asker's ladder (_FEE_LADDER_RUNGS).
        if "payment_claim" in nameset:
            for asker, rung in ask_ladder.items():
                asked = _parse_iso(rung.get("last"))
                if asker != sender and asked is not None and asked <= when:
                    rung["claimed"] = True

        if "money_ask" in nameset:
            askers.setdefault(sender, ts)
            if not money_legit:
                if not meeting_live:
                    fire("money_ask_no_milestone", sender, ts)
                # A meeting on the calendar does not explain why an "officer" needs money.
                if sender in claimants:
                    fire("identity_then_money", sender, ts)
            first_ask = _parse_iso(askers.get(sender))
            if credit is not None and first_ask is not None and first_ask < credit <= when:
                fire("fee_escalation", sender, ts)
            # The same escalation on CLAIMED payments (audit S10).
            rung = ask_ladder.get(sender)
            last_ask = _parse_iso(rung.get("last")) if rung else None
            if rung is None or last_ask is None:
                rung = ask_ladder[sender] = {"rungs": 1, "last": ts, "claimed": False}
            elif when >= last_ask:      # an ask delivered out of order climbs nothing
                # An ask long after the last one is a new deal (next month's rent), not
                # the next rung of this one, whether or not the last one was paid for:
                # left standing, the rungs of a ladder that went quiet in January were
                # climbed again, and graded again, by two asks in June.
                if (when - last_ask).total_seconds() > _FEE_LADDER_GAP_DAYS * 86400.0:
                    rung["rungs"] = 1
                elif rung["claimed"]:
                    rung["rungs"] += 1
                rung["last"], rung["claimed"] = ts, False
                # Judged on an ask that takes its place in the ladder, and only there: an
                # ask delivered out of order moved nothing, and one made after a silence
                # has just started again from the first rung, so neither can re-grade
                # what the ladder was. Goods that changed hands make the later asks
                # instalments, not fees. Claims alone are the commerce tag; with a
                # scam-shaped fact beside them the ladder is the fee escalation the
                # credit rule above looks for.
                if rung["rungs"] >= _FEE_LADDER_RUNGS and stage_ts("handover_confirmed") is None:
                    if scam_shaped(sender, when):
                        fire("fee_escalation", sender, ts)
                    elif f"fee_escalation|{sender}" not in fired:
                        fire("paid_ask_ladder", sender, ts)

        # The scam-shaped fact may come after the third rung ("...and customs will hold the
        # parcel unless"): the order of two messages must not pick the grade. Only while
        # the ladder is still being climbed, one gap from its last ask; after that the
        # fact belongs to whatever comes next. (For an ask that took its place in the
        # ladder this repeats the judgement above; for one delivered out of order it is
        # the only place the fact it carries is read.)
        if f"paid_ask_ladder|{sender}" in fired and nameset.intersection(_FEE_LADDER_SCAM_SHAPED):
            rung = ask_ladder.get(sender)
            last_ask = _parse_iso(rung.get("last")) if rung else None
            if (rung is not None and last_ask is not None and rung["rungs"] >= _FEE_LADDER_RUNGS
                    and abs((when - last_ask).total_seconds()) <= _FEE_LADDER_GAP_DAYS * 86400.0
                    and stage_ts("handover_confirmed") is None):
                fire("fee_escalation", sender, ts)

        if "payee_asked_to_act" in nameset or "money_ask" in nameset:
            small = stage_ts("ledger_credit_small")
            if small is not None and 0 <= (when - small).total_seconds() <= _JUMPED_DEPOSIT_WINDOW_S:
                fire("jumped_deposit", sender, ts)

        if "channel_shift_request" in nameset and turn <= 2:
            fire("channel_shift_early", sender, ts)

        if "contact_share" in nameset and priced is None:
            fire("contact_share_pre_milestone", sender, ts)

        # The gate already rejected this message on a categorical scam pattern
        # (payment manipulation / OTP request / phishing). The caller maps that
        # verdict to this signal name; it fires as an account tag directly.
        if "categorical_block" in nameset:
            fire("categorical_block", sender, ts)

        # Every other reject category. Several rejects in one day are one firing per tag.
        # When one message carries both a malware reject and remote_access_request, the
        # account layer counts them as one act whichever is folded first (_SAME_ACT_GROUP).
        for name in names:
            reject_tag = _hard_reject_tag(name)
            if reject_tag is not None:
                fire_daily(reject_tag, sender, ts, when)

        if "remote_access_request" in nameset:
            fire("remote_access_attempt", sender, ts)

        # The pair rules below are checked only on an event that brings one of the pair's
        # signals, so a tag fires on the message that COMPLETES the pattern (either order,
        # same message included) and never on unrelated chatter after an upgrade.
        if (nameset.intersection(_AUTHORITY_SIGNALS + _AUTHORITY_ASKS)
                and any(has(sender, n) for n in _AUTHORITY_SIGNALS)
                and any(has(sender, n) for n in _AUTHORITY_ASKS)):
            # With no law-enforcement persona the authority is only "main owner hoon": the
            # identity_then_money act, which honest landlords and sellers write. Same tag,
            # same weight; the detail tells the account layer it backs no review flag
            # (SCAM_CLASS_TAGS, finding W4-I3).
            fire("authority_with_money", sender, ts,
                 None if has(sender, "law_enforcement_persona") else {"persona": PERSONA_BY_CLAIM})
            # A persona the sender brings AFTER the pair completed marked ("courier company
            # se", the fee, then "Mumbai police"): the same facts in the other order fire
            # it plain, and the order of two messages must not pick the grade (finding
            # W5-ENG-R5). Fired once more, plain, on the sender's first persona; the account
            # layer folds it as the same act and only drops the mark. An unmarked firing
            # always had its persona before, so it is never repeated.
            if authority_before and not persona_before and "law_enforcement_persona" in nameset:
                derived.append({"tag": "authority_with_money", "profileId": sender, "ts": ts})

        if (nameset.intersection(("investment_pitch", "external_url", "channel_shift_request"))
                and has(sender, "investment_pitch")
                and (has(sender, "external_url") or has(sender, "channel_shift_request"))):
            fire("offplatform_investment", sender, ts)

        if "payment_method_switch" in nameset and asked_before:
            fire("rail_switch", sender, ts)

        # The SAME sender must claim the credit and then ask: an honest payer who sends a
        # Rs 1 test and a payee who then asks for the rest are two different people. A
        # claim is never recorded from a money_ask message, so a money_ask here always
        # FOLLOWS the claim. payee_asked_to_act may share the claim's message ("Rs 10
        # bheja hai, ab request accept karo"): the gate emits that signal only when the
        # reader is told to act because money is supposedly coming to them, which is
        # never how a payee asks for a test payment.
        credit_then_ask = (sender in credit_claimants
                           and bool(nameset.intersection(("money_ask", "payee_asked_to_act"))))
        if "overpay_or_return_request" in nameset or credit_then_ask:
            fire("refund_reversal", sender, ts)

        if (nameset.intersection(("secrecy_request", "money_ask"))
                and has(sender, "secrecy_request") and has(sender, "money_ask")):
            fire("secrecy_with_ask", sender, ts)

        # A switch to INCOGNITO that waits for its second fact (_WENT_DARK_SECOND_FACTS):
        # this event may bring it. Not the switch itself, nor anything stamped before it.
        if dark_pending and not went_dark:
            for who, pending in list(dark_pending.items()):
                elapsed = (when - _parse_iso(pending["ts"])).total_seconds()
                if elapsed < 0:
                    continue    # delivered out of order: it says nothing about after the switch
                if not (elapsed <= _WENT_DARK_WINDOW_S
                        or (turns - pending["n"] <= _WENT_DARK_TURNS
                            and elapsed <= _WENT_DARK_TURNS_MAX_DAYS * 86400.0)):
                    del dark_pending[who]   # out of reach for good: clock and turns only move on
                    continue
                claim_key = f"went_dark_after_ask|{who}|claim"
                if who == sender:
                    completes = bool(nameset.intersection(_WENT_DARK_LATER_FACTS))
                else:
                    completes = "payment_claim" in nameset and claim_key not in fired
                legit = (stage_ts("handover_confirmed") is not None
                         or (credit is not None and who not in credit_claimants))
                if completes and not legit:
                    if who == sender:
                        fire("went_dark_after_ask", who, ts)
                        del dark_pending[who]
                    else:
                        # The other side's word completed it: marked, once, and the switch
                        # stays pending so that the sender's own later ask or press still
                        # derives the plain tag (finding W4-ENG-R2).
                        fired.add(claim_key)
                        derived.append({"tag": "went_dark_after_ask", "profileId": who, "ts": ts,
                                        "detail": {"completedBy": COMPLETED_BY_CLAIM}})

        if went_dark:
            in_window = [t for t in _WENT_DARK_TRIGGERS if in_dark_window(sender, t, when)]
            # An ask that the money or the goods already explain is ordinary commerce, and
            # going private after it is an honest seller's privacy (finding F3). Any other
            # trigger in the window, however many asks came with it, still counts.
            if in_window and not (in_window == ["money_ask"] and money_legit):
                lone_ask = (in_window == ["money_ask"]
                            and not _removes_agent(ev, [s for s in sig_items if s.get("name") == "went_dark"])
                            and not any(in_dark_window(sender, f, when) for f in _WENT_DARK_SECOND_FACTS))
                if not lone_ask:
                    fire("went_dark_after_ask", sender, ts)
                elif f"went_dark_after_ask|{sender}" not in fired:
                    # One ask, then back to the default mode: nothing yet (W3 section 4).
                    dark_pending[sender] = {"ts": ts, "n": turns}

        # Wave 2 account-level signals (see ACCOUNT_SIGNALS). `sender` is the account the
        # signal is about; the detail rides on the derived tag for process_signals.
        for item in sig_items:
            name = item.get("name")
            if not isinstance(name, str) or name not in ACCOUNT_SIGNALS:
                continue
            detail = _detail_of(item)
            if name == "shared_linkage":
                accounts = _linkage_accounts(detail)
                if accounts is None:
                    continue    # one other account on the identifier is a couple, not a ring
                digest = detail.get("hash") if isinstance(detail.get("hash"), str) else ""
                day = _utc_day(when)
                joined = _joined_at(detail, when)
                rings = linkage.setdefault(sender, {})
                rec = rings.get(digest)
                known = _parse_iso(rec.get("joined")) if rec is not None else None
                newer_join = joined is not None and (known is None or joined > known)
                # Reported again only when the ring has grown, a newer account has joined it
                # (a mule's replaced burners: same size, new people, finding W3-I6) or on a
                # later UTC day. The account keeps ONE record per identifier and the newest
                # sighting replaces it, so a re-report refreshes that record and can never
                # add to it.
                if rec is not None and accounts <= rec["accounts"] and day <= rec["day"] and not newer_join:
                    continue
                rings[digest] = {"accounts": accounts, "day": max(day, rec["day"]) if rec else day}
                if joined is not None or known is not None:
                    rings[digest]["joined"] = max(j for j in (joined, known) if j is not None).isoformat()
                if len(rings) > _LINKAGE_KEEP:
                    del rings[min(rings, key=lambda h: rings[h]["day"])]
                ring_detail: dict[str, Any] = {"accounts": accounts}
                if joined is not None:
                    # Passed on for the account layer, which judges growth by it.
                    ring_detail["newestJoinedAt"] = joined.isoformat()
                if digest:
                    ring_detail["hash"] = digest
                if isinstance(detail.get("hashKind"), str):
                    ring_detail["hashKind"] = detail["hashKind"]
                fired.add(f"linked_identifier_ring|{sender}")
                derived.append({"tag": "linked_identifier_ring", "profileId": sender, "ts": ts,
                                "detail": ring_detail})
            elif name == "user_report":
                reporter = detail.get("reporter") if isinstance(detail.get("reporter"), str) else ""
                if reporter and reporter == sender:
                    # Nobody reports themself: this is a caller that put the REPORTER in
                    # senderId. Tagging would brand the person who pressed the button.
                    logger.warning("process_conversation %s: user_report names %r as both reporter and "
                                   "reported; dropped", conversation_id, sender)
                    continue
                base = f"reported_by_counterparty|{sender}"
                key = f"{base}|{reporter}"
                # Once per (reporter, reported). A report naming no reporter counts only
                # when nobody has reported this sender here yet: in a conversation between
                # two people it can only be the same person again.
                if key in fired or (not reporter and base in fired):
                    continue
                fired.update((base, key))
                report: dict[str, Any] = {"tag": "reported_by_counterparty", "profileId": sender, "ts": ts}
                said: dict[str, Any] = {"reporter": reporter} if reporter else {}
                if "reporterWeight" in detail:
                    # Checked here as on the account: caller junk must not ride out.
                    said["reporterWeight"] = _reporter_weight(detail)
                if said:
                    report["detail"] = said
                derived.append(report)
            elif name == "review_confirmed":
                fire("reviewer_confirmed_scam", sender, ts)
            elif name == "conversation_review_flag":
                share = _review_share(item)
                if share is None:
                    continue
                base = f"conversation_review_scam|{sender}"
                hard = share > 1.0
                # Once per conversation, and once more when a later review is confident
                # where the first was only suspicious: the account layer replaces the
                # lower grade with the higher one, it never adds the two.
                if f"{base}|hard" in fired or (not hard and base in fired):
                    continue
                fired.add(base)
                if hard:
                    fired.add(f"{base}|hard")
                flag: dict[str, Any] = {"tag": "conversation_review_scam", "profileId": sender, "ts": ts}
                confidence = _review_confidence(item)
                if confidence is not None:
                    flag["detail"] = {"confidence": confidence}
                derived.append(flag)
            else:
                # review_cleared derives no tag (contract W2 section 1), but the account
                # has to hear it: returned beside the tags, in their shape. A clear that
                # names a shared identifier keeps the name: without detail.hash the
                # account layer would clear this conversation and leave the ring.
                cleared: dict[str, Any] = {"tag": REVIEW_CLEARED, "profileId": sender, "ts": ts}
                if isinstance(detail.get("hash"), str) and detail["hash"]:
                    # Only what the account layer reads, checked as a ring's own detail
                    # is: caller junk (an infinite size, an object) must not ride out
                    # in the output.
                    ring_named: dict[str, Any] = {"hash": detail["hash"]}
                    if _finite_number(detail.get("accounts")) and _linkage_accounts(detail) is not None:
                        ring_named["accounts"] = _linkage_accounts(detail)
                    if isinstance(detail.get("hashKind"), str):
                        ring_named["hashKind"] = detail["hashKind"]
                    cleared["detail"] = ring_named
                account_signals.append(cleared)

    state = {"stages": stages, "fired": sorted(fired), "identityClaimants": sorted(claimants),
             "moneyAskers": askers, "turns": turns,
             "senderSignals": sender_signals, "dailyFired": daily,
             "creditClaimants": credit_claimants,
             "askLadder": ask_ladder, "linkage": linkage,
             "lastUpdated": last_ts or prev.get("lastUpdated")}
    if dark_pending:
        state["darkPending"] = dark_pending
    return {"conversationId": conversation_id, "derivedTags": derived,
            "accountSignals": account_signals, "state": state}, {"models": []}


_REPEAT_WINDOW_DAYS = 7.0
_REPEAT_MIN_COUNTERPARTIES = 3
_RECENT_KEEP_DAYS = 30.0
_CONV_SEEN_KEEP_DAYS = 180.0   # dedupe record outlives `recent`: outcomes land well after a thread's signals
# The prefix of the "conversation" the risk service names a ring's own review item by
# (contract W3 section 2): review_cleared on "linkage:<hash>" takes that ring off the
# account. It is a label on an identifier, never on a chat.
_LINKAGE_CONVERSATION_PREFIX = "linkage:"
# A reporter stays known for as long as their report still weighs: three outcome
# half-lives, after which an eighth of it is left. On the conversation window (180 days) a
# reporter was forgotten while 79% of the first report was still in the score, and the
# same person counted again every six months. Bounded, newest first: every entry is one
# account that pressed the button, and the report cap means the oldest add nothing new.
_REPORTER_KEEP_DAYS = 3 * FRAUD_OUTCOME_HALFLIFE_DAYS
_REPORTERS_KEEP = 1000
# Within one conversation the heavier of these replaces the lighter, never adds to it: the
# claimed-payment ladder is paid_ask_ladder until the asker does something scam-shaped,
# and fee_escalation from then on (see process_conversation).
_SUPERSEDED_BY = {"paid_ask_ladder": "fee_escalation"}
_SUPERSEDES = {heavier: lighter for lighter, heavier in _SUPERSEDED_BY.items()}
# Day part of a daily tag's dedupe key when the item carried no usable timestamp.
_UNDATED = "undated"


def _settle_same_act(tag: str, day: str, seen: list[Any], acts: dict[str, dict[str, Any]],
                     tag_states: dict[str, dict[str, float]], now: datetime) -> float:
    """Fraction (0-1) of `tag`'s weight to count for an item of UTC day `day`, in a
    conversation whose folded keys are `seen` (read BEFORE this item joins them).

    1.0 for a tag outside every _SAME_ACT_GROUP, and when no member of its group was
    folded for the same day: another day is another attempt (a repeated daily tag
    included), never discounted. Otherwise the conversation-day is ONE act carried by its
    top-ranked member (_act_rank):
      - a higher-ranked member is already folded: 0.0, this tag adds nothing;
      - else each lower-ranked member folded that day is taken back OUT of its own tag
        state, at what it is worth now, and this tag counts in full. The result is the
        same as if this tag had folded first, so fold order decides nothing.
    `acts` is the conversation's record of group folds, {seen key: {day, at, share}};
    `at` is the instant the fold was worth exactly `share`. A member with a day but no
    `at` was folded before these records existed: it cannot be taken back, so a
    higher-ranked tag adds only the difference in weight on top of it.
    """
    group = _SAME_ACT_GROUP.get(tag)
    if group is None:
        return 1.0
    same_day: list[tuple[str, dict[str, Any] | None]] = []
    for key in seen:
        if not isinstance(key, str):
            continue   # convSeen is echoed state: tolerate junk members
        other, _, key_day = key.partition("@")   # a daily tag is stored as "tag@day"
        if other == tag or _SAME_ACT_GROUP.get(other) != group:
            continue
        if key_day == _UNDATED:
            key_day = ""    # no day in the key: the act record below knows the day it was folded
        rec = acts.get(key)
        # A member whose day is unknown is not assumed to be today's.
        if (key_day or (rec.get("day") if rec else None)) == day:
            same_day.append((other, rec))
    rank = _act_rank(tag)
    if any(_act_rank(other) > rank for other, _ in same_day):
        return 0.0
    weight = FRAUD_WEIGHTS.get(tag, 1.0)
    share = 1.0
    for other, rec in same_day:
        at = _parse_iso(rec.get("at")) if rec else None
        if rec is None or at is None:
            if weight > 0.0:
                share = min(share, max(0.0, weight - FRAUD_WEIGHTS.get(other, 0.0)) / weight)
            continue
        st = tag_states.get(other)
        if st is not None:
            age = max(0.0, (now - at).total_seconds() / 86400.0)
            st["w"] = max(0.0, float(st.get("w", 0.0)) - rec["share"] * _fraud_recency_weight(age, other))
        rec["share"] = 0.0   # moved: a still heavier tag later must not take it back twice
    return share


def _risk_score(tag_states: dict[str, dict[str, float]], tenure_days: float,
                commerce_rates: dict[str, float] | None = None,
                reports: tuple[float, float] | None = None,
                review: float | None = None, claimed: float | None = None) -> float:
    """0-100. Weighted decayed mass through a saturating curve, discounted for
    young accounts. Outcome tags carry several times the weight of velocity tags
    by construction of FRAUD_WEIGHTS; the tenure discount is the fraud-side
    analogue of blending toward PRIOR_SCORE with PRIOR_WEIGHT virtual reviews.

    `commerce_rates` ({tag: 0-1}, from _commerce_rates) switches on volume normalisation:
    each FRAUD_COMMERCE_TAGS mass is multiplied by its rate and the tags together add at
    most _COMMERCE_CAP_MASS. None scores them like any other tag.

    Third-party evidence (a ring, uncorroborated reports, a loose review flag) only fills
    the room the account's own tags leave under _UNCORROBORATED_CEILING: see
    _THIRD_PARTY_TAGS. Every other tag is additive.

    `reports` is (corroborated, uncorroborated): what reported_by_counterparty is worth
    now in units of its weight, split by whether the account's own behaviour backs each
    report (_settle_reports). None reads the tag's whole `w` as uncorroborated.

    `review` is how much of conversation_review_scam's `w` comes from conversations with
    no act of the account's own beside the flag (_loose_review): that part is hearsay
    too. None (and 0) reads the whole flag as the account's own, as before wave 4.

    `claimed` is the same for went_dark_after_ask: the part completed by the counterparty's
    payment_claim with no act of the account's own beside it (_loose_review). And what
    paid_ask_ladder adds above the account's own commerce is the counterparty's claims:
    it is placed in the room first (see _THIRD_PARTY_TAGS)."""
    commerce = ladder = ring = loose = 0.0   # the classes with a rule of their own (reports below)
    plain = firm = 0.0                  # every other tag; `firm` is its never-discounted part
    cut = {_REVIEW_FLAG: review, _CLAIMED_DARK: claimed}
    for tag, st in tag_states.items():
        if tag == "reported_by_counterparty":
            continue                    # scored from `reports`
        part = FRAUD_WEIGHTS.get(tag, 1.0) * float(st.get("w", 0.0))
        unbacked = cut.get(tag)
        if unbacked:
            # The loose part moves out of `plain` into the room below; never more than
            # the tag holds, whatever the caller passed.
            moved = min(max(0.0, part), FRAUD_WEIGHTS.get(tag, 1.0) * float(unbacked))
            loose += moved
            part -= moved
        if tag in FRAUD_COMMERCE_SET:
            rated = part * commerce_rates.get(tag, 1.0) if commerce_rates is not None else part
            if tag == _CLAIMED_LADDER:
                ladder += rated
            else:
                commerce += rated
        elif tag == "linked_identifier_ring":
            ring += part
        else:
            plain += part
            if tag in FRAUD_OUTCOME_SET or tag in FRAUD_HARD_EVIDENCE_SET:
                firm += part
    if reports is None:
        reports = (0.0, float(tag_states.get("reported_by_counterparty", {}).get("w", 0.0)))
    report_weight = FRAUD_WEIGHTS["reported_by_counterparty"]
    backed_reports, hearsay = report_weight * reports[0], report_weight * reports[1]
    if not math.isfinite(commerce + ladder + ring + plain + backed_reports + hearsay + loose):
        # Checked before any cap: min() would turn an infinite mass into a tidy 4.5.
        return 0.0          # NaN/inf in echoed state is corruption, not evidence: it must never read as 'critical'
    # The ladder is rated and capped WITH the account's own commerce, exactly as before;
    # only what it adds above that commerce is the counterparty's claims.
    claims = commerce + ladder
    if commerce_rates is not None:
        commerce = min(commerce, _COMMERCE_CAP_MASS)
        claims = min(claims, _COMMERCE_CAP_MASS)
    claims = max(0.0, claims - max(0.0, commerce))
    # Hearsay (see _THIRD_PARTY_TAGS). Reports nothing in their own conversation backs add
    # only what they add ABOVE ordinary commerce: one report beside one bare ask is the
    # ask's 2.0 or the report's 2.6, whichever is more ("none"). Then reports and ring
    # together fill at most the room the account's own record leaves under the ceiling,
    # and nothing the account did elsewhere stretches it. A report its own conversation
    # backs is part of that record: it takes room, it does not make room.
    room = max(0.0, _UNCORROBORATED_CEILING - max(0.0, commerce) - max(0.0, plain) - backed_reports)
    # The claimed ladder first, and on top of commerce, where it stood up to wave 4: so
    # where it fits, the room left for everything below is exactly what it was. Where it
    # does not fit (beside an act of the account's own), the claims stop at the ceiling
    # (finding W4-ENG-R3).
    claims = min(claims, room)
    room -= claims
    commerce += claims
    # A loose review flag (contract W4 section 1) is placed first, ON TOP of commerce.
    # First: up to wave 3 it stood with the account's own tags, so the reports and the
    # ring keep exactly the room they had beside it, and no account scores higher than it
    # did (placed last, a flag that no longer filled `plain` let a ring in, undiscounted
    # on a young account). On top of commerce: the reviewer is only asked about a sender
    # already "elevated", and its flag is a verdict on the whole chat, not one more reading
    # of the ask that a report usually complains about. It keeps the young-account
    # discount of the pattern tag it is (it is not added to `firm`).
    loose = min(loose, room)
    room -= loose
    hearsay = min(max(0.0, hearsay - max(0.0, commerce)), room)
    ring = min(ring, room - hearsay)
    mass = plain + commerce + ring + hearsay + backed_reports + loose
    if mass <= 0.0:
        return 0.0          # also the case when a human clear outweighs the evidence
    tenure_factor = min(1.0, max(0.0, tenure_days) / RISK_TENURE_PRIOR_DAYS) if RISK_TENURE_PRIOR_DAYS > 0 else 1.0
    # Never discount an outcome tag: a confirmed fraud on a 1-day-old account is
    # still a confirmed fraud. Nor hard evidence (FRAUD_HARD_EVIDENCE_TAGS): a gate
    # reject or a ring membership is a fact, and rings live on day-old accounts.
    firm += ring + hearsay + backed_reports
    effective = firm + (mass - firm) * (0.5 + 0.5 * tenure_factor)
    score = 100.0 * (1.0 - math.exp(-effective / RISK_SCALE))
    return round(max(0.0, min(100.0, score)), 1)


def _was_critical(tag_states: dict[str, dict[str, float]], days_ago: float, tenure_days: float,
                  commerce_rates: dict[str, float] | None,
                  reports: tuple[float, float] | None = None,
                  review: float | None = None, claimed: float | None = None) -> bool:
    """Would the evidence in `tag_states` (and `reports`, `review` and `claimed`, as _risk_score reads
    them) have scored "critical" `days_ago` days ago?

    Every tag's weight is run back along its own half-life, a report along the clock it
    is on (outcome when corroborated, pattern when not). For evidence that was already
    there `days_ago` days ago that is exact; anything folded since is overstated, so the
    answer errs toward True (the caller keeps a ratchet it might have lifted). A ring is
    never worth more than the hard grade."""
    days_ago = max(0.0, days_ago)
    back: dict[str, dict[str, float]] = {}
    for tag, st in tag_states.items():
        faded = _fraud_recency_weight(days_ago, tag)
        if faded <= 0.0:
            return True
        w = float(st.get("w", 0.0)) / faded
        back[tag] = {"w": min(w, _HARD_SHARE) if tag == "linked_identifier_ring" else w}
    back_reports = None
    if reports is not None:
        backed = 0.5 ** (days_ago / FRAUD_OUTCOME_HALFLIFE_DAYS)
        hearsay = 0.5 ** (days_ago / FRAUD_VELOCITY_HALFLIFE_DAYS)
        if backed <= 0.0 or hearsay <= 0.0:
            return True
        back_reports = (reports[0] / backed, reports[1] / hearsay)
    # The loose parts run back on their tags' own clocks, like the tags.
    back_review = review / _fraud_recency_weight(days_ago, _REVIEW_FLAG) if review else review
    back_claimed = claimed / _fraud_recency_weight(days_ago, _CLAIMED_DARK) if claimed else claimed
    return _risk_score(back, tenure_days, commerce_rates, back_reports, back_review,
                       back_claimed) >= _tier_floor("critical")


def _tier_floor(tier: str) -> float:
    """The lowest score that reads as `tier` (RISK_TIERS holds each tier's upper bound)."""
    lower = 0.0
    for name, upper in RISK_TIERS:
        if name == tier:
            break
        lower = upper
    return lower


def _activity_volume(activity: Any) -> float | None:
    """How many conversations to rate the commerce tags against, from the caller's
    `activity` {conversations30d, counterparties30d}; None when it holds no usable count.

    The SMALLER of the two. A chat with DOST itself has no counterparty and costs nothing
    to open, so conversations alone would let an account dilute its own rate; distinct
    people are the denominator that is harder to inflate."""
    if not isinstance(activity, dict):
        return None
    counts = [float(activity[k]) for k in ("conversations30d", "counterparties30d")
              if _finite_number(activity.get(k)) and activity[k] >= 0]
    return min(counts) if counts else None


def _commerce_rates(folds: dict[str, dict[str, dict[str, Any]]], volume: float, now: datetime) -> dict[str, float]:
    """{commerce tag: rate in (0, 1]}: the share of the account's conversations of the last
    _ACTIVITY_WINDOW_DAYS that carry the tag, (k + PRIOR) / (n + PRIOR). k is counted here
    from the fold records; n is the caller's `volume`, never taken below k (a caller
    whose count lags must not push a rate above 1)."""
    cutoff = now.timestamp() - _ACTIVITY_WINDOW_DAYS * 86400.0
    tagged = dict.fromkeys(FRAUD_COMMERCE_TAGS, 0)
    for conv_folds in folds.values():
        for key, rec in conv_folds.items():
            # A record a reviewer cleared, or a heavier tag replaced (share 0), is not a
            # tagged conversation.
            if key in tagged and rec["share"] and rec["at"] >= cutoff:
                tagged[key] += 1
    prior = _ACTIVITY_PRIOR_CONVERSATIONS
    return {tag: (k + prior) / (max(volume, k) + prior) for tag, k in tagged.items()}


def _review_clears(tag: str) -> bool:
    """Does a reviewer's benign label on a conversation take `tag` back out of the account?

    Yes for what was INFERRED from the conversation (every pattern tag, the conversation
    reviewer's flag). No for hard evidence: the reviewer sees tags, never message text, so
    a label cannot overrule what the gate read in a message, and a ring is not a property
    of one conversation (it has a clear of its own: see _settle_linkage). No for settled
    outcomes (a lost dispute, an earlier confirmation). The report made in the
    conversation IS taken back, through its own record rather than a fold (_void_reports).

    These are also the only tags a fold record is kept for (state `folds`)."""
    if tag == "reported_by_counterparty":
        return False
    return tag not in FRAUD_HARD_EVIDENCE_SET and tag not in FRAUD_OUTCOME_SET


def _key_tag(key: str) -> str:
    """The tag of a convSeen key: "tag", "tag@day" (a daily tag) or "tag#unit" (a report)."""
    return key.partition("@")[0].partition("#")[0]


def _epoch(value: Any) -> float | None:
    """Seconds since the epoch from a stored instant: a number (how fold records are
    written) or an ISO string (how everything older is). None for anything else."""
    if _finite_number(value):
        return float(value)
    when = _parse_iso(value)
    return when.timestamp() if when is not None else None


def _clear_conversation(entry: dict[str, Any], folds: dict[str, dict[str, Any]],
                        tag_states: dict[str, dict[str, float]], now: datetime, cleared_at: float) -> bool:
    """review_cleared: take what this conversation's clearable tags still add back out of
    the account, each at its present (decayed) worth, and leave every other conversation's
    share of the same tags where it is. True when anything was taken back.

    Only what was stamped at or before `cleared_at` (epoch seconds, the label's own time):
    a reviewer clears what they were shown, so the same label delivered again next week
    takes nothing that derived in between. The dedupe keys stay, so a cleared tag cannot
    be folded again from a redelivery; a second clear finds shares of 0 and does nothing."""
    acts = entry.get("acts") or {}
    took = False
    for key in entry["tags"]:
        if not isinstance(key, str):
            continue
        tag = _key_tag(key)
        if not _review_clears(tag):
            continue
        rec = acts.get(key)
        if rec is None or "share" not in rec:
            rec = folds.get(key)
        folded = _epoch(rec.get("at")) if rec else None
        if folded is None or folded > cleared_at or not rec.get("share"):
            continue
        st = tag_states.get(tag)
        if st is not None:
            age = max(0.0, (now.timestamp() - folded) / 86400.0)
            st["w"] = max(0.0, float(st.get("w", 0.0)) - rec["share"] * _fraud_recency_weight(age, tag))
            took = True
        rec["share"] = 0.0
    return took


def _clear_linkage(linkage: dict[str, dict[str, Any]], cleared: datetime, digest: Any = None,
                   everything: bool = False, accounts: int | None = None) -> bool:
    """A reviewer judged a shared identifier benign (a family's UPI id, a shop's QR, a
    public id that sock accounts wrote as their own): mark the ring cleared AT ITS SIZE.
    True when a live ring was cleared.

    Which records: the one for `digest` (detail.hash of the clear), or all of them
    (`everything`: the account-level clear). Never by conversation: a ring is no property
    of a chat, and a caller may fold a ring under the chat its identifier was typed in.
    Only a ring last sighted at or before `cleared` (the label's own time): a redelivered
    old label must not clear a ring that formed or grew after the reviewer looked.

    A clear for an identifier there is no record of yet is remembered, as a record that
    is already cleared: the reviewer saw the ring on the caller's own tables, and the
    sighting they judged may still be on its way to this account. Its size is `accounts`
    (detail.accounts of the clear), else the smallest ring, so that a larger ring than
    anybody vouched for still counts when it arrives."""
    took = False
    cleared_at = cleared.timestamp()
    for key, rec in linkage.items():
        named = everything or (isinstance(digest, str) and bool(digest) and key == digest)
        sighted = _epoch(rec["at"])
        if named and sighted is not None and sighted <= cleared_at and rec.get("cleared", 0) < rec["accounts"]:
            rec["cleared"] = rec["accounts"]
            took = True
    if isinstance(digest, str) and digest and digest not in linkage:
        size = accounts if accounts is not None else _LINKAGE_MIN_ACCOUNTS
        linkage[digest] = {"accounts": size, "at": cleared.isoformat(), "cleared": size}
    return took


def _settle_linkage(linkage: dict[str, dict[str, Any]], now: datetime) -> float:
    """Prune the per-identifier records and return what linked_identifier_ring is worth
    now: the LARGEST live ring, never the sum (one account's phone and VPA shared with the
    same people are one fact). The tag's `w` is recomputed from the records on every call.

    Each record is its ring's share, fading on the pattern clock from `at`, the last time
    the ring GREW (contract W3 section 2). A sighting of a ring at the size it already had
    says nobody new joined, so it refreshes nothing: two throwaway accounts that paste an
    honest seller's identifier once leave a ring that is "none" within days, while a ring
    that keeps recruiting keeps being refreshed. A ring a reviewer cleared (`cleared` = its
    size when they did) is worth nothing for as long as it is no larger than that: a later
    sighting of the same ring stays cleared, a ring that has GROWN is new evidence and
    counts again at its new size."""
    worth: dict[str, float] = {}
    for key, rec in list(linkage.items()):
        age = max(0.0, (now - _parse_iso(rec["at"])).total_seconds() / 86400.0)
        if age > _CONV_SEEN_KEEP_DAYS:
            del linkage[key]    # 25 pattern half-lives: nothing is left of it
            continue
        if rec.get("cleared", 0) >= rec["accounts"]:
            worth[key] = 0.0
            continue
        worth[key] = _linkage_share(rec["accounts"]) * _fraud_recency_weight(age, "linked_identifier_ring")
    for key in sorted(worth, key=lambda k: worth[k], reverse=True)[_LINKAGE_KEEP:]:
        del linkage[key]
    return max(worth.values(), default=0.0)


def _carries_own(entry: dict[str, Any] | None, conv_folds: dict[str, dict[str, Any]],
                 scam_class: bool = False) -> bool:
    """Does a conversation carry a tag of the account's OWN behaviour that still stands
    (_CORROBORATING_SET: a pattern tag, a gate reject, a reviewer's confirmation)? A tag a
    reviewer cleared, or one folded at share 0 because a heavier tag already carried the
    act, does not count; ordinary commerce never does, nor does the conversation
    reviewer's flag (contract W4 section 1: the reviewer read what the other side said
    too, so its flag is backed by an act of the account's own, not a backing itself), nor
    a went_dark_after_ask the counterparty's "paid" completed (its fold record's `claim`:
    finding W4-ENG-R2).

    `scam_class`: the stricter question whether the conversation backs a review flag
    (contract W5 section 2, finding W4-I3): only SCAM_CLASS_TAGS count, and not an
    authority_with_money whose only persona was an identity claim (its act record's
    `persona`, PERSONA_BY_CLAIM): that is the identity_then_money act."""
    if entry is None:
        return False
    kinds = _SCAM_CLASS_SET if scam_class else _CORROBORATING_SET
    acts = entry.get("acts") or {}
    for key in entry["tags"]:
        if not isinstance(key, str) or _key_tag(key) not in kinds:
            continue
        if scam_class and (acts.get(key) or {}).get("persona") == PERSONA_BY_CLAIM:
            continue
        rec = acts.get(key)
        if rec is None or "share" not in rec:
            rec = conv_folds.get(key)
        if rec is not None and (("share" in rec and not rec["share"]) or rec.get("claim")):
            continue
        return True
    return False


def _loose_review(tag_states: dict[str, dict[str, float]], conv_seen: dict[str, dict[str, Any]],
                  folds: dict[str, dict[str, dict[str, Any]]], now: datetime, tag: str = _REVIEW_FLAG) -> float:
    """What conversation_review_scam is worth now, in units of its weight, from
    conversations that carry no scam-class act of the account's own beside the flag
    (_carries_own, scam_class): the reviewer's verdict on a chat where the account
    did nothing but ordinary commerce (contract W4 section 1, finding W3-I1), or nothing
    worse than a pattern tag honest accounts also write (contract W5 section 2, finding
    W4-I3). _risk_score scores that part as hearsay.

    With `tag` _CLAIMED_DARK, the same for went_dark_after_ask, counting only the folds the
    counterparty's claim completed (`claim`, finding W4-ENG-R2): the account's own part of
    those is an ask and a switch to the default mode.

    Read afresh on every call, never stored: an act of the account's own that lands in the
    conversation later backs the flag from then on, and a reviewer's clear of it takes the
    flag back with it (_clear_conversation). Each flag is worth its fold record's share on
    the tag's own clock; a flag with no record (pruned with its dedupe record, 25 half-lives
    on) is left with the account's own part. Never more than the tag holds."""
    st = tag_states.get(tag)
    worth = float(st.get("w", 0.0)) if st is not None else 0.0
    if worth <= 0.0:
        return 0.0
    loose = 0.0
    for conv, conv_folds in folds.items():
        rec = conv_folds.get(tag)
        if (rec is None or not rec["share"] or (tag != _REVIEW_FLAG and not rec.get("claim"))
                or _carries_own(conv_seen.get(conv), conv_folds, scam_class=tag == _REVIEW_FLAG)):
            continue
        age = max(0.0, (now.timestamp() - rec["at"]) / 86400.0)
        loose += rec["share"] * _fraud_recency_weight(age, tag)
    return min(worth, loose)


def _mark_corroborated(reports: dict[str, dict[str, Any]], conv_seen: dict[str, dict[str, Any]],
                       folds: dict[str, dict[str, dict[str, Any]]]) -> None:
    """Mark every live report whose conversation now carries the account's own behaviour
    (_carries_own) as corroborated. For good: what backs it is in the same conversation,
    and the one thing that can take that back, a reviewer's clear of the conversation,
    voids the report with it."""
    for rec in reports.values():
        conv = rec["conv"]
        if (not rec.get("corr") and not rec.get("void") and conv
                and _carries_own(conv_seen.get(conv), folds.get(conv, {}))):
            rec["corr"] = True


def _void_reports(reports: dict[str, dict[str, Any]], cleared_at: float, conv: str | None) -> tuple[bool, bool]:
    """A reviewer's benign label at `cleared_at` (epoch seconds) on conversation `conv`, or
    on the whole account (conv None: cleared_by_review). Returns (took, voided): a report
    that still weighed was voided; any report was.

    Void: the reports dated at or before the label that the reviewer judged. A label on a
    conversation judged that conversation, so it voids the report made in it, backed or
    not, and nothing else: a label on an accomplice's clean chat (RISK opens an item for
    every report) must not take back what the victims of the account's other chats said
    (finding ENG3-R4). The account-level clear judged everything and voids every earlier
    report. When a label leaves the account with no report standing, the account is
    cleared of reports: see _clear_reports."""
    took = voided = False
    for rec in reports.values():
        if rec.get("void") or rec["at"] > cleared_at:
            continue
        if conv is None or rec["conv"] == conv:
            took = took or bool(rec.get("corr")) or not rec.get("hold")
            voided = True
            rec["void"] = True
    return took, voided


def _clear_reports(reports: dict[str, dict[str, Any]], cleared_at: float, cleared: float | None) -> float | None:
    """The account is cleared of reports at `cleared_at` (epoch seconds) when a reviewer has
    judged every report dated up to then (contract W3 section 1: "after review_cleared for
    an account"): no report dated at or before it is left standing (backed, held or plain;
    after the account-level clear that is always so). Returns the new reportsClearedAt
    (`cleared`, the current one, when the account is not cleared).

    Clearing holds what new reporters say for _REPORT_HOLD_DAYS after it: recorded, scored
    only once backed (finding W2-I1: a seller whose six sock reports a reviewer worked
    through was taken back to "high" by three new ones the next day). Reports already on
    file that are dated inside that window are held too, so that the outcome does not
    depend on whether the label or the report was delivered first (finding ENG3-R7).

    A label that leaves another report standing clears nothing account-wide: the reviewer
    has not looked at that one, and an accomplice's chat labelled benign must not hold
    every victim's report for a month (finding ENG3-R4)."""
    if any(not rec.get("void") and rec["at"] <= cleared_at for rec in reports.values()):
        return cleared
    until = cleared_at + _REPORT_HOLD_DAYS * 86400.0
    for rec in reports.values():
        if not rec.get("void") and not rec.get("corr") and cleared_at < rec["at"] <= until:
            rec["hold"] = True
    return max(cleared_at, cleared if cleared is not None else cleared_at)


def _settle_reports(reports: dict[str, dict[str, Any]], conv_seen: dict[str, dict[str, Any]],
                    folds: dict[str, dict[str, dict[str, Any]]], now: datetime) -> tuple[float, float]:
    """(corroborated, uncorroborated): what the account's reports are worth now, in units
    of reported_by_counterparty's weight, each scaled by its reporterWeight. Prunes the
    records that can never weigh again. The tag's `w` is recomputed from these on every
    call, never accumulated.

    Corroborated (_mark_corroborated): the outcome clock, from the report's own time. Not
    corroborated: the pattern clock, and nothing at all while it is held (a report that
    arrived in the _REPORT_HOLD_DAYS after a benign label). Void: nothing, ever."""
    _mark_corroborated(reports, conv_seen, folds)
    backed = hearsay = 0.0
    for reporter, rec in list(reports.items()):
        age = max(0.0, (now.timestamp() - rec["at"]) / 86400.0)
        if rec.get("void") or (not rec.get("corr") and age > _CONV_SEEN_KEEP_DAYS):
            # Void, or unbacked and 25 pattern half-lives old with its conversation's
            # dedupe record gone (nothing can back it now). The reporter stays known in
            # `reporters`, so the same person still cannot report again.
            del reports[reporter]
        elif rec.get("corr"):
            backed += rec["w"] * 0.5 ** (age / FRAUD_OUTCOME_HALFLIFE_DAYS)
        elif not rec.get("hold"):
            hearsay += rec["w"] * 0.5 ** (age / FRAUD_VELOCITY_HALFLIFE_DAYS)
    return backed, hearsay


def _pin_legacy_folds(conv_seen: dict[str, dict[str, Any]], tag_states: dict[str, dict[str, float]],
                      anchor: datetime) -> dict[str, dict[str, dict[str, Any]]]:
    """Fold records for state written before they existed (no `folds`).

    Such state knows which conversations carry a tag and what the tag is worth in total,
    not what each conversation put in. Every conversation is pinned at the time it was
    last seen (the latest its fold can have happened) and all get the SAME share, scaled
    so that together they add up to exactly what the tag is worth at `anchor` (the
    state's own clock). Clearing one conversation then takes out its part and nobody
    else's. Pinned in full instead, a clear took an old conversation's whole nominal
    weight out of a tag whose mass was mostly a newer conversation's."""
    rows: dict[str, list[tuple[str, str, float, float]]] = {}
    for c, entry in conv_seen.items():
        acts = entry.get("acts", {})
        keys = [key for key in entry["tags"] if isinstance(key, str) and _review_clears(_key_tag(key))
                and "share" not in acts.get(key, {})]
        seen_at = _parse_iso(entry["ts"]) if keys else None
        if seen_at is None:
            continue
        for key in keys:
            tag = _key_tag(key)
            age = max(0.0, (anchor - seen_at).total_seconds() / 86400.0)
            rows.setdefault(tag, []).append((c, key, seen_at.timestamp(), _fraud_recency_weight(age, tag)))
    folds: dict[str, dict[str, dict[str, Any]]] = {}
    for tag, pinned in rows.items():
        worth = float(tag_states.get(tag, {}).get("w", 0.0))
        total = sum(row[3] for row in pinned)
        if worth <= 0.0 or total <= 0.0:
            continue
        share = min(1.0, worth / total)
        for c, key, seen_epoch, _ in pinned:
            folds.setdefault(c, {})[key] = {"at": seen_epoch, "share": share}
    return folds


def process_signals(data: dict[str, Any], activity: dict[str, Any] | None = None,
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fold conversation-derived fraud tags and outcomes into per-account state.

    Input:  {profileId, state|None, tenureDays?, now?, activity?,
             signals:  [{tag, conversationId, counterpartyId, createdAt|ts, detail?}],
             outcomes: [{tag, conversationId, createdAt|ts}]}
    Output: ({profileId, riskScore 0-100, riskTier, riskTags {tag: decayed w},
              repeatedAcross [tags seen from ≥3 counterparties in 7d], state}, metrics)

    tenureDays is the account's age in days: any number is accepted (numeric strings included) and
    a negative value clamps to 0. Omit it (or send null) when unknown: the account is then scored
    with NO young-account discount (RISK_TENURE_PRIOR_DAYS). An explicit 0 means a 0-day-old account
    and IS discounted. A non-numeric or non-finite value is an input error, returned in the same
    error shape as bad signals/state. Item timestamps are read from `createdAt`,
    falling back to `ts` (the key derivedTags[] carry) when `createdAt` is absent or unparseable;
    with neither, the item counts as now and a warning is logged.

    The output also carries `ratchet` (None, or {floor, since, applied, rawScore} while the
    tier ratchet is in force) and `activityApplied` (was the score volume-normalised).

    activity (the keyword, or data["activity"]): {"conversations30d": int,
    "counterparties30d": int} or None. None is the behaviour before wave 2: every tag is
    summed. With it, FRAUD_COMMERCE_TAGS are scored by rate and capped below "high"
    (audit ADV-06; see _ACTIVITY_PRIOR_CONVERSATIONS and _COMMERCE_CAP_MASS); every other
    tag stays additive, and the stored state is the same either way. An object with no
    usable count reads as None, with a warning.

    Wave 2 items (contract W2 section 1). An item is read by its `tag`, or by `name` when
    it is a raw signal item, and the five ACCOUNT_SIGNALS names are accepted for their
    tags, so a derived tag and the signal it came from are interchangeable here:
      linked_identifier_ring / shared_linkage - one record per identifier (detail.hash;
          without it, per conversation). A newer sighting sets the ring's size, and the
          tag is worth the largest live ring, graded by detail.accounts (3 = pattern
          weight, 5 or more = hard-evidence weight; absent = 3; under 3 = ignored). A
          ring fades on the 7-day pattern clock from the last sighting at which it GREW:
          seeing it again at the same size refreshes nothing, unless its
          detail.newestJoinedAt is later than that growth (a new account replaced one
          that left: finding W3-I6).
      reported_by_counterparty / user_report - once per reporter for this account
          (detail.reporter, else counterpartyId, else the conversation), for as long as
          the report weighs (_REPORTER_KEEP_DAYS). A report whose reporter is the profile
          itself is dropped. Scaled by detail.reporterWeight (0..1, default 1.0). Backed
          by the account's own behaviour in the same conversation it counts in full on
          the outcome clock; otherwise on the pattern clock and under the ceiling
          (_risk_score). A benign label on a conversation voids the report made in it
          (_void_reports); once no report is left standing the account is cleared of
          reports, and for _REPORT_HOLD_DAYS after that a new report scores only once
          backed (_clear_reports).
      reviewer_confirmed_scam / review_confirmed - once per conversation.
      conversation_review_scam / conversation_review_flag - once per conversation, graded
          by confidence (the item's own, or detail.confidence): 0.7 = pattern weight,
          0.85 = hard-evidence weight, lower = ignored, absent = pattern. A later higher
          grade replaces the lower one. It counts as the account's own only while the
          same conversation carries a scam-class tag of the account's own
          (SCAM_CLASS_TAGS, contract W5 section 2); otherwise it is third-party evidence
          (below, _loose_review). It backs no report either way. An authority_with_money
          with detail.persona "identity_claim" (PERSONA_BY_CLAIM) is not scam class here.
      review_cleared - no tag. Takes back what the pattern tags, the conversation review
          and the report folded under its conversationId still add (_review_clears); other
          conversations are untouched, and the cleared tags stay deduped. It clears what
          was stamped at or before its OWN createdAt/ts (now, when it has none): the same
          label delivered again takes nothing that derived since, and a tag the reviewer
          saw that is delivered after the label is covered by it. With detail.hash, or on
          the conversation "linkage:<hash>" (contract W3 section 2), it clears that
          identifier's ring instead, at the size it had (_settle_linkage), and voids no
          report; a ring is never cleared through a chat's conversationId. A clear for an
          identifier not sighted here yet is remembered at detail.accounts (absent: 3).

    Third-party evidence. What other people put on the account (a ring, reports that their
    own conversation does not back, a conversation reviewer's flag with no act of the
    account's own beside it, a went_dark_after_ask that the counterparty's "paid" completed
    (detail.completedBy "counterparty_claim") with no such act beside it, and what a claimed
    ladder adds above the account's own commerce) only fills the room the account's own
    record leaves under the top of "elevated" (_risk_score, _THIRD_PARTY_TAGS): it lifts an
    account at most to max(its own score, 58.8), never into "high". riskTags shows the same
    split: the hearsay part of conversation_review_scam and went_dark_after_ask is published
    under UNBACKED_TAGS (both in THIRD_PARTY_TAGS), the account's own part under the tag's
    name. A claimed went_dark_after_ask followed in the same conversation by the plain one
    (the sender's own second fact) is the account's own from then on.

    Tier ratchet (audit ADV-07). After a call that scores "critical", riskScore and
    riskTier are floored at RISK_RATCHET_FLOOR for RISK_RATCHET_DAYS. The cleared_by_review
    outcome (the account-level clear, which also clears every ring) lifts the floor. A
    review_cleared lifts it only when it took evidence back and what is left would not
    have been "critical" when the floor was set (_was_critical). Evidence that is still
    "critical" afterwards sets it again at once.

    Corrupt echoed state never raises: a fraudTagStates entry whose w/count is not a finite number
    is dropped with a warning; any other malformed container reads as empty.

    Counting. A tag counts once per conversation, except FRAUD_DAILY_TAGS (the hard rejects),
    which count once per conversation per UTC day of the item's own timestamp: a redelivery
    is still deduped, a new day's attempt accumulates (convSeen remembers such a tag as
    "tag@YYYY-MM-DD"). Tags in one _SAME_ACT_GROUP that land in one conversation on one UTC
    day (of the items' own timestamps) are one act: the conversation-day contributes the
    largest weight of the group, held on that tag whatever the fold order, so a lighter
    member's `w` may not grow at all, or may be taken back when the heavier one arrives
    (`w` is a decayed weight, not a count; `count` is still mentions). On different days
    every member counts in full. Decay is per family: velocity 7 days, categorical 30,
    outcome 540 (FRAUD_*_HALFLIFE_DAYS).

    State (opaque to the caller, echoed back next call):
      fraudTagStates: {tag: {count, w}}          — once per conversation (within _CONV_SEEN_KEEP_DAYS
                                                   days of this function last seeing it), decayed
      recent:         {tag: [{cp, ts}]}          — last 30 days, for the repeat rule
      denoms:         {conversations, moneyAskConversations}
      convSeen:       {conversationId: {tags, ts}} — dedupe; ts is the processing time this function last
                                                   saw the conversation, pruned _CONV_SEEN_KEEP_DAYS later.
                                                   A conversation that folded a _SAME_ACT_GROUP tag also
                                                   has `acts` {seen key: {day, at, share}} (_settle_same_act)
      lastUpdated
    Since wave 2 the state also has, each only when it holds something:
      folds      {conversationId: {seen key: {at, share}}}: when (epoch seconds) a key was
                 folded and how much of its tag's weight it put in. Only for keys a
                 review_cleared can take back (_review_clears) that have no `acts`
                 record; pruned with convSeen
      linkage    {identifier hash | "conv:<id>": {accounts, at, seen?, peak?, cleared?}}:
                 `at` when the ring last grew (its clock), `seen` the newest sighting when
                 that is later, `peak` its largest size when that is more than `accounts`,
                 `cleared` the ring's size when a reviewer cleared it
      reporters  {reporter id: processing ts}, kept _REPORTER_KEEP_DAYS, at most
                 _REPORTERS_KEEP (a backed report's reporter is the last to go)
      reports    {reporter id: {at, conv, w, corr?, hold?}}: each report that can still
                 weigh, `at` in epoch seconds, `w` its reporterWeight (_settle_reports).
                 Once its conversation's dedupe record is gone, `conv` is "" and `at`
                 the start of its UTC day (finding ENG3-R8)
      reportsClearedAt  epoch seconds of the latest label that cleared the account of
                 reports (_clear_reports)
      criticalAt when the account last scored "critical"
    and a convSeen record may carry `cleared` (epoch seconds of the latest review_cleared
    for that conversation).
    """
    profile_id = str(data.get("profileId") or "")
    signals = data.get("signals", []) or []
    outcomes = data.get("outcomes", []) or []
    if not isinstance(signals, list) or not isinstance(outcomes, list):
        return {"profileId": profile_id, "error": {"message": "signals/outcomes must be lists", "willRetry": False}}, {"models": []}

    now = _parse_iso(data.get("now")) or datetime.now(timezone.utc)
    # Absent/null tenure is "unknown", not "brand new": `or 0.0` would hand every such account the
    # maximum young-account discount. An explicit 0 is honoured.
    tenure_raw = data.get("tenureDays")
    try:
        tenure_days = RISK_TENURE_PRIOR_DAYS if tenure_raw is None else float(tenure_raw)
        if not math.isfinite(tenure_days):
            raise ValueError("non-finite")   # "nan"/"inf" parse as floats but are no tenure either
    except (TypeError, ValueError):
        return {"profileId": profile_id, "error": {"message": "tenureDays must be a number or null", "willRetry": False}}, {"models": []}
    # A negative tenure is nonsense; the safe direction is "brand new" (maximum discount), not an
    # error that would drop the evidence entirely.
    tenure_days = max(0.0, tenure_days)
    # An optional hint must never cost the evidence it rides beside: anything unusable
    # scores as if no activity had been supplied.
    if activity is None:
        activity = data.get("activity")
    volume = _activity_volume(activity)
    if activity is not None and volume is None:
        logger.warning("process_signals %s: activity %r has no usable count; scoring without it",
                       profile_id, activity)

    prev = data.get("state")
    if prev is None:
        prev = {}
    elif not isinstance(prev, dict):
        return {"profileId": profile_id, "error": {"message": "state must be an object", "willRetry": False}}, {"models": []}
    # Echoed state is caller-stored bytes: every container is shape-checked so corruption degrades
    # to "empty", never to a raise. A tag state whose w/count is not a finite number is evidence we
    # cannot trust — drop it (loudly): _risk_score would refuse the mass anyway, but the entry would
    # otherwise ride along in riskTags/state forever and json.dumps would emit Infinity/NaN.
    tag_states: Dict[str, Dict[str, float]] = {}
    raw_states = prev.get("fraudTagStates")
    for t, s in (raw_states if isinstance(raw_states, dict) else {}).items():
        try:
            w = float(s.get("w", 0.0) or 0.0) if isinstance(s, dict) else float("nan")
            count = int(s.get("count", 0) or 0) if isinstance(s, dict) else 0
        except (TypeError, ValueError, OverflowError):   # int(inf) is OverflowError
            w, count = float("nan"), 0
        if math.isfinite(w):
            tag_states[t] = {**s, "count": count, "w": w}
        else:
            logger.warning("process_signals %s: dropping corrupt fraudTagStates[%s]=%r", profile_id, t, s)
    raw_recent = prev.get("recent")
    recent: Dict[str, List[Dict[str, str]]] = {t: list(v) for t, v in (raw_recent if isinstance(raw_recent, dict) else {}).items()
                                               if isinstance(v, list)}
    conv_seen: Dict[str, Dict[str, Any]] = {}
    raw_seen = prev.get("convSeen")
    for c, v in (raw_seen if isinstance(raw_seen, dict) else {}).items():
        if isinstance(v, dict):   # anything else was never a dedupe record: ignore it, it is gone after this call
            tags = v.get("tags")
            conv_seen[c] = {"tags": list(tags) if isinstance(tags, list) else [], "ts": v.get("ts")}
            # `cleared`: when (epoch seconds) a reviewer last labelled this conversation
            # benign. A clearable tag stamped at or before it is covered by that label,
            # even one that is delivered afterwards.
            if "cleared" in v and _finite_number(v["cleared"]):
                conv_seen[c]["cleared"] = float(v["cleared"])
            # `acts` (see _settle_same_act). A record with no usable day is dropped; one
            # whose at/share is not usable keeps its day only: it still marks the day's
            # act as counted but can no longer be taken back.
            acts: dict[str, dict[str, Any]] = {}
            raw_acts = v.get("acts")
            for key, rec in (raw_acts if isinstance(raw_acts, dict) else {}).items():
                if not (isinstance(key, str) and isinstance(rec, dict) and isinstance(rec.get("day"), str)):
                    continue
                share = rec.get("share")
                if (_parse_iso(rec.get("at")) is not None and isinstance(share, (int, float))
                        and not isinstance(share, bool) and 0.0 <= share <= 1.0):
                    acts[key] = {"day": rec["day"], "at": rec["at"], "share": float(share)}
                else:
                    acts[key] = {"day": rec["day"]}
                if rec.get("persona") == PERSONA_BY_CLAIM:
                    acts[key]["persona"] = PERSONA_BY_CLAIM
            # A once-per-conversation group member folded before these records existed
            # (pre-wave-1 state) has no day. The nearest fact is the day this conversation
            # was last seen: pin it now, before this call restamps `ts`, so that later
            # traffic cannot drag an old fold forward to "today". (The date is parsed only
            # for a conversation that has such a member: almost none do.)
            undated = [key for key in conv_seen[c]["tags"]
                       if isinstance(key, str) and key in _SAME_ACT_GROUP and key not in acts]
            seen_at = _parse_iso(v.get("ts")) if undated else None
            if seen_at is not None:
                for key in undated:
                    acts[key] = {"day": _utc_day(seen_at)}
            if acts:
                conv_seen[c]["acts"] = acts
    # `folds`: {conversation: {seen key: {at, share}}} for every folded key a reviewer's
    # clear can take back (_review_clears) and that has no usable `acts` record: the
    # instant the fold was worth exactly `share` of its tag's weight. It is what lets a
    # clear take ONE conversation's tags back out (_clear_conversation) and what dates a
    # tagged conversation for the commerce rate. Hard evidence and settled outcomes get no
    # record: nothing would ever read one. Kept beside convSeen, not inside it, so a
    # dedupe record keeps its {tags, ts} shape. `at` is epoch seconds, a number: this is
    # the one container that grows with every conversation, and it is loaded on every
    # call, tier reads included, so it must not cost a date parse per record.
    folds: dict[str, dict[str, dict[str, Any]]] = {}
    raw_folds = prev.get("folds")
    for c, recs in (raw_folds if isinstance(raw_folds, dict) else {}).items():
        if c not in conv_seen or not isinstance(recs, dict):
            continue
        kept: dict[str, dict[str, Any]] = {}
        for key, rec in recs.items():
            if not (isinstance(key, str) and isinstance(rec, dict)):
                continue
            share, stamp = rec.get("share"), rec.get("at")
            # Two floats is what this function writes and what comes back from JSON: that
            # record is checked with two comparisons. Anything else (an ISO `at` from
            # before the change, an int, garbage) takes the careful path.
            if type(share) is not float or type(stamp) is not float or not math.isfinite(stamp):
                stamp = _epoch(stamp)
                if stamp is None or not _finite_number(share):
                    continue
                share = float(share)
            if 0.0 <= share <= _HARD_SHARE:     # False for NaN
                kept[key] = {"at": stamp, "share": share}
                if rec.get("claim") is True:
                    kept[key]["claim"] = True
        if kept:
            folds[c] = kept
    if "folds" not in prev:
        # State from before these records existed: pin them now, like the act day above.
        folds = _pin_legacy_folds(conv_seen, tag_states, _parse_iso(prev.get("lastUpdated")) or now)
    raw_denoms = prev.get("denoms")
    denoms = {}
    for k in ("conversations", "moneyAskConversations"):
        try:
            denoms[k] = int((raw_denoms.get(k) if isinstance(raw_denoms, dict) else 0) or 0)
        except (TypeError, ValueError, OverflowError):   # int(inf) is OverflowError
            denoms[k] = 0
    # Wave 2 containers. Each is absent from older state and then reads as empty.
    linkage: dict[str, dict[str, Any]] = {}
    raw_linkage = prev.get("linkage")
    for key, rec in (raw_linkage if isinstance(raw_linkage, dict) else {}).items():
        ring = _linkage_accounts(rec) if isinstance(rec, dict) and _finite_number(rec.get("accounts")) else None
        if isinstance(key, str) and ring is not None and _parse_iso(rec.get("at")) is not None:
            linkage[key] = {"accounts": ring, "at": rec["at"]}
            # `seen`: the newest sighting, when it is later than `at` (the last growth).
            if _parse_iso(rec.get("seen")) is not None:
                linkage[key]["seen"] = rec["seen"]
            # `peak`: the largest size the ring has had since it last grew past it.
            peak = _linkage_accounts({"accounts": rec["peak"]}) if _finite_number(rec.get("peak")) else None
            if peak is not None and peak > ring:
                linkage[key]["peak"] = peak
            # `cleared`: the ring's size when a reviewer judged the shared identifier
            # benign (_settle_linkage).
            if _finite_number(rec.get("cleared")) and rec["cleared"] >= _LINKAGE_MIN_ACCOUNTS:
                linkage[key]["cleared"] = int(min(rec["cleared"], _LINKAGE_HARD_ACCOUNTS * 1000))
    raw_reporters = prev.get("reporters")
    reporters: dict[str, str] = {k: v for k, v in (raw_reporters if isinstance(raw_reporters, dict) else {}).items()
                                 if isinstance(k, str) and _parse_iso(v) is not None}
    # Wave 3: one scoring record per report (_settle_reports). A record that is not
    # readable in every field is dropped: it can no longer be weighed.
    reports: dict[str, dict[str, Any]] = {}
    raw_reports = prev.get("reports")
    for reporter, rec in (raw_reports if isinstance(raw_reports, dict) else {}).items():
        if not (isinstance(reporter, str) and isinstance(rec, dict)):
            continue
        stamp, weight = _epoch(rec.get("at")), rec.get("w")
        if stamp is None or not _finite_number(weight) or not 0.0 <= weight <= 1.0 or not isinstance(rec.get("conv"), str):
            continue
        reports[reporter] = {"at": stamp, "conv": rec["conv"], "w": float(weight)}
        for flag in ("corr", "hold"):
            if rec.get(flag) is True:
                reports[reporter][flag] = True
    # State written by wave 2 kept a report as a fold record under its conversation
    # ("reported_by_counterparty#<reporter>", share 1.0, or 0.0 once cleared). Each becomes
    # a report record at full standing; the fold records themselves are no longer kept.
    report_prefix = "reported_by_counterparty#"
    for c, recs in folds.items():
        for key in [k for k in recs if k.startswith(report_prefix)]:
            rec = recs.pop(key)
            if "reports" not in prev and rec["share"]:
                reports.setdefault(key.removeprefix(report_prefix), {"at": rec["at"], "conv": c, "w": 1.0})
    folds = {c: recs for c, recs in folds.items() if recs}
    reports_cleared = float(prev["reportsClearedAt"]) if _finite_number(prev.get("reportsClearedAt")) else None
    critical_at = _parse_iso(prev.get("criticalAt"))

    # 1) Decay stored mass forward to now, per family. `now` is caller-supplied, so pin it to the
    #    stored clock first: it must never run backwards, or lastUpdated and the convSeen stamps would.
    last = _parse_iso(prev.get("lastUpdated"))
    if last is not None and last > now:
        now = last
    if last is not None:
        age = max(0.0, (now - last).total_seconds() / 86400.0)
        for tag, st in tag_states.items():
            st["w"] = st.get("w", 0.0) * _fraud_recency_weight(age, tag)
    if critical_at is not None and critical_at > now:
        critical_at = now   # a stamp ahead of the clock must not stretch the ratchet

    # 2) Fold new items, once per (conversation, tag) unless the tag has its own unit.
    lift_ratchet = False    # an account-level human clear: lifts the tier ratchet outright
    took_back = False       # a reviewer's clear took evidence out: the ratchet is looked at again
    for item in list(signals) + list(outcomes):
        if not isinstance(item, dict):
            continue
        # `tag` is the documented key. A raw wave-2 signal item ({name, confidence, detail})
        # is read too, under its signal name or under its tag's.
        name = item.get("tag")
        if not isinstance(name, str):
            name = item.get("name")
        if not isinstance(name, str):
            continue
        tag = _ACCOUNT_SIGNAL_TAG.get(name, name)
        if tag != REVIEW_CLEARED and tag not in FRAUD_TAGS:
            continue
        conv = str(item.get("conversationId") or "")
        detail = _detail_of(item)
        if tag == REVIEW_CLEARED and not conv and not (isinstance(detail.get("hash"), str) and detail["hash"]):
            # A reviewer's benign label on one conversation (or, for a ring, on one
            # identifier). Without either it names nothing: "" is the bucket every
            # id-less item shares, and clearing that would clear them all.
            logger.warning("process_signals %s: review_cleared without a conversationId; ignored", profile_id)
            continue
        # `createdAt` is the documented key; `ts` is what derivedTags[] carry. Fall back on PARSE
        # failure, not truthiness, so a garbage createdAt cannot mask a good ts — and neither key
        # silently scores a forwarded tag as brand new.
        created = _parse_iso(item.get("createdAt")) or _parse_iso(item.get("ts"))
        dated = created is not None
        if created is None:
            logger.warning("process_signals %s: %s in %s has no parseable createdAt/ts, treating as now",
                           profile_id, tag, conv)
            created = now
        # min(): an item stamped ahead of `now` is folded at its full weight NOW.
        folded = min(created, now)
        folded_at = folded.timestamp()
        age = max(0.0, (now - created).total_seconds() / 86400.0)

        if tag == REVIEW_CLEARED:
            # The label takes back what the reviewer was shown: whatever was stamped at or
            # before the label's own time. Read from the item, never assumed to be "now":
            # the same label delivered again later must not wipe what derived in between.
            digest = detail.get("hash")
            on_ring = conv.startswith(_LINKAGE_CONVERSATION_PREFIX)
            if on_ring and not (isinstance(digest, str) and digest):
                digest = conv.removeprefix(_LINKAGE_CONVERSATION_PREFIX)
            names_ring = isinstance(digest, str) and bool(digest)
            if conv and not on_ring:
                if not names_ring:
                    # A label on the account's conversation: the report made in it is void
                    # and, once no report is left standing, the account is cleared of
                    # reports (W3 section 1, _clear_reports). Backing is read first,
                    # before the clear below takes this conversation's own tags back.
                    _mark_corroborated(reports, conv_seen, folds)
                    took, voided = _void_reports(reports, folded_at, conv)
                    took_back = took_back or took
                    if voided:
                        reports_cleared = _clear_reports(reports, folded_at, reports_cleared)
                entry = conv_seen.get(conv)
                if entry is None:
                    # Nothing folded under this conversation yet. The label is remembered
                    # all the same: a tag the reviewer saw may still be on its way.
                    entry = conv_seen[conv] = {"tags": [], "ts": None}
                elif _clear_conversation(entry, folds.get(conv, {}), tag_states, now, folded_at):
                    took_back = True
                entry["ts"] = now.isoformat()
                entry["cleared"] = max(folded_at, entry.get("cleared", folded_at))
            # A ring is no property of a chat, so a label on a chat never touches it. A
            # label that names the identifier itself (detail.hash, or the ring's own
            # "linkage:<hash>" item) clears that ring, and is about nothing else.
            if _clear_linkage(linkage, folded, digest=digest, accounts=_linkage_accounts(detail)):
                took_back = True
            continue

        # Wave 2 tags with a unit or a grade of their own.
        share = 1.0
        seen_key = None
        report_by = None
        if tag == "linked_identifier_ring":
            ring = _linkage_accounts(detail)
            if ring is None:
                continue
            digest = detail.get("hash")
            key = digest if isinstance(digest, str) and digest else f"conv:{conv}"
            rec = linkage.get(key)
            joined = _joined_at(detail, folded)
            if rec is None:
                st = tag_states.setdefault(tag, {"count": 0, "w": 0.0})
                st["count"] = int(st.get("count", 0)) + 1
                linkage[key] = {"accounts": ring, "at": folded.isoformat()}
            else:
                # A newer sighting sets the size: a ring that grew is heavier and its clock
                # starts again (a new account joined), one that shrank is lighter and no
                # fresher, and the same ring seen again changes nothing (_settle_linkage).
                # "Newer" is judged against the newest sighting (`seen`), not the last
                # growth: a ring that shrank must not read as growing when the batch that
                # shrank it is delivered again. Two sightings at the same instant: the
                # larger size whichever was delivered first, on a clock restarted only if
                # that size is past the peak. An
                # older sighting changes nothing. A reviewer's clear of the identifier
                # outlives the sightings it was made on. Growth is judged against the
                # largest size since the last growth (`peak`): accounts that leave the
                # identifier and come back are nobody new, and must not restart the clock
                # on an account they want kept in view (W3 section 2).
                # A newer account on the identifier is growth too, whatever the size
                # (finding W3-I6): a mule whose aged-out burners are replaced by new ones
                # keeps a ring of three, and by size alone it faded while every burner was
                # flagged. "Newer" is a join after `at`: the ring last grew at `at`, and
                # every join it was told of then was at or before that sighting. A reviewer's
                # clear still goes by size (_settle_linkage): accounts replaced one for one
                # are a ring no larger than the one they vouched for.
                # At the instant of the newest sighting, growth past the peak is growth
                # as a newer join is: otherwise a sighting at the old size folded first
                # left the ring on its old clock and the order of two records at one
                # instant decided whether a real 4 -> 5 ring was refreshed (finding
                # W4-ENG-R5).
                newest = _parse_iso(rec.get("seen", rec["at"]))
                peak = max(rec["accounts"], rec.get("peak", 0))
                joined_since = joined is not None and joined > _parse_iso(rec["at"])
                if folded > newest or (folded == newest and (joined_since or ring > peak)):
                    if ring > peak or joined_since:
                        size = ring if folded > newest else max(ring, rec["accounts"])
                        rec["accounts"], rec["at"] = size, folded.isoformat()
                        rec.pop("seen", None)
                    else:
                        rec["accounts"], rec["seen"] = ring, folded.isoformat()
                elif folded == newest and ring > rec["accounts"]:
                    rec["accounts"] = ring
                rec.pop("peak", None)
                if peak > rec["accounts"]:
                    rec["peak"] = peak
            continue    # no convSeen record: its worth is settled from `linkage` below
        if tag == "reported_by_counterparty":
            reporter = detail.get("reporter")
            if not (isinstance(reporter, str) and reporter):
                reporter = item.get("counterpartyId")
            if not (isinstance(reporter, str) and reporter):
                reporter = f"conv:{conv}"
            if reporter == profile_id:
                logger.warning("process_signals %s: report in %s names the profile as its own reporter; dropped",
                               profile_id, conv)
                continue
            known = reporter in reporters
            reporters[reporter] = now.isoformat()   # restamped like convSeen: redelivery runs on this clock
            if known:
                continue
            seen_key = f"{tag}#{reporter}"
            report_by = reporter
        elif tag == "conversation_review_scam":
            share = _review_share(item)
            if share is None:
                continue
        # Completed by the counterparty's "paid", not by the sender (finding W4-ENG-R2).
        claim = tag == _CLAIMED_DARK and detail.get("completedBy") == COMPLETED_BY_CLAIM
        # An identity claim and no persona: backs no review flag (contract W5 section 2).
        by_claim = tag == "authority_with_money" and detail.get("persona") == PERSONA_BY_CLAIM
        entry = conv_seen.setdefault(conv, {"tags": [], "ts": None})
        # Stamp with processing time, not the item's createdAt: redelivery runs on this clock, and an
        # item already older than the keep window at delivery must still get a live dedupe record.
        entry["ts"] = now.isoformat()   # `now` is pinned to ≥ stored lastUpdated above (enforced, not assumed), so no max() needed
        seen = entry["tags"]
        # A daily tag's dedupe key carries the UTC day of the ITEM (not of this call), so a
        # redelivered item lands on the same key and a later day's attempt on a new one.
        # An item with no usable timestamp cannot claim a day: keyed to the processing
        # day, its redelivery tomorrow would count again. It gets one key per conversation.
        day = _utc_day(created)
        if seen_key is None:
            seen_key = tag if tag not in FRAUD_DAILY_SET else f"{tag}@{day if dated else _UNDATED}"
        if seen_key in seen:
            # Only a conversation review can still change: a later, more confident flag
            # REPLACES the lower grade (what is left of it comes out, the new one goes
            # in). A grade a reviewer cleared (share 0) stays cleared.
            rec = folds.get(conv, {}).get(seen_key)
            st = tag_states.get(tag)
            if (tag == "conversation_review_scam" and rec is not None and st is not None
                    and 0.0 < rec["share"] < share):
                held = max(0.0, (now.timestamp() - rec["at"]) / 86400.0)
                st["w"] = max(0.0, float(st.get("w", 0.0)) - rec["share"] * _fraud_recency_weight(held, tag))
                st["w"] += share * _fraud_recency_weight(age, tag)
                rec["at"], rec["share"] = folded_at, share
            elif tag == _CLAIMED_DARK and not claim and rec is not None:
                # The sender brought the second fact after the counterparty's claim had
                # completed it: the same switch, now the account's own. Same weight,
                # same clock; only the mark goes.
                rec.pop("claim", None)
            elif tag == "authority_with_money" and not by_claim:
                # The sender's persona arrived after the identity claim and the ask had
                # completed the pair marked: the same act, now scam class (finding
                # W5-ENG-R5). Only the mark goes.
                act = (entry.get("acts") or {}).get(seen_key)
                if act is not None:
                    act.pop("persona", None)
            continue
        if not seen:
            denoms["conversations"] = int(denoms.get("conversations", 0)) + 1
        labelled = entry.get("cleared")
        if labelled is not None and folded_at <= labelled and _review_clears(tag):
            # Stamped before a reviewer's benign label on this conversation, delivered
            # after it: the label already covers it. The key is recorded, so the tag is
            # deduped from here on, and nothing is added.
            share = 0.0
            if tag in _SAME_ACT_GROUP:
                entry.setdefault("acts", {})[seen_key] = {"day": day, "at": folded.isoformat(), "share": 0.0}
            else:
                folds.setdefault(conv, {})[seen_key] = {"at": folded_at, "share": 0.0}
                if claim:
                    folds[conv][seen_key]["claim"] = True
        elif tag in _SAME_ACT_GROUP:
            acts = entry.setdefault("acts", {})
            share = _settle_same_act(tag, day, seen, acts, tag_states, now)   # read BEFORE this tag joins the list
            acts[seen_key] = {"day": day, "at": folded.isoformat(), "share": share}
            if by_claim:
                acts[seen_key]["persona"] = PERSONA_BY_CLAIM
        else:
            heavier = _SUPERSEDED_BY.get(tag)
            # (`is not None`: echoed dedupe lists may hold junk, a null included.)
            if heavier is not None and heavier in seen:
                share = 0.0     # this conversation already counts as the heavier tag
            lighter = _SUPERSEDES.get(tag)
            rec = folds.get(conv, {}).get(lighter) if lighter else None
            if rec is not None and rec["share"]:
                # The heavier tag replaces the lighter one: what is left of the lighter
                # comes back out, so the conversation is never counted as both.
                st = tag_states.get(lighter)
                if st is not None:
                    held = max(0.0, (now.timestamp() - rec["at"]) / 86400.0)
                    st["w"] = max(0.0, float(st.get("w", 0.0)) - rec["share"] * _fraud_recency_weight(held, lighter))
                rec["share"] = 0.0
            if _review_clears(tag):
                folds.setdefault(conv, {})[seen_key] = {"at": folded_at, "share": share}
                if claim:
                    folds[conv][seen_key]["claim"] = True
        seen.append(seen_key)
        if report_by is not None:
            # The report's own record (_settle_reports). Dated at or before a benign label
            # on its conversation, the reviewer read it: void. Dated at or before the
            # account was cleared of reports (_clear_reports): void unless the account's
            # own behaviour in its conversation backs it. In the hold after that clearing:
            # scored once backed.
            filed: dict[str, Any] = {"at": folded_at, "conv": conv, "w": _reporter_weight(detail)}
            labelled = entry.get("cleared")
            reports[report_by] = filed
            if labelled is not None and folded_at <= labelled:
                # The label on its conversation came first; had the report, it would have
                # voided it and perhaps cleared the account (_clear_reports): the same now.
                filed["void"] = True
                reports_cleared = _clear_reports(reports, labelled, reports_cleared)
            elif reports_cleared is not None and folded_at <= reports_cleared:
                filed["corr" if _carries_own(entry, folds.get(conv, {})) else "void"] = True
            elif reports_cleared is not None and folded_at <= reports_cleared + _REPORT_HOLD_DAYS * 86400.0:
                filed["hold"] = True
        if tag == "money_ask_no_milestone":
            denoms["moneyAskConversations"] = int(denoms.get("moneyAskConversations", 0)) + 1
        if tag == "cleared_by_review":
            # The account-level human clear. It lifts the ratchet outright, and it is the
            # one clear that speaks for every identifier the account shares, and for every
            # earlier report.
            lift_ratchet = True
            _clear_linkage(linkage, folded, everything=True)
            _void_reports(reports, folded_at, None)
            reports_cleared = _clear_reports(reports, folded_at, reports_cleared)

        st = tag_states.setdefault(tag, {"count": 0, "w": 0.0})
        st["count"] = int(st.get("count", 0)) + 1
        st["w"] = float(st.get("w", 0.0)) + share * _fraud_recency_weight(age, tag)

        cp = item.get("counterpartyId")
        if isinstance(cp, str) and cp:
            recent.setdefault(tag, []).append({"cp": cp, "ts": created.isoformat()})

    # 3) Prune `recent` and `convSeen` to their keep windows; compute the repeat rule.
    keep_cutoff = now.timestamp() - _RECENT_KEEP_DAYS * 86400.0
    conv_seen_cutoff = now.timestamp() - _CONV_SEEN_KEEP_DAYS * 86400.0
    repeat_cutoff = now.timestamp() - _REPEAT_WINDOW_DAYS * 86400.0
    repeated: List[str] = []
    for tag, entries in list(recent.items()):
        # An entry needs a str counterparty (the fold only ever writes str; anything else is corrupt
        # and would be silently counted or raise as unhashable) AND a parseable ts. Treating a
        # missing ts as `now` would mean it never ages out and counts toward repeatedAcross forever.
        dated = [(x, _parse_iso(x.get("ts"))) for x in entries
                 if isinstance(x, dict) and isinstance(x.get("cp"), str) and x["cp"]]
        kept = [x for x, when in dated if when is not None and when.timestamp() >= keep_cutoff]
        recent[tag] = kept
        cps = {x["cp"] for x, when in dated if when is not None and when.timestamp() >= repeat_cutoff}
        if len(cps) >= _REPEAT_MIN_COUNTERPARTIES:
            repeated.append(tag)
        if not kept:
            del recent[tag]
    for conv, entry in list(conv_seen.items()):
        entry_ts = _parse_iso(entry.get("ts"))
        if entry_ts is None or entry_ts.timestamp() < conv_seen_cutoff:
            del conv_seen[conv]   # dedupe record ages out on its own, longer window; counts and w are unaffected

    for conv in [c for c in folds if c not in conv_seen]:
        del folds[conv]             # a fold record lives exactly as long as its dedupe record
    reporter_cutoff = now.timestamp() - _REPORTER_KEEP_DAYS * 86400.0
    for reporter, stamp in list(reporters.items()):
        if _parse_iso(stamp).timestamp() < reporter_cutoff:
            del reporters[reporter]     # an eighth of that report is left: the same person may report again
    if len(reporters) > _REPORTERS_KEEP:
        # Over the cap the least telling go first, newest kept within each rank: a report
        # backed in its own conversation last, one that still weighs next, then the rest
        # (void, held, weighed at nothing). By time alone, a thousand sock reports weighed
        # at 0 pushed a confirmed scammer's victims out, and their backed reports with
        # them (finding ENG3-R6). Backing is read now, before the cut.
        _mark_corroborated(reports, conv_seen, folds)

        def rank(reporter: str) -> tuple[int, datetime]:
            rec = reports.get(reporter)
            weighs = rec is not None and not rec.get("void") and rec["w"] > 0.0
            level = 2 if weighs and rec.get("corr") else 1 if weighs and not rec.get("hold") else 0
            return level, _parse_iso(reporters[reporter])
        for reporter in sorted(reporters, key=rank, reverse=True)[_REPORTERS_KEEP:]:
            del reporters[reporter]
    for reporter in [r for r in reports if r not in reporters]:
        del reports[reporter]           # a report lives no longer than its reporter is known
    for rec in reports.values():
        if rec["conv"] and rec["conv"] not in conv_seen:
            # Its conversation's dedupe record is gone (_CONV_SEEN_KEEP_DAYS), and with it
            # everything the risk service kept of that chat (RISK_RETENTION_DAYS): nothing
            # can raise a label on it now. A backed report keeps its weight, not the link
            # from reporter to chat to minute (finding ENG3-R8). An unbacked one is past
            # _CONV_SEEN_KEEP_DAYS too and goes in _settle_reports.
            rec["conv"] = ""
            rec["at"] -= rec["at"] % 86400.0
    # The report tag is recomputed from its records on every call, never accumulated.
    report_worth = _settle_reports(reports, conv_seen, folds, now)
    if reports or "reported_by_counterparty" in tag_states:
        tag_states.setdefault("reported_by_counterparty", {"count": 0, "w": 0.0})["w"] = sum(report_worth)
    # The ring tag is recomputed from its records on every call, never accumulated.
    if linkage or "linked_identifier_ring" in tag_states:
        ring_state = tag_states.setdefault("linked_identifier_ring", {"count": 0, "w": 0.0})
        ring_state["w"] = _settle_linkage(linkage, now)

    # 4) Score. With `activity`, the commerce tags are scored by rate and capped.
    rates = _commerce_rates(folds, volume, now) if volume is not None else None
    review_loose = _loose_review(tag_states, conv_seen, folds, now)
    dark_loose = _loose_review(tag_states, conv_seen, folds, now, tag=_CLAIMED_DARK)
    raw_score = _risk_score(tag_states, tenure_days, rates, report_worth, review_loose, dark_loose)

    # 5) Tier ratchet (RISK_RATCHET_DAYS). The floor is applied to the score, so that
    #    riskScore and riskTier never disagree for a caller that reads only one of them.
    if (took_back and not lift_ratchet and critical_at is not None
            and not _was_critical(tag_states, (now - critical_at).total_seconds() / 86400.0, tenure_days, rates,
                                  report_worth, review_loose, dark_loose)):
        # A reviewer cleared evidence, and what is left would not have been "critical" on
        # the day the ratchet was set: the cleared evidence is what the ratchet stood on,
        # so it goes with it. A benign label on any OTHER conversation (an accomplice's
        # clean chat, one the account never had a tag in) leaves the floor where it is.
        lift_ratchet = True
    if lift_ratchet:
        critical_at = None
    if raw_score >= _tier_floor("critical"):
        critical_at = now
    score = raw_score
    ratchet = None
    if critical_at is not None and (now - critical_at).total_seconds() < RISK_RATCHET_DAYS * 86400.0:
        floor = _tier_floor(RISK_RATCHET_FLOOR)
        ratchet = {"floor": RISK_RATCHET_FLOOR, "since": critical_at.isoformat(),
                   "applied": raw_score < floor, "rawScore": raw_score}
        score = max(raw_score, floor)
    else:
        critical_at = None
    tier = next(name for name, upper in RISK_TIERS if score < upper)
    risk_tags = {t: round(float(s.get("w", 0.0)), 4) for t, s in tag_states.items() if s.get("w", 0.0) > 1e-6}
    # The own part under the tag's name, the hearsay part under UNBACKED_TAGS: a caller
    # that reads riskTags for "the account's own behaviour" must see the split the score
    # makes (finding W4-ENG-R1).
    for tag, part in ((_REVIEW_FLAG, review_loose), (_CLAIMED_DARK, dark_loose)):
        if part > 1e-6 and tag in risk_tags:
            own = float(tag_states[tag].get("w", 0.0)) - part
            risk_tags.pop(tag)
            if own > 1e-6:
                risk_tags[tag] = round(own, 4)
            risk_tags[UNBACKED_TAGS[tag]] = round(part, 4)

    state = {
        "fraudTagStates": tag_states,
        "recent": recent,
        "convSeen": conv_seen,
        "denoms": denoms,
        "lastUpdated": now.isoformat(),
    }
    # Written only when they hold something.
    if folds:
        state["folds"] = folds
    if linkage:
        state["linkage"] = linkage
    if reporters:
        state["reporters"] = reporters
    if reports:
        state["reports"] = reports
    if reports_cleared is not None:
        state["reportsClearedAt"] = reports_cleared
    if critical_at is not None:
        state["criticalAt"] = critical_at.isoformat()
    return {
        "profileId": profile_id,
        "riskScore": score,
        "riskTier": tier,
        "riskTags": risk_tags,
        "repeatedAcross": sorted(repeated),
        "ratchet": ratchet,
        "activityApplied": rates is not None,
        "state": state,
    }, {"models": []}


# ── Main Function ────────────────────────────────────────────────────────────

def _error_result(profile_id: str, message: str) -> Dict[str, Any]:
    """Error payload — no reputation/score/tags/state, just the failure.

    Shape mirrors the protocol's dostError ({message, willRetry}). The backend
    detects a failed profile by the presence of `error` and leaves its stored
    state untouched.
    """
    return {"profileId": profile_id, "error": {"message": message, "willRetry": True}}


def process_reputation(data: Any) -> Any:
    """Update a profile's reputation from its NEW reviews. Returns ``(output, metrics)``.

    Like DAS/DPA engine calls (``response, metrics = ...``), the reputation
    payload and the token metrics come back as siblings, not nested:
        output, metrics = process_reputation(profile)
    `output` is one result dict (or a list, if a list of profiles was passed);
    `metrics` is the per-model token usage for the whole call ({"models": [...]}).

    Incremental & O(1) per new review — it does NOT re-read the full history:
      - `profile["reviews"]` is only the NEW review(s) since last time.
      - `profile["state"]` is the compressed history the backend stored last
        call (per-tag decayed accumulators + lastUpdated + totalReviews). New
        profile → omit it. The backend stores it opaquely and echoes it back;
        it never has to parse it.
      - Each call decays the stored accumulators forward to now, folds in only
        the new review(s), and returns the updated `state` inside `output`.
    """
    now = datetime.now(timezone.utc)
    meter = _TokenMeter()  # exact per-model token usage for the whole call
    if isinstance(data, list):
        output = [_process_one(p, now, meter) for p in data]
    else:
        output = _process_one(data, now, meter)
    return output, meter.to_dict()


def _process_one(profile: Dict[str, Any], now: datetime, meter: "_TokenMeter") -> Dict[str, Any]:
    profile_id = profile.get("profileId", "")
    about = (profile.get("about") or "").strip()
    new_reviews = profile.get("reviews", []) or []

    # Load the compressed history the backend echoed back (empty for new profile).
    state = profile.get("state") or {}
    tag_states: Dict[str, Dict[str, float]] = {
        tag: dict(st) for tag, st in (state.get("tagStates") or {}).items()
    }
    total_reviews = int(state.get("totalReviews") or 0)

    # 1) Age the stored accumulators forward to now (before folding in new ones).
    last_updated = _parse_iso(state.get("lastUpdated"))
    if last_updated is not None:
        _decay_state(tag_states, max(0.0, (now - last_updated).total_seconds() / 86400.0))

    # 2) Fold in ONLY the new review(s). A tag counts once per review — the AI
    #    returns each tag at most once per review, so "bad bad bad" is still one.
    for review in new_reviews:
        review_text = review.get("description", "").strip()
        if not review_text:
            continue
        tags = _extract_tags_from_review(review_text, meter)
        if tags is None:
            # AI couldn't read the review. Don't fabricate a reputation and don't
            # touch the stored state — return an error so the backend keeps the
            # old state and can retry. (None = failure; {} = genuinely no tags.)
            return _error_result(profile_id, "tag extraction failed")
        total_reviews += 1
        if not tags:  # {} — review had no taggable content, still a real review
            continue
        age_days = _review_age_days(review, now)  # ~0 for a fresh review
        for raw_tag, intensity in tags.items():
            tag = _plain(raw_tag)  # store/score without the '#'
            is_neg = tag in NEGATIVE_PLAIN
            rw = _recency_weight(age_days, is_neg)
            adjusted = (5.0 - intensity) if is_neg else intensity
            st = tag_states.setdefault(tag, {"count": 0, "intensitySum": 0.0, "w": 0.0, "s": 0.0})
            st["count"] += 1
            st["intensitySum"] += intensity
            st["w"] += rw
            st["s"] += adjusted * rw

    # 3) Rank by mention count (repetitiveness). All keys are plain names.
    ranked = sorted(
        (kv for kv in tag_states.items() if kv[1]["count"] > 0),
        key=lambda kv: kv[1]["count"], reverse=True,
    )
    top = ranked[:5]

    overall_score = _score_from_top(top)
    reputation = _get_score_tier(overall_score)

    # Displayed per-tag score = plain average intensity reviewers gave (0-5).
    top_tags = [
        {"tag": tag, "weight": st["count"], "score": round(st["intensitySum"] / st["count"], 1)}
        for tag, st in top
    ]
    all_tags = {tag: st["count"] for tag, st in ranked}

    summary = _generate_summary(
        profile_id, about, top_tags, total_reviews, overall_score, reputation, meter
    ) if top else ""

    # Carry through any state keys this function does not own — defence in depth,
    # so a foreign key is never erased. The two families must still be stored
    # SEPARATELY: this function and process_signals both write `lastUpdated` as
    # their decay clock, so one shared blob would decay each against the other's.
    _OWNED = ("lastUpdated", "totalReviews", "tagStates")
    passthrough = {k: v for k, v in (profile.get("state") or {}).items() if k not in _OWNED}
    new_state = {
        **passthrough,
        "lastUpdated": now.isoformat(),
        "totalReviews": total_reviews,
        "tagStates": tag_states,
    }

    return {
        "profileId": profile_id,
        "reputation": reputation,
        "reputationScore": overall_score,
        "totalReviews": total_reviews,
        "topTags": top_tags,
        "allTags": all_tags,
        "summary": summary,
        "state": new_state,
        "createdAt": now.isoformat(),
    }
