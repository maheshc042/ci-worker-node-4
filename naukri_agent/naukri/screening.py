"""Candidate-approved Naukri decisions that must precede generic KB and tenure matching."""
from __future__ import annotations

import re

from ..core.answers import AnswerEngine, ResolvedAnswer
from ..core.models import ScreeningQuestion


_INDIA = re.compile(
    r"\b(?:india|bangalore|bengaluru|hyderabad|pune|mumbai|delhi|ncr|noida|gurgaon|"
    r"gurugram|chennai|kolkata|ahmedabad|kochi|coimbatore|trivandrum|mysore|mysuru)\b"
)
_ABROAD = re.compile(
    r"\b(?:abroad|overseas|outside (?:of )?india|foreign countr(?:y|ies)|"
    r"canada|canadian|united states|america[n]?|u\.?s\.?a?|united kingdom|u\.?k|"
    r"british|england|london|ireland|dublin|spain|italy|germany|france|europe|eu|"
    r"netherlands|switzerland|sweden|poland|australia[n]?|new zealand|singapore|"
    r"japan|malaysia|philippines|mexico|brazil|israel|dubai|uae|united arab emirates|"
    r"qatar|saudi arabia|kuwait|oman|bahrain|toronto|sydney|berlin|new york)\b"
)
_AUTH = re.compile(
    r"\b(?:authori[sz]ed to work|eligible to work|right to work|work authori[sz]ation|"
    r"work (?:permit|visa)|employment visa|sponsorship|visa sponsor|sponsor (?:your|a) visa|"
    r"legally allowed to work|permitted to work)\b"
)
_FORM = re.compile(
    r"\b(?:(?:google|external|application|microsoft)\s*forms?|"
    r"(?:form|url|link) (?:mentioned |provided |shared )?in (?:the )?(?:jd|job description))\b"
)
_TERMS = re.compile(r"\b(?:contracts?|contractual|bonds?|service agreement|c2h)\b")


def _foreign(text: str, location: str) -> bool | None:
    # A country named by the recruiter takes precedence over the listing.
    # Unknown or conflicting locations cannot establish a work right.
    for source in (text, location):
        source = re.sub(r"\b(?:with|join|tell|let|inform|notify|contact) us\b", "", source)
        source = re.sub(r"\boutside (?:of )?india\b", "abroad", source)
        local, foreign = _INDIA.search(source), _ABROAD.search(source)
        if local and foreign:
            return None
        if local or foreign:
            return bool(foreign)
        if re.search(r"\b(?:in|for) (?:the )?[a-z]+", source) and not re.search(
            r"\b(?:this country|the country where|location of application|job location|"
            r"for employment|in the future|for this (?:role|position))\b", source
        ):
            return None
    return None


def _boolean(question: ScreeningQuestion, yes: bool, intent: str) -> ResolvedAnswer | None:
    value = "Yes" if yes else "No"
    if question.options:
        matches = [opt for opt in question.options if opt.strip().lower() == value.lower()]
        if len(matches) != 1:
            return None
        value = matches[0]
    elif question.kind not in {"text", "unknown"}:
        return None
    return ResolvedAnswer(value, f"naukri:{intent}", "profile")


def resolve_naukri_question(
    answers: AnswerEngine, question: ScreeningQuestion, job_id: str = "", location: str = "",
) -> ResolvedAnswer | None:
    text = " ".join(question.text.lower().split())
    if job_id and text in answers.job_screening_answers.get(job_id, {}):
        return answers.resolve(question, job_id=job_id)

    if _FORM.search(text) and re.search(
        r"\b(?:submitted|completed|filled|sent|finished|did you (?:already )?(?:submit|complete|fill|send|finish))\b",
        text,
    ):
        if re.search(r"\b(?:not|never|when|why|which|how|what)\b", text):
            return None
        if re.search(r"\b(?:have you|has the|did you|confirm|already|was the|is the|been submitted)\b", text):
            return _boolean(question, False, "form_completed")
        return None

    if _AUTH.search(text):
        location = (location or "").lower()
        abroad = _foreign(text, location)
        if abroad is None or re.search(
            r"\b(?:not|never|what|which|when|how|explain|specify|willing|apply for|obtain)\b|n['’]t\b",
            text,
        ):
            return None
        if re.search(r"\b(?:authorized|authorised|eligible|right to work)\b.*\b(?:and|or)\b.*\bsponsorship\b", text):
            return None
        if re.search(r"\bwithout\b.*\bsponsor", text):
            return _boolean(question, not abroad, "work_without_sponsorship")
        if re.search(r"\b(?:need|require|requires|required|needing|sponsor your)\b", text):
            if abroad and re.search(r"\b(?:remote|wfh|work from home)\b", text + " " + location):
                return None
            return _boolean(question, abroad, "permit_or_sponsorship_required")
        if re.search(r"\b(?:sponsorship|visa sponsor)\b", text):
            return None
        return _boolean(question, not abroad, "current_work_authorization")

    if _TERMS.search(text) and re.search(
        r"\b(?:willing|comfortable|open to|agree to|ready to|okay with|ok with|"
        r"can you (?:sign|accept|commit)|would you (?:accept|sign|consider))\b", text,
    ):
        if re.search(r"\b(?:not|never|unwilling|penalty|pay|deposit|fee|salary|experience)\b|n['’]t\b", text):
            return None
        return _boolean(question, True, "contract_willingness")

    return answers.resolve(question, job_id=job_id) if job_id else answers.resolve(question)
