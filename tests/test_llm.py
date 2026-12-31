import pytest

from app.llm import (
    build_prompt,
    cited_units,
    content_tokens,
    extractive_answer,
    finalize_generated,
    format_context,
    is_refusal,
    mentions_other_product,
    numeric_support,
    parse_qa_units,
    sanitize_citations,
    split_sentences,
    support_ratio,
    tokenize,
    unsupported_citations,
)
from app.prompts import REFUSAL_TEXT
from app.schemas import RetrievedContext


def make_context(index: int, text: str, source: str = "returns_and_refunds_policy.pdf", page: int = 1, score: float = 0.9):
    return RetrievedContext(
        index=index,
        source=source,
        page=page,
        chunk_index=index - 1,
        score=score,
        text=text,
        doc_id="doc_test",
    )


RETURN_CONTEXT = make_context(
    1,
    "You may request a return within 30 calendar days of delivery. "
    "The 30-day window starts on the date the parcel is marked delivered by the courier.",
)
FILTER_CONTEXT = make_context(
    2,
    "Opened or used PureZone HEPA and carbon filters cannot be returned.",
    source="faqs.pdf",
    page=3,
    score=0.72,
)


def test_tokenize_canonicalizes_common_variants():
    tokens = tokenize("How long do refunded orders take to ship?")
    assert "refund" in tokens
    assert "order" in tokens
    assert "ship" in tokens
    assert "take" in tokens


def test_content_tokens_removes_stopwords_and_duplicates():
    tokens = content_tokens("What is the return window for returns?")
    assert tokens == ["return"]
    assert content_tokens("How do I do that?") == []
    assert content_tokens("Which payment methods do you accept?") == ["pay", "method"]


def test_is_refusal_detects_standard_and_paraphrased_refusals():
    assert is_refusal(REFUSAL_TEXT) is True
    assert is_refusal("") is True
    assert is_refusal("   ") is True
    assert is_refusal("I do not know.") is True
    assert is_refusal("I don't know that.") is True
    assert is_refusal("I cannot answer that from the documents.") is True
    assert is_refusal("The available documents do not mention a price.") is True
    assert is_refusal("You may request a return within 30 calendar days. [1]") is False


def test_sanitize_citations_drops_invalid_and_keeps_valid_order():
    cleaned, indices = sanitize_citations("First claim. [2] Fabricated claim. [9] Another claim. [1] Again. [2]", 2)
    assert indices == [2, 1]
    assert "[9]" not in cleaned
    assert "[1]" in cleaned and "[2]" in cleaned


def test_sanitize_citations_handles_no_citations():
    cleaned, indices = sanitize_citations("No citations here.", 3)
    assert cleaned == "No citations here."
    assert indices == []


def test_cited_units_splits_sentences_and_flags_uncited_tail():
    units = cited_units("First sentence. [1] Second sentence. [2] Trailing thought.")
    assert units == [("First sentence.", 1), ("Second sentence.", 2), ("Trailing thought.", None)]


def test_cited_units_treats_repeated_citation_without_text_as_empty_unit():
    units = cited_units("Combined claim. [1] [2]")
    assert units == [("Combined claim.", 1), ("", 2)]


def test_support_ratio_measures_content_token_overlap():
    assert support_ratio("You can request a return within 30 calendar days of delivery.", RETURN_CONTEXT.text) == 1.0
    assert support_ratio("The store accepts cryptocurrency payments.", RETURN_CONTEXT.text) < 0.5
    assert support_ratio("It is what it is.", RETURN_CONTEXT.text) == 1.0


def test_numeric_support_rejects_changed_numbers():
    assert numeric_support("Return within 30 calendar days. [1]", RETURN_CONTEXT.text) is True
    assert numeric_support("Return within 90 calendar days. [1]", RETURN_CONTEXT.text) is False
    assert numeric_support("No numbers here.", RETURN_CONTEXT.text) is True


def test_unsupported_citations_flags_uncited_out_of_range_and_fabricated_units():
    answer = (
        "You may request a return within 30 calendar days of delivery. [1] "
        "Opened filters cannot be returned. [2] "
        "Returns are free for members. [1] "
        "Made up claim. [7] "
        "Uncited sentence."
    )
    problems = unsupported_citations(answer, [RETURN_CONTEXT, FILTER_CONTEXT])
    assert "unsupported:1" in problems
    assert "out_of_range:7" in problems
    assert "uncited" in problems
    assert len(problems) == 3


def test_unsupported_citations_flags_changed_number_even_with_high_overlap():
    answer = "You may request a return within 90 calendar days of delivery. [1]"
    problems = unsupported_citations(answer, [RETURN_CONTEXT])
    assert problems == ["unsupported:1"]


def test_unsupported_citations_accepts_supported_answer():
    answer = (
        "You may request a return within 30 calendar days of delivery. [1] "
        "Opened or used PureZone HEPA and carbon filters cannot be returned. [2]"
    )
    assert unsupported_citations(answer, [RETURN_CONTEXT, FILTER_CONTEXT]) == []


def test_format_context_numbers_items_and_handles_empty():
    assert format_context([]) == "No relevant documents were retrieved."
    formatted = format_context([RETURN_CONTEXT, FILTER_CONTEXT])
    assert "[1] Source: returns_and_refunds_policy.pdf, page 1" in formatted
    assert "[2] Source: faqs.pdf, page 3" in formatted
    assert "30 calendar days" in formatted


def test_build_prompt_includes_context_question_and_refusal():
    prompt_v1 = build_prompt("v1", [RETURN_CONTEXT], "What is the return window?")
    assert "What is the return window?" in prompt_v1
    assert "[1] Source: returns_and_refunds_policy.pdf, page 1" in prompt_v1
    assert "30 calendar days" in prompt_v1
    prompt_v2 = build_prompt("v2", [RETURN_CONTEXT], "What is the return window?")
    assert REFUSAL_TEXT in prompt_v2
    assert "every factual sentence must end with a citation" in prompt_v2.lower()
    with pytest.raises(ValueError):
        build_prompt("v9", [RETURN_CONTEXT], "Anything")


def test_finalize_generated_passes_through_refusal():
    result = finalize_generated("What is the return window?", REFUSAL_TEXT, [RETURN_CONTEXT])
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert result.citations == []
    assert result.fallback_used is False


def test_finalize_generated_accepts_supported_cited_answer():
    raw = "You may request a return within 30 calendar days of delivery. [1]"
    result = finalize_generated("What is the return window?", raw, [RETURN_CONTEXT, FILTER_CONTEXT])
    assert result.refused is False
    assert result.fallback_used is False
    assert result.answer == raw
    assert [citation.index for citation in result.citations] == [1]
    assert result.citations[0].source == "returns_and_refunds_policy.pdf"


def test_finalize_generated_falls_back_when_citations_are_missing():
    raw = "You may request a return within 30 calendar days of delivery."
    result = finalize_generated("What is the return window?", raw, [RETURN_CONTEXT])
    assert result.refused is False
    assert result.fallback_used is True
    assert "30 calendar days" in result.answer
    assert "[1]" in result.answer
    assert [citation.index for citation in result.citations] == [1]


def test_finalize_generated_rejects_unsupported_claim_and_uses_guardrail():
    raw = "You may request a return within 90 calendar days of delivery. [1]"
    result = finalize_generated("What is the return window?", raw, [RETURN_CONTEXT])
    assert result.fallback_used is True
    assert "90" not in result.answer
    assert "30 calendar days" in result.answer


def test_finalize_generated_rejects_out_of_range_citation():
    raw = "You may request a return within 30 calendar days of delivery. [8]"
    result = finalize_generated("What is the return window?", raw, [RETURN_CONTEXT])
    assert result.fallback_used is True
    assert "[8]" not in result.answer


def test_finalize_generated_respects_disabled_fallback():
    raw = "You may request a return within 90 calendar days of delivery. [1]"
    result = finalize_generated("What is the return window?", raw, [RETURN_CONTEXT], fallback_allowed=False)
    assert result.refused is True
    assert result.fallback_used is True
    assert result.citations == []


def test_finalize_generated_refuses_when_fallback_finds_nothing():
    raw = "The return window is 45 days. [1]"
    result = finalize_generated("Do you accept cryptocurrency?", raw, [RETURN_CONTEXT])
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert result.fallback_used is True


def test_extractive_answer_returns_cited_sentence():
    answer = extractive_answer("What is the return window?", [RETURN_CONTEXT, FILTER_CONTEXT])
    assert "30 calendar days" in answer
    assert answer.endswith("[1]")


def test_extractive_answer_refuses_when_terms_are_missing():
    assert extractive_answer("What is the price of the AeroBrew Pro?", [RETURN_CONTEXT, FILTER_CONTEXT]) == REFUSAL_TEXT


def test_extractive_answer_refuses_without_contexts_or_content_terms():
    assert extractive_answer("What is the return window?", []) == REFUSAL_TEXT
    assert extractive_answer("How do I do that?", [RETURN_CONTEXT]) == REFUSAL_TEXT


def test_extractive_answer_prefers_exact_faq_question():
    faq = make_context(
        1,
        "Q: Can I use more than one promo code?\n"
        "No. Only one promo code can be applied per order and codes cannot be combined.\n"
        "Q: When is my card charged?\n"
        "UPI and card payments are authorised at checkout and captured when the order is dispatched.",
        source="faqs.pdf",
        page=1,
    )
    answer = extractive_answer("Can I use more than one promo code?", [faq])
    assert "Only one promo code" in answer
    assert answer.endswith("[1]")


def test_extractive_answer_skips_contexts_about_the_other_product():
    aerobrew = make_context(
        1,
        "AeroBrew Pro\nTimer: 2, 4 or 8 hours for keep-warm.",
        source="aerobrew_pro_user_manual.pdf",
        page=1,
    )
    purezone = make_context(
        2,
        "PureZone P2\nTimer: 2, 4 or 8 hours, or continuous operation.",
        source="purezone_p2_user_manual.pdf",
        page=1,
    )
    answer = extractive_answer("What are the timer options on the PureZone P2?", [aerobrew, purezone])
    assert "continuous operation" in answer
    assert "keep-warm" not in answer
    assert answer.endswith("[2]")


def test_mentions_other_product():
    assert mentions_other_product({"purezone", "timer"}, {"aerobrew", "tank"}) is True
    assert mentions_other_product({"purezone", "timer"}, {"purezone", "timer"}) is False
    assert mentions_other_product({"warranty"}, {"aerobrew", "warranty"}) is False


def test_parse_qa_units_splits_pairs():
    units = parse_qa_units("Q: First question?\nFirst answer.\nQ: Second question?\nSecond answer line one.\nSecond answer line two.")
    assert units == [
        ("First question?", "First answer."),
        ("Second question?", "Second answer line one. Second answer line two."),
    ]
    assert parse_qa_units("No questions here.") == []


def test_split_sentences_merges_wrapped_lines_and_filters_boilerplate():
    text = (
        "Page 2\n"
        "Haven Home | Customer Support Knowledge Base\n"
        "Safety notes.\n"
        "Filter life: replace the cartridge every 6 to 12 months, or when the FILTER indicator turns red after\n"
        "4,320 hours of operation.\n"
        "bullet\n"
        "Sleep mode runs at 24 dB."
    )
    sentences = split_sentences(text)
    assert sentences[0] == (
        "Filter life: replace the cartridge every 6 to 12 months, or when the FILTER indicator turns red after "
        "4,320 hours of operation."
    )
    assert "Sleep mode runs at 24 dB." in sentences
    assert all(not sentence.startswith("Page ") for sentence in sentences)
