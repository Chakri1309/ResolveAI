import pytest
from conftest import make_settings

from app.llm import finalize_generated
from app.prompts import REFUSAL_TEXT
from app.rag import (
    RAGService,
    derive_title,
    page_has_boilerplate,
    parse_document,
    safe_filename,
    split_faq_text,
)

SEED_FILES = {
    "aerobrew_pro_user_manual.pdf",
    "faqs.pdf",
    "purezone_p2_user_manual.pdf",
    "returns_and_refunds_policy.pdf",
    "shipping_policy.pdf",
    "warranty_policy.pdf",
}


def test_seed_loads_all_sample_documents(seeded_rag):
    documents = seeded_rag.list_documents()
    assert {document["filename"] for document in documents} == SEED_FILES
    assert all(document["pages"] >= 1 for document in documents)
    assert all(document["chunks"] >= 1 for document in documents)
    assert seeded_rag.vector_count() == sum(document["chunks"] for document in documents)
    faqs = next(document for document in documents if document["filename"] == "faqs.pdf")
    assert faqs["chunks"] >= 20
    assert seeded_rag.seed_if_empty() == []


def test_retrieval_returns_relevant_scored_contexts(seeded_rag):
    contexts = seeded_rag.retrieve("How do I descale the AeroBrew Pro?")
    assert contexts
    assert "descale" in contexts[0].text.lower()
    assert "aerobrew_pro_user_manual.pdf" in {context.source for context in contexts}
    assert "faqs.pdf" in {context.source for context in contexts}
    assert all("descale" in context.text.lower() for context in contexts[:2])
    assert [context.index for context in contexts] == list(range(1, len(contexts) + 1))
    assert all(0.0 <= context.score <= 1.0 for context in contexts)
    assert all(context.score >= seeded_rag.settings.min_relevance for context in contexts)


def test_retrieval_respects_k_and_score_threshold(seeded_rag):
    limited = seeded_rag.retrieve("How do I descale the AeroBrew Pro?", k=2)
    assert 1 <= len(limited) <= 2
    assert seeded_rag.retrieve("How do I descale the AeroBrew Pro?", min_score=0.9999) == []
    assert seeded_rag.retrieve("How do I descale the AeroBrew Pro?", k=999) is not None


def test_product_qualified_policy_question_keeps_policy_evidence(seeded_rag):
    for question in [
        "What is the return window for the AeroBrew Pro?",
        "How do I return the AeroBrew Pro?",
    ]:
        contexts = seeded_rag.retrieve(question)
        assert {"returns_and_refunds_policy.pdf", "faqs.pdf"} & {context.source for context in contexts}
        result = seeded_rag.answer(question)
        assert result.refused is False, question
        assert "30 calendar days" in result.answer, question
        assert "30 seconds" not in result.answer
        assert any(
            citation.source in {"returns_and_refunds_policy.pdf", "faqs.pdf"}
            for citation in result.citations
        )


def test_retrieval_merges_lexical_matches_for_policy_terms(seeded_rag):
    contexts = seeded_rag.retrieve("Can I cancel my order for free?")
    sources = {context.source for context in contexts}
    assert "faqs.pdf" in sources or "returns_and_refunds_policy.pdf" in sources
    result = seeded_rag.answer("Can I cancel my order for free?")
    assert result.refused is False
    assert "2 hours" in result.answer or "two hours" in result.answer


def test_empty_store_retrieves_nothing_and_refuses(tmp_path):
    settings = make_settings(tmp_path / "empty", seed_documents=False)
    rag = RAGService(settings)
    assert rag.document_count() == 0
    assert rag.vector_count() == 0
    assert rag.seed_if_empty() == []
    assert rag.retrieve("What is the return window?") == []
    result = rag.answer("What is the return window?")
    assert result.refused is True
    assert result.answer == REFUSAL_TEXT
    assert result.citations == []
    assert result.contexts == []


def test_answer_includes_grounded_citation(seeded_rag):
    result = seeded_rag.answer("What is the return window?")
    assert result.refused is False
    assert result.provider == "offline"
    assert result.prompt_version == "v2"
    assert "30 calendar days" in result.answer
    assert "[1]" in result.answer
    assert result.citations
    citation = result.citations[0]
    source_context = result.contexts[citation.index - 1]
    assert citation.source == source_context.source
    assert citation.source in {"returns_and_refunds_policy.pdf", "faqs.pdf"}
    assert citation.page == source_context.page
    assert citation.index == 1
    assert "30 calendar days" in citation.snippet
    assert result.fallback_used is False
    assert result.to_response().citations[0].source == citation.source


def test_answer_refuses_question_without_document_evidence(seeded_rag):
    for question in [
        "Can I pay with PayPal?",
        "What is the price of the AeroBrew Pro?",
        "Do you ship to Canada?",
    ]:
        result = seeded_rag.answer(question)
        assert result.refused is True, question
        assert result.answer == REFUSAL_TEXT
        assert result.citations == []


def test_answer_validates_question_and_prompt_version(seeded_rag):
    with pytest.raises(ValueError):
        seeded_rag.answer("   ")
    with pytest.raises(ValueError):
        seeded_rag.answer("What is the return window?", "v9")
    result = seeded_rag.answer("What is the return window?", "v1")
    assert result.prompt_version == "v1"
    assert result.refused is False


def test_ingest_text_document_can_be_cited_and_deleted(seeded_rag):
    initial_vectors = seeded_rag.vector_count()
    content = (
        b"# HomeCircle\n\n"
        b"HomeCircle is the Haven Home loyalty programme and members earn 7% back in points."
    )
    document = seeded_rag.ingest("homecircle.md", content)
    try:
        assert document["filename"] == "homecircle.md"
        assert document["file_type"] == "md"
        assert document["pages"] == 1
        assert document["chunks"] == 1
        assert document["title"] == "HomeCircle"
        assert seeded_rag.vector_count() == initial_vectors + 1
        assert seeded_rag.document_count() == 7

        answer = seeded_rag.answer("Which loyalty programme does Haven Home offer?")
        assert answer.refused is False
        assert "HomeCircle" in answer.answer
        assert "7%" in answer.answer
        assert answer.citations[0].source == "homecircle.md"
        assert answer.citations[0].page == 1
    finally:
        deleted = seeded_rag.delete_document(document["id"])
    assert deleted is True
    assert seeded_rag.document_count() == 6
    assert seeded_rag.vector_count() == initial_vectors
    assert seeded_rag.delete_document(document["id"]) is False
    after_delete = seeded_rag.answer("Which loyalty programme does Haven Home offer?")
    assert after_delete.refused is True


def test_ingest_same_filename_replaces_previous_document(seeded_rag):
    initial_vectors = seeded_rag.vector_count()
    first = seeded_rag.ingest("demo_blender.txt", b"The warranty for the demo blender is 18 months.")
    second = seeded_rag.ingest("demo_blender.txt", b"The warranty for the demo blender is 24 months.")
    try:
        assert first["id"] != second["id"]
        matches = [doc for doc in seeded_rag.list_documents() if doc["filename"] == "demo_blender.txt"]
        assert len(matches) == 1
        assert matches[0]["id"] == second["id"]
        assert seeded_rag.vector_count() == initial_vectors + 1
        result = seeded_rag.answer("What is the warranty for the demo blender?")
        assert result.refused is False
        assert "24 months" in result.answer
        assert "18 months" not in result.answer
        assert result.citations[0].source == "demo_blender.txt"
    finally:
        seeded_rag.delete_document(second["id"])
    assert seeded_rag.vector_count() == initial_vectors


def test_ingest_rejects_invalid_uploads(seeded_rag):
    with pytest.raises(ValueError):
        seeded_rag.ingest("notes.exe", b"binary")
    with pytest.raises(ValueError):
        seeded_rag.ingest("empty.txt", b"")
    with pytest.raises(ValueError):
        seeded_rag.ingest("blank.txt", b"   \n\n")
    with pytest.raises(ValueError):
        seeded_rag.ingest("broken.pdf", b"this is not a pdf")
    original_limit = seeded_rag.settings.max_upload_mb
    seeded_rag.settings.max_upload_mb = 0
    try:
        with pytest.raises(ValueError):
            seeded_rag.ingest("toolarge.txt", b"some content")
    finally:
        seeded_rag.settings.max_upload_mb = original_limit
    assert seeded_rag.document_count() == 6


def test_parse_document_supports_text_and_markdown():
    assert parse_document("h\u00e9llo".encode("utf-8"), "note.txt") == [(1, "h\u00e9llo")]
    assert parse_document(b"\xef\xbb\xbf# Title\n\nBody text", "note.md") == [(1, "# Title\n\nBody text")]
    with pytest.raises(ValueError):
        parse_document(b"\xff\xfe\xfa", "note.txt")
    with pytest.raises(ValueError):
        parse_document(b"data", "note.docx")


def test_safe_filename_strips_paths_and_rejects_unsupported_types():
    assert safe_filename("../../etc/passwd.txt") == "passwd.txt"
    assert safe_filename("C:\\docs\\Guide.PDF") == "Guide.PDF"
    assert len(safe_filename("a" * 400 + ".txt")) == 180
    with pytest.raises(ValueError):
        safe_filename("")
    with pytest.raises(ValueError):
        safe_filename("script.exe")


def test_derive_title_prefers_argument_then_heading_then_filename():
    pages = [(1, "Haven Home Shipping Policy\n\nStandard delivery takes 3-6 business days.")]
    assert derive_title(pages, "shipping.pdf", "Custom Title") == "Custom Title"
    assert derive_title(pages, "shipping.pdf", None) == "Haven Home Shipping Policy"
    assert derive_title([(1, "")], "return_policy-v2.pdf", None) == "Return Policy V2"
    assert derive_title([], "some_file.pdf", "  ") == "Some File"


def test_split_faq_text_splits_on_question_boundaries():
    text = (
        "Haven Home FAQs\n"
        "Q: First question?\n"
        "First answer.\n"
        "Q: Second question?\n"
        "Second answer line one.\n"
        "Second answer line two.\n"
    )
    units = split_faq_text(text, max_chars=500)
    assert units == [
        "Q: First question?\nFirst answer.",
        "Q: Second question?\nSecond answer line one.\nSecond answer line two.",
    ]
    assert split_faq_text("No questions at all.", max_chars=500) is None
    assert split_faq_text(text, max_chars=10) is None


def test_page_has_boilerplate_filters_headers_and_page_numbers():
    assert page_has_boilerplate("Page 4", "faqs.pdf") is True
    assert page_has_boilerplate("Haven Home | Customer Support Knowledge Base", "faqs.pdf") is True
    assert page_has_boilerplate("faqs.pdf", "faqs.pdf") is True
    assert page_has_boilerplate("Fictional sample documents for the ResolveAI demo.", "faqs.pdf") is True
    assert page_has_boilerplate("", "faqs.pdf") is True
    assert page_has_boilerplate("Standard delivery takes 3-6 business days.", "shipping_policy.pdf") is False


def test_finalize_generated_uses_retrieved_contexts(seeded_rag):
    contexts = seeded_rag.retrieve("What is the return window?")
    expected = finalize_generated("What is the return window?", REFUSAL_TEXT, contexts)
    assert expected.refused is True
    fabricated = finalize_generated(
        "What is the return window?",
        "You can request a return within 90 calendar days of delivery. [1]",
        contexts,
    )
    assert "90" not in fabricated.answer
    assert fabricated.fallback_used is True
    assert "30 calendar days" in fabricated.answer
