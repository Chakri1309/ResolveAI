import re
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings

from app.prompts import PROMPTS, REFUSAL_TEXT
from app.schemas import Citation, RetrievedContext


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._get_model().encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._get_model().encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return vector.tolist()


_EMBEDDING_CACHE: dict[str, LocalEmbeddings] = {}


def get_embeddings(model_name: str) -> LocalEmbeddings:
    if model_name not in _EMBEDDING_CACHE:
        _EMBEDDING_CACHE[model_name] = LocalEmbeddings(model_name)
    return _EMBEDDING_CACHE[model_name]


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "done", "have", "has", "had", "can", "could", "should",
    "would", "will", "shall", "may", "might", "must", "i", "me", "my", "mine",
    "we", "our", "us", "you", "your", "yours", "it", "its", "they", "them",
    "their", "he", "she", "his", "her", "this", "that", "these", "those",
    "there", "here", "what", "when", "where", "which", "who", "whom", "whose",
    "why", "how", "if", "or", "and", "but", "so", "than", "then", "too", "very",
    "just", "also", "please", "tell", "know", "need", "needs", "want", "wants",
    "give", "show", "explain", "let", "get", "gets", "got", "make", "makes",
    "made", "take", "takes", "work", "works", "mean", "means", "happen",
    "happens", "possible", "much", "many", "long", "often", "usually",
    "typically", "exactly", "currently", "still", "about", "of", "in", "on",
    "at", "to", "for", "from", "by", "with", "as", "into", "over", "after",
    "before", "under", "between", "during", "without", "within", "per", "up",
    "down", "out", "off", "again", "any", "some", "all", "each", "every",
    "both", "other", "such", "only", "own", "same", "more", "most", "less",
    "least", "first", "second", "next", "last", "way", "ways", "thing",
    "things", "option", "options", "kind", "kinds", "type", "types", "time",
    "times", "period", "periods", "duration", "window", "length",
    "policy", "policies", "rule", "rules", "allowed", "allow", "allows",
    "able", "available", "availability", "valid", "validity", "accepted",
    "accept", "accepts", "offer", "offers", "offered", "provide", "provides",
    "provided", "include", "includes", "included", "including", "require",
    "required", "requires", "requirement", "requirements", "use", "used",
    "uses", "using", "put", "go", "goes", "going", "really",
    "actually", "generally", "hello", "hi", "hey", "thanks", "thank", "someone",
    "something", "anything", "everything", "store", "website", "hello",
}

CANONICAL = {
    "returns": "return", "returned": "return", "returning": "return",
    "refunds": "refund", "refunded": "refund", "refunding": "refund",
    "shipping": "ship", "shipped": "ship", "ships": "ship", "shipment": "ship",
    "delivery": "deliver", "delivered": "deliver", "deliveries": "deliver",
    "delivering": "deliver", "delivers": "deliver",
    "payments": "pay", "payment": "pay", "paid": "pay", "paying": "pay", "pays": "pay",
    "replacements": "replace", "replacement": "replace", "replaced": "replace",
    "replacing": "replace", "replaces": "replace",
    "washing": "wash", "washable": "wash", "washed": "wash", "washes": "wash",
    "activated": "activate", "activation": "activate", "activating": "activate",
    "registration": "register", "registered": "register", "registering": "register",
    "cancellation": "cancel", "cancelled": "cancel", "canceled": "cancel", "cancelling": "cancel",
    "descaling": "descale", "descaled": "descale", "descales": "descale", "descaler": "descale",
    "tracking": "track", "tracked": "track",
    "contact": "support", "contacts": "support", "contacting": "support", "contacted": "support",
    "loud": "noise", "louder": "noise", "loudest": "noise", "loudness": "noise", "noisy": "noise",
    "quiet": "noise", "quieter": "noise", "quietest": "noise",
    "installing": "install", "installation": "install", "installed": "install",
    "covered": "cover", "covers": "cover", "coverage": "cover", "covering": "cover",
    "requires": "require", "required": "require", "requiring": "require",
    "included": "include", "includes": "include", "including": "include",
    "charging": "charge", "charged": "charge", "charges": "charge",
    "answering": "answer", "answered": "answer", "answers": "answer",
    "responding": "respond", "responded": "respond", "response": "respond", "responses": "respond",
    "phone": "call", "telephone": "call", "calling": "call", "called": "call",
    "emails": "email", "emailed": "email", "emailing": "email",
    "cleaning": "clean", "cleaned": "clean", "cleaner": "clean",
    "brewing": "brew", "brewed": "brew", "brews": "brew",
    "claims": "claim", "claimed": "claim", "claiming": "claim",
    "damaged": "damage", "damages": "damage", "damaging": "damage",
    "defective": "defect", "defects": "defect",
    "opened": "open", "opening": "open", "opens": "open",
    "international": "international", "internationally": "international", "abroad": "international",
    "showroom": "store", "showrooms": "store", "outlet": "store", "outlets": "store",
    "cancel": "cancel", "cancels": "cancel", "cancelling": "cancel",
    "refund": "refund", "return": "return", "replace": "replace",
    "order": "order", "orders": "order", "ordered": "order", "ordering": "order",
    "filter": "filter", "filters": "filter", "filtering": "filter",
    "warranty": "warranty", "warranties": "warranty",
    "purchase": "purchase", "purchased": "purchase", "purchasing": "purchase",
    "buy": "purchase", "bought": "purchase", "buying": "purchase",
    "frequently": "often", "freq": "often",
    "temperature": "temperature", "temperatures": "temperature",
    "automatic": "auto", "automatically": "auto",
}


def canonical(token: str) -> str:
    token = token.lower()
    if token in CANONICAL:
        return CANONICAL[token]
    if token.isdigit():
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith(("ches", "shes", "xes", "zes", "sses")):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    return [canonical(token) for token in TOKEN_RE.findall(text.lower())]


def content_tokens(text: str) -> list[str]:
    result = []
    for raw in TOKEN_RE.findall(text.lower()):
        if raw in STOP_WORDS:
            continue
        token = canonical(raw)
        if token not in result:
            result.append(token)
    return result


def message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def is_refusal(text: str) -> bool:
    lowered = " ".join(text.lower().split())
    if not lowered:
        return True
    if REFUSAL_TEXT.lower() in lowered:
        return True
    patterns = [
        r"^i (do not|don't) have enough information",
        r"^i (do not|don't) know( that| this)?[.!]?$",
        r"^i (cannot|can't) answer",
        r"^i am unable to answer",
        r"not enough information in the (provided |available )?(context|documents)",
        r"the (provided |available )?(context|documents) (do not|don't|does not|doesn't) (contain|mention|provide|include)",
    ]
    return any(re.search(pattern, lowered) for pattern in patterns)


def sanitize_citations(text: str, context_count: int) -> tuple[str, list[int]]:
    indices: list[int] = []

    def replace(match: re.Match) -> str:
        number = int(match.group(1))
        if 1 <= number <= context_count:
            if number not in indices:
                indices.append(number)
            return match.group(0)
        return ""

    cleaned = re.sub(r"\[(\d+)\]", replace, text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:])", r"\1", cleaned)
    return cleaned.strip(), indices


def format_context(contexts: list[RetrievedContext]) -> str:
    if not contexts:
        return "No relevant documents were retrieved."
    parts = []
    for context in contexts:
        text = " ".join(context.text.split())
        parts.append(f"[{context.index}] Source: {context.source}, page {context.page}\n{text}")
    return "\n\n".join(parts)


def build_prompt(prompt_version: str, contexts: list[RetrievedContext], question: str) -> str:
    if prompt_version not in PROMPTS:
        raise ValueError(f"Unknown prompt version: {prompt_version}")
    return PROMPTS[prompt_version].format(
        context=format_context(contexts),
        question=question.strip(),
        refusal=REFUSAL_TEXT,
    )


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
SKIP_PREFIXES = (
    "haven home |",
    "fictional sample",
    "page ",
    "q:",
    "model ",
    "product manual",
    "store policy",
    "frequently asked",
    "customer support knowledge base",
    "holiday notice",
    "last updated",
)
DURATION_QUESTION_RE = re.compile(
    r"\b(how long|how soon|how often|how many|how much time|when|window|deadline|frequency|time limit)\b",
    re.IGNORECASE,
)
QUANTITY_TEXT_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|twenty-four)\b"
    r"|\b(within|up to|every|after)\b|\b(INR|free|%)\b",
    re.IGNORECASE,
)
PRICE_QUESTION_RE = re.compile(r"\b(how much|cost|price|fee|charge|pay)\b", re.IGNORECASE)
PRICE_AMOUNT_QUESTION_RE = re.compile(r"\b(how much|price|cost|fee|charge|charges)\b", re.IGNORECASE)
PRICE_TEXT_RE = re.compile(r"\b(INR|free|%|rupees)\b|\d", re.IGNORECASE)
PRICE_VALUE_RE = re.compile(
    r"(?:INR|₹|Rs\.?|rupees|\$)\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?\s?(?:INR|₹|rupees)",
    re.IGNORECASE,
)
CONTACT_QUESTION_RE = re.compile(r"\b(contact|support|email|call|phone|reach|hours)\b", re.IGNORECASE)
CONTACT_TEXT_RE = re.compile(r"[\w.+-]+@[\w.-]+\.\w+|1800-\d{3}-\d{4}|\b\d{3,5}-\d{3}-\d{4}\b")
NUMBERED_HEADING_RE = re.compile(r"^\d+\.\s")
ENTITY_TOKENS = {"aerobrew", "pro", "purezone", "p2", "haven", "home", "ab", "pz"}
PRODUCT_GROUPS = ({"aerobrew", "pro"}, {"purezone", "p2"})


def mentions_other_product(query_tokens: set[str], context_tokens: set[str]) -> bool:
    query_groups = [group for group in PRODUCT_GROUPS if query_tokens & group]
    if not query_groups:
        return False
    for group in PRODUCT_GROUPS:
        if group in query_groups:
            continue
        if (context_tokens & group) and not (context_tokens & query_groups[0]):
            return True
    return False


POLICY_INTENT_HINTS = (
    (("return", "refund", "exchange"), ("returns_and_refunds", "refund")),
    (("ship", "deliver", "courier", "freight", "dispatch", "track"), ("shipping",)),
    (("warranty", "guarantee", "claim", "repair"), ("warranty",)),
    (("cancel", "cancellation"), ("returns_and_refunds", "shipping", "faqs")),
    (("pay", "payment", "cod", "emi", "invoice", "crypto", "cryptocurrency"), ("faqs",)),
    (("contact", "email", "phone"), ("faqs", "returns_and_refunds", "warranty", "shipping")),
)
OPERATION_TOKENS = {
    "descale", "timer", "brew", "carafe", "filter", "noise", "loud", "quiet",
    "clean", "strength", "temperature", "wifi", "pair", "reset", "indicator",
    "button", "press", "mode", "speed", "tank", "lid", "basket", "frother",
    "ozone", "sensor", "humidifier", "sleep", "lock", "cadr", "weight", "voltage",
}


def intent_source_hints(question: str) -> tuple[str, ...]:
    query = set(content_tokens(question))
    if query & OPERATION_TOKENS:
        return ()
    for intent_tokens, source_hints in POLICY_INTENT_HINTS:
        if query & set(intent_tokens):
            return source_hints
    return ()


def intent_source_bonus(question: str, source: str) -> float:
    hints = intent_source_hints(question)
    if not hints:
        return 0.0
    source_name = (source or "").lower()
    if any(hint in source_name for hint in hints):
        return 6.0
    if source_name == "faqs.pdf":
        return 2.0
    if "manual" in source_name:
        return -3.0
    return 0.0


def parse_qa_units(text: str) -> list[tuple[str, str]]:
    units: list[tuple[str, str]] = []
    current_question: str | None = None
    answer_lines: list[str] = []

    def flush() -> None:
        nonlocal current_question, answer_lines
        if current_question and answer_lines:
            answer = " ".join(answer_lines).strip()
            if answer:
                units.append((current_question, answer))
        current_question = None
        answer_lines = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("Q:"):
            flush()
            current_question = line[2:].strip()
        elif current_question is not None:
            answer_lines.append(line)
    flush()
    return units


def merge_wrapped_lines(text: str) -> str:
    merged: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line in {"bullet", "\u2022"}:
            merged.append("bullet")
            continue
        if (
            merged
            and merged[-1] != "bullet"
            and len(merged[-1]) >= 40
            and not merged[-1].endswith((".", "!", "?", ":"))
            and not NUMBERED_HEADING_RE.match(merged[-1])
            and not line.startswith("Q:")
        ):
            merged[-1] = f"{merged[-1]} {line}"
        else:
            merged.append(line)
    return "\n".join(merged)


def split_sentences(text: str) -> list[str]:
    text = merge_wrapped_lines(text.replace("\u2022", "\n"))
    sentences = []
    for part in SENTENCE_SPLIT_RE.split(text):
        sentence = " ".join(part.split()).strip(" -")
        if len(sentence) < 24 or len(sentence) > 600:
            continue
        lowered = sentence.lower()
        if lowered.startswith(SKIP_PREFIXES):
            continue
        if NUMBERED_HEADING_RE.match(sentence):
            continue
        if sentence[0].islower():
            continue
        words = sentence.split()
        if len(words) < 5:
            continue
        if not sentence.endswith((".", "!", "?")):
            spec_like = ":" in sentence and any(character.isdigit() for character in sentence)
            if len(words) <= 12 and not spec_like:
                continue
        sentences.append(sentence)
    return sentences


def style_boost(question: str, text: str) -> float:
    boost = 0.0
    if DURATION_QUESTION_RE.search(question) and QUANTITY_TEXT_RE.search(text):
        boost += 3.0
    if PRICE_QUESTION_RE.search(question) and PRICE_TEXT_RE.search(text):
        boost += 2.0
    if CONTACT_QUESTION_RE.search(question) and CONTACT_TEXT_RE.search(text):
        boost += 8.0
    if ":" in text:
        heading = text.split(":", 1)[0]
        heading_tokens = set(tokenize(heading))
        matched_heading = [token for token in content_tokens(question) if token in heading_tokens]
        if matched_heading:
            boost += 4.0 * len(matched_heading)
    return boost


def cite_block(text: str, index: int) -> str:
    normalized = " ".join(text.split())
    pieces = [piece.strip() for piece in re.split(r"(?<=[.!?])\s+", normalized) if piece.strip()]
    if not pieces:
        pieces = [normalized]
    cited = []
    for piece in pieces:
        if not piece.endswith((".", "!", "?")):
            piece += "."
        cited.append(f"{piece} [{index}]")
    return " ".join(cited)


def extractive_answer(question: str, contexts: list[RetrievedContext]) -> str:
    if not contexts:
        return REFUSAL_TEXT
    query_tokens = content_tokens(question)
    if not query_tokens:
        return REFUSAL_TEXT

    query_token_set = set(query_tokens)
    store_wide_policy_sources = ("returns_and_refunds", "shipping_policy")
    context_tokens: set[str] = set()
    raw_candidates = []

    for context in contexts:
        context_token_list = tokenize(context.text)
        context_token_set = set(context_token_list)
        context_tokens.update(context_token_list)
        is_store_wide_policy = any(hint in context.source.lower() for hint in store_wide_policy_sources)
        if not is_store_wide_policy and mentions_other_product(query_token_set, context_token_set):
            continue
        qa_units = parse_qa_units(context.text)
        if qa_units:
            for qa_question, qa_answer in qa_units:
                question_tokens = set(tokenize(qa_question))
                answer_tokens = set(tokenize(qa_answer))
                combined_tokens = question_tokens | answer_tokens
                required_tokens = [token for token in query_tokens if token not in ENTITY_TOKENS]
                if not required_tokens:
                    required_tokens = query_tokens
                if any(token not in combined_tokens for token in required_tokens):
                    continue
                answer_matches = [token for token in query_tokens if token in answer_tokens]
                question_matches = [token for token in query_tokens if token in question_tokens]
                if not answer_matches and not question_matches:
                    continue
                raw_candidates.append(
                    {
                        "kind": "qa",
                        "text": qa_answer,
                        "search_text": f"{qa_question} {qa_answer}",
                        "answer_matches": answer_matches,
                        "question_matches": question_matches,
                        "chunk_score": context.score,
                        "index": context.index,
                        "source": context.source,
                    }
                )
            continue

        for sentence in split_sentences(context.text):
            sentence_tokens = set(tokenize(sentence))
            matched = [token for token in query_tokens if token in sentence_tokens]
            if not matched:
                continue
            raw_candidates.append(
                {
                    "kind": "sentence",
                    "text": sentence,
                    "search_text": sentence,
                    "answer_matches": matched,
                    "question_matches": [],
                    "chunk_score": context.score,
                    "index": context.index,
                    "source": context.source,
                    "context_tokens": context_token_set,
                }
            )

    covered = [token for token in query_tokens if token in context_tokens]
    if len(covered) != len(query_tokens):
        return REFUSAL_TEXT
    if not raw_candidates:
        return REFUSAL_TEXT

    candidate_token_sets = [set(tokenize(item["search_text"])) for item in raw_candidates]
    token_df: dict[str, int] = {}
    for token in query_tokens:
        token_df[token] = sum(1 for tokens in candidate_token_sets if token in tokens)

    def token_weight(token: str) -> float:
        if token in ENTITY_TOKENS:
            return 0.25
        return 0.5 + 1.0 / max(1, token_df.get(token, 1))

    minimum_generic_matches = min(2, len(query_tokens))
    required_query = [token for token in query_tokens if token not in ENTITY_TOKENS] or query_tokens
    candidates = []
    for item in raw_candidates:
        if PRICE_AMOUNT_QUESTION_RE.search(question) and not PRICE_VALUE_RE.search(item["text"]):
            continue
        answer_matches = item["answer_matches"]
        weights = sum(token_weight(token) for token in answer_matches)
        source_bonus = intent_source_bonus(question, item["source"])
        if item["kind"] == "qa":
            question_matches = item["question_matches"]
            exact_question = all(token in question_matches for token in required_query)
            combined_matches = list(dict.fromkeys(answer_matches + question_matches))
            weights = sum(token_weight(token) for token in combined_matches)
            score = (
                10.0 * weights
                + style_boost(question, item["text"])
                + 2.0 * item["chunk_score"]
            )
            if exact_question:
                score += 14.0
            elif question_matches:
                score += 2.0 * len(question_matches) / len(query_tokens)
        else:
            specific = any(token_df.get(token, 1) <= 1 for token in answer_matches)
            heading_tokens = set(tokenize(item["text"].split(":", 1)[0])) if ":" in item["text"] else set()
            heading_match = any(token in heading_tokens for token in answer_matches)
            context_covers_required = all(token in item["context_tokens"] for token in required_query)
            if (
                len(answer_matches) < minimum_generic_matches
                and not specific
                and not heading_match
                and not context_covers_required
            ):
                continue
            score = (
                10.0 * weights
                + style_boost(question, item["text"])
                + 2.0 * item["chunk_score"]
            )
        candidates.append(
            {
                "kind": item["kind"],
                "text": item["text"],
                "matched": answer_matches,
                "score": score,
                "chunk_score": item["chunk_score"],
                "index": item["index"],
            }
        )

    if not candidates:
        return REFUSAL_TEXT

    candidates.sort(key=lambda item: (-item["score"], -item["chunk_score"], item["index"]))
    import os as _os
    if _os.environ.get("RESOLVEAI_DEBUG"):
        for _c in candidates[:8]:
            print("DBG", round(_c["score"], 2), _c["kind"], "ctx", _c["index"], _c["text"][:100].replace("\n", " "))
    first = candidates[0]

    if first["kind"] == "qa":
        return cite_block(first["text"], first["index"])

    chosen = [first]
    covered_by_first = set(first["matched"])
    seen_texts = {" ".join(first["text"].lower().split())}
    for candidate in candidates[1:]:
        if candidate["kind"] != "sentence":
            continue
        key = " ".join(candidate["text"].lower().split())
        if key in seen_texts:
            continue
        adds_new_token = bool(set(candidate["matched"]) - covered_by_first - ENTITY_TOKENS)
        if adds_new_token and candidate["score"] >= first["score"] - 6.0:
            chosen.append(candidate)
            seen_texts.add(key)
            break

    return " ".join(cite_block(item["text"], item["index"]) for item in chosen)


class OfflineEngine:
    provider = "offline"

    def generate(self, question: str, contexts: list[RetrievedContext], prompt_version: str) -> str:
        return extractive_answer(question, contexts)


class GeminiEngine:
    provider = "gemini"

    def __init__(self, api_key: str, model_name: str):
        self.api_key = api_key
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self._model = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=self.api_key,
                temperature=0,
                max_output_tokens=512,
            )
        return self._model

    def generate(self, question: str, contexts: list[RetrievedContext], prompt_version: str) -> str:
        prompt = build_prompt(prompt_version, contexts, question)
        return message_text(self._get_model().invoke(prompt))


class HFEngine:
    provider = "hf"

    def __init__(self, model_name: str, max_new_tokens: int = 180):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self._torch = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            self._model.eval()
            self._torch = torch
        return self._tokenizer, self._model

    def generate(self, question: str, contexts: list[RetrievedContext], prompt_version: str) -> str:
        prompt = build_prompt(prompt_version, contexts, question)
        tokenizer, model = self._load()
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = prompt
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=3072)
        with self._torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()


def build_engine(settings: Any):
    provider = settings.effective_provider()
    if provider == "gemini":
        return GeminiEngine(settings.gemini_api_key, settings.gemini_model)
    if provider == "hf":
        return HFEngine(settings.hf_model)
    return OfflineEngine()


@dataclass
class FinalAnswer:
    answer: str
    refused: bool
    citations: list[Citation]
    fallback_used: bool = False


def refusal_result(fallback_used: bool = False) -> FinalAnswer:
    return FinalAnswer(answer=REFUSAL_TEXT, refused=True, citations=[], fallback_used=fallback_used)


def cited_units(answer: str) -> list[tuple[str, int | None]]:
    units: list[tuple[str, int | None]] = []
    position = 0
    pending = ""
    for match in re.finditer(r"\[(\d+)\]", answer):
        chunk = answer[position:match.start()].strip()
        position = match.end()
        if chunk:
            pending = f"{pending} {chunk}".strip()
        units.append((pending, int(match.group(1))))
        pending = ""
    tail = answer[position:].strip()
    if tail:
        units.append((tail, None))
    return units


NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
CITATION_RE = re.compile(r"\[\d+\]")


def number_tokens(text: str) -> set[str]:
    without_citations = CITATION_RE.sub(" ", text or "")
    return {match.replace(",", "") for match in NUMBER_RE.findall(without_citations)}


def numeric_support(text: str, context_text: str) -> bool:
    required = number_tokens(text)
    if not required:
        return True
    return required <= number_tokens(context_text)


def support_ratio(text: str, context_text: str) -> float:
    tokens = set(content_tokens(text))
    if not tokens:
        return 1.0
    context_tokens = set(tokenize(context_text))
    return len(tokens & context_tokens) / len(tokens)


def unsupported_citations(
    answer: str,
    contexts: list[RetrievedContext],
    threshold: float = 0.5,
) -> list[str]:
    problems: list[str] = []
    for text, index in cited_units(answer):
        if not content_tokens(text):
            continue
        if index is None:
            problems.append("uncited")
            continue
        if not 1 <= index <= len(contexts):
            problems.append(f"out_of_range:{index}")
            continue
        context_text = contexts[index - 1].text
        if support_ratio(text, context_text) < threshold or not numeric_support(text, context_text):
            problems.append(f"unsupported:{index}")
    return problems


def finalize_generated(
    question: str,
    raw: str,
    contexts: list[RetrievedContext],
    fallback_allowed: bool = True,
) -> FinalAnswer:
    if is_refusal(raw):
        return refusal_result()
    cleaned, indices = sanitize_citations(raw, len(contexts))
    supported = bool(indices) and not unsupported_citations(cleaned, contexts)
    if not supported:
        if not fallback_allowed:
            return refusal_result(fallback_used=True)
        fallback = extractive_answer(question, contexts)
        if fallback == REFUSAL_TEXT:
            return refusal_result(fallback_used=True)
        _, fallback_indices = sanitize_citations(fallback, len(contexts))
        citations = [contexts[index - 1].citation() for index in fallback_indices]
        return FinalAnswer(answer=fallback, refused=False, citations=citations, fallback_used=True)
    citations = [contexts[index - 1].citation() for index in indices]
    return FinalAnswer(answer=cleaned, refused=False, citations=citations, fallback_used=False)
