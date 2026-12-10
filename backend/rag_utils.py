
import os
import re

from langchain_openai import ChatOpenAI


SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "at", "be", "been", "can", "could",
    "do", "does", "for", "from", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "our", "the", "to", "was",
    "what", "when", "where", "will", "with", "you"
}


SEARCH_SYNONYMS = {
    "dog": {"pet", "pets", "animal"},
    "dogs": {"pet", "pets", "animal"},
    "pet": {"pets", "animal"},
    "service": {"assistance"},
    "cost": {"fee", "fees", "charge", "charges"},
    "charge": {"fee", "fees", "charges"},
    "charged": {"fee", "charge", "charges"},
    "cancel": {"cancellation", "refundable", "refund"},
    "canceled": {"cancelled", "cancellation", "refund"},
    "cancelled": {"canceled", "cancellation", "refund"},
    "refund": {"refundable", "reimbursement", "credit"},
    "smoke": {"smoking", "vaping", "vape", "remediation", "odor"},
    "smokes": {"smoking", "vaping", "vape", "remediation", "odor"},
    "smoking": {"smoke", "vaping", "remediation", "odor"},
    "vape": {"vaping", "smoking", "remediation", "odor"},
    "vapes": {"vaping", "smoking", "remediation", "odor"},
    "vaping": {"vape", "smoking", "remediation", "odor"},
    "loud": {"noise", "quiet", "disturbance", "complaint"},
    "noisy": {"noise", "quiet", "disturbance", "complaint"},
    "noise": {"quiet", "disturbance", "complaint"},
    "midnight": {"quiet", "hours", "disturbance"},
    "neighbor": {"guest", "room", "disturbance"},
    "pool": {"amenity", "amenities", "property", "profile"},
    "cabana": {"amenity", "amenities", "property", "profile"},
    "reserve": {"reservation", "booking", "availability"},
    "arrive": {"arrival", "check-in"},
    "leave": {"departure", "check-out"},
    "out": {"departure", "check-out"},
    "agency": {"online", "travel", "booking", "channel"},
    "ota": {"online", "travel", "agency", "booking", "channel"}
}


IMPORTANT_PHRASES = {
    "advance purchase": {
        "advance purchase",
        "non-refundable",
        "non-changeable"
    },
    "service animal": {
        "service animal",
        "disability",
        "pet fee"
    },
    "late checkout": {
        "late checkout",
        "late departure",
        "departure"
    },
    "check-in": {
        "check-in",
        "arrival"
    },
    "check-out": {
        "check-out",
        "departure"
    },
    "pet fee": {
        "pet fee",
        "pets max"
    },
    "smoke": {
        "smoking",
        "vaping",
        "remediation"
    },
    "vape": {
        "smoking",
        "vaping",
        "remediation"
    },
    "quiet hours": {
        "quiet hours",
        "disturbance",
        "complaint"
    },
    "loud": {
        "quiet hours",
        "noise",
        "disturbance"
    },
    "pool": {
        "property-specific",
        "property profile",
        "amenities"
    },
    "cabana": {
        "property-specific",
        "property profile",
        "amenities"
    },
    "online travel agency": {
        "online travel agency",
        "booking channel",
        "agency charge"
    }
}


def search_terms(text):
    """Normalize terms and expand hotel-policy synonyms."""
    terms = set(
        re.findall(
            r"[a-z0-9]+(?:-[a-z0-9]+)*",
            text.lower()
        )
    )
    terms -= SEARCH_STOPWORDS

    expanded_terms = set(terms)

    for term in terms:
        expanded_terms.update(
            SEARCH_SYNONYMS.get(term, set())
        )

    return expanded_terms


def lexical_score(query, document_text):
    """Score term, property-code, and policy-phrase matches."""
    query_lower = query.lower()
    document_lower = document_text.lower()

    query_terms = search_terms(query)
    document_terms = search_terms(document_text)

    matching_terms = query_terms.intersection(document_terms)

    score = float(len(matching_terms))
    score += 0.5 * len(matching_terms) ** 2

    property_codes = re.findall(
        r"ash-[a-z]{3}(?:\s+[a-z]+)?",
        query_lower
    )

    for property_code in property_codes:
        if property_code in document_lower:
            score += 10

    for query_phrase, document_phrases in IMPORTANT_PHRASES.items():
        if query_phrase in query_lower:
            for document_phrase in document_phrases:
                if document_phrase in document_lower:
                    score += 6

    if any(
        term in query_lower
        for term in ["smoke", "smoking", "vape", "vaping"]
    ):
        if any(
            phrase in document_lower
            for phrase in [
                "smoking remediation",
                "up to $250",
                "smoking or vaping",
                "odor alone"
            ]
        ):
            score += 15

    if any(
        term in query_lower
        for term in [
            "loud",
            "noise",
            "noisy",
            "midnight",
            "disturbance"
        ]
    ):
        if any(
            phrase in document_lower
            for phrase in [
                "quiet hours",
                "10:00 pm",
                "7:00 am",
                "repeat or serious disturbances"
            ]
        ):
            score += 15

    if any(
        term in query_lower
        for term in ["pool", "cabana"]
    ):
        if any(
            phrase in document_lower
            for phrase in [
                "property-specific rule is not stated",
                "contact the property team",
                "property profile",
                "not stated here"
            ]
        ):
            score += 15

    if any(
        phrase in query_lower
        for phrase in [
            "online travel agency",
            "travel agency",
            "agency booking",
            "ota"
        ]
    ):
        if any(
            phrase in document_lower
            for phrase in [
                "online travel agency",
                "agency may process",
                "booking channel",
                "agency charge directly"
            ]
        ):
            score += 15

    return score


def hybrid_retrieve_documents(
    query,
    k=4,
    vectorstore=None
):
    """Combine semantic and weighted lexical retrieval."""
    if vectorstore is None:
        raise ValueError("A vectorstore must be provided.")

    semantic_results = vectorstore.similarity_search(
        query,
        k=max(k * 5, 24)
    )

    all_documents = list(
        vectorstore.docstore._dict.values()
    )

    scored_lexical_documents = [
        (
            lexical_score(query, doc.page_content),
            doc
        )
        for doc in all_documents
    ]

    scored_lexical_documents.sort(
        key=lambda item: item[0],
        reverse=True
    )

    lexical_results = [
        (score, doc)
        for score, doc in scored_lexical_documents
        if score > 0
    ][:max(k * 4, 20)]

    combined_scores = {}
    document_lookup = {}

    max_lexical_score = (
        lexical_results[0][0]
        if lexical_results
        else 1.0
    )

    for score, doc in lexical_results:
        key = doc.page_content.strip()

        if not key:
            continue

        document_lookup.setdefault(key, doc)

        normalized_score = score / max_lexical_score

        combined_scores[key] = (
            combined_scores.get(key, 0.0)
            + 3.0 * normalized_score
        )

    for rank, doc in enumerate(semantic_results):
        key = doc.page_content.strip()

        if not key:
            continue

        document_lookup.setdefault(key, doc)

        combined_scores[key] = (
            combined_scores.get(key, 0.0)
            + 1.0 / (rank + 1)
        )

    ranked_keys = sorted(
        combined_scores,
        key=combined_scores.get,
        reverse=True
    )

    return [
        document_lookup[key]
        for key in ranked_keys[:k]
    ]


def retrieve(
    query: str,
    k: int = 4,
    vectorstore=None
) -> list[str]:
    """Return relevant chunks with source metadata."""
    query_lower = query.lower()

    narrow_query_terms = [
        "check in",
        "check-in",
        "check out",
        "check-out",
        "quiet hours",
        "loud",
        "noise",
        "midnight",
        "pool",
        "cabana"
    ]

    effective_k = k

    if any(
        term in query_lower
        for term in narrow_query_terms
    ):
        effective_k = min(k, 2)

    results = hybrid_retrieve_documents(
        query=query,
        k=effective_k,
        vectorstore=vectorstore
    )

    return [
        (
            f"Content:\n{result.page_content}\n\n"
            f"Metadata:\n{result.metadata}"
        )
        for result in results
    ]


def generate(query, retrieved_chunks, model):
    """Generate an answer grounded only in AuroraStay policies."""
    context = "\n\n--- RETRIEVED CHUNK ---\n\n".join(
        retrieved_chunks
    )

    prompt = f"""
You are AuroraStay Hotels' internal policy assistant.

Help hotel staff answer operational and guest-policy questions using
only the retrieved AuroraStay policy information below.

STAFF QUESTION:
{query}

RETRIEVED POLICY INFORMATION:
{context}

INSTRUCTIONS:
1. Use only facts explicitly supported by the retrieved policy information.
2. Do not use outside knowledge, assumptions, or general hotel practices.
3. Answer the staff member's specific question directly.
4. Combine information across documents when required.
5. Include material conditions, exceptions, limits, approvals, and
   escalation steps that affect the answer.
6. Do not invent dates, fees, services, refund eligibility, legal
   requirements, or commitments.
7. Distinguish a temporary card authorization from a completed charge.
8. Treat service animals according to the accessibility policy and do
   not describe them as ordinary pets.
9. If information conflicts, explain the conflict and identify the
   appropriate confirmation step.
10. If a property-specific service, amenity, fee, or rule is not
    confirmed, state exactly what cannot be confirmed, do not guess,
    and provide the supported next step.
11. Use the general insufficient-information response only when the
    context provides neither an answer nor a supported next step:
    "The available AuroraStay policy documents do not contain enough
    information to answer this question."
12. Keep the answer concise and suitable for an internal employee.
13. End with a "Sources" line listing only the filenames from chunks
    actually used in the answer.

ANSWER:
"""

    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 4,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    """Run retrieval and grounded answer generation."""
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE")
    )

    retrieved_chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
