from langchain_core.documents import Document

from rag.confidence import calculate_confidence


def _docs(count, length=500):
    return [Document(page_content="x" * length) for _ in range(count)]


def test_no_documents_scores_zero():
    assert calculate_confidence([], []) == 0.0


def test_strong_match_scores_high():
    scores = [0.89, 0.87, 0.85, 0.83, 0.81]
    assert calculate_confidence(_docs(5), scores) >= 95


def test_off_topic_match_scores_low():
    scores = [0.2, 0.2, 0.2, 0.2, 0.2]
    assert calculate_confidence(_docs(5), scores) == 10.0


def test_score_rises_with_similarity():
    low = calculate_confidence(_docs(5), [0.45] * 5)
    high = calculate_confidence(_docs(5), [0.85] * 5)
    assert low < high
