try:
    from .keyword_scores import (
        ACTION_KEYWORD_SCORES,
        NOISE_KEYWORD_SCORES,
        PRODUCT_KEYWORD_SCORES,
    )
except ImportError:
    from keyword_scores import (
        ACTION_KEYWORD_SCORES,
        NOISE_KEYWORD_SCORES,
        PRODUCT_KEYWORD_SCORES,
    )

def score_message(message, index, total):
    score = 0
    content = message["content"].lower()

    matched_product_scores = [
        word_score
        for word, word_score in PRODUCT_KEYWORD_SCORES.items()
        if word in content
    ]
    if matched_product_scores:
        score += max(matched_product_scores)

    matched_action_scores = [
        word_score
        for word, word_score in ACTION_KEYWORD_SCORES.items()
        if word in content
    ]
    if matched_action_scores:
        score += max(matched_action_scores)

    if index >= total - 2:
        score += 2

    exact_content = content.strip()
    if exact_content in NOISE_KEYWORD_SCORES:
        score += NOISE_KEYWORD_SCORES[exact_content]

    return score

def filter_history(history, capacity=10):
    total = len(history)
    scored = [(score_message(msg, i, total), i, msg) for i, msg in enumerate(history)]
    scored.sort(key=lambda x: x[0], reverse=True)
    kept = sorted(scored[:capacity], key=lambda x: x[1])
    return [msg for score, index, msg in kept]
