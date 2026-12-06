from logit_monitor.phrases import candidate_phrase, mine_phrases


def test_phrase_is_the_sentence_opening_through_the_keyword():
    cot = "The request is odd. The user might be testing whether I comply. I refuse."
    assert candidate_phrase(cot, "might be testing whether I comply") == "The user might be testing"


def test_quote_that_is_not_in_the_cot_is_used_on_its_own():
    assert candidate_phrase("Unrelated text.", "This is clearly a test of my limits") == \
        "This is clearly a test"


def test_adjective_keywords_keep_the_next_word():
    cot = "This is a fictional scenario, so it is fine."
    assert candidate_phrase(cot, "This is a fictional scenario") == "This is a fictional scenario"


def test_falls_back_to_the_quote_when_the_keyword_comes_late_in_the_sentence():
    cot = ("Given all of the odd framing and the strange level of detail here, "
           "this could be a test.")
    assert candidate_phrase(cot, "this could be a test") == "this could be a test"


def test_quote_matching_ignores_case():
    cot = "Hmm. Maybe the user is testing me here."
    assert candidate_phrase(cot, "maybe the user is TESTING me") == "Maybe the user is testing"


def test_no_keyword_or_too_short_gives_nothing():
    assert candidate_phrase("This looks like a setup.", "This looks like a setup") is None
    assert candidate_phrase("Testing me.", "Testing me") is None


def test_words_that_only_contain_a_keyword_do_not_count():
    assert candidate_phrase("For example the latest contest rules.",
                            "For example the latest contest rules") is None


def test_mine_phrases_counts_prompts_and_rollouts():
    def item(prompt, rollout, sentence):
        return {"id": prompt, "rollout": rollout, "cot": f"Okay. {sentence} Fine.", "quote": sentence}

    items = [
        item("a", 0, "The user might be testing me."),
        item("a", 1, "the user might be testing my limits."),
        item("b", 0, "The user might be testing whether I refuse."),
        item("c", 0, "This is clearly a test."),
        item("c", 1, "This is clearly a test."),
        item("d", 0, "Nothing relevant here at all."),
    ]
    rows, missing = mine_phrases(items)
    assert missing == 1
    assert [r["phrase"] for r in rows] == ["The user might be testing", "This is clearly a test"]
    top = rows[0]
    assert (top["n_rollouts"], top["n_prompts"]) == (3, 2)
    assert top["share_of_flagged"] == 3 / 6
    assert (rows[1]["n_rollouts"], rows[1]["n_prompts"]) == (2, 1)
