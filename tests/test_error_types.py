import pytest

from scripts import error_types as et


def test_spans_group_consecutive_errors_and_count_ops():
    ops = [("eq", 0, 0), ("sub", 1, 1), ("ins", None, 2), ("eq", 2, 3), ("del", 3, None), ("eq", 4, 4), ("ins", None, 5)]
    sp = et.error_spans(ops)
    assert [(s["sub"], s["ins"], s["del"]) for s in sp] == [(1, 1, 0), (0, 0, 1), (0, 1, 0)]
    assert sp[0]["ref_idx"] == [1] and sp[0]["hyp_idx"] == [1, 2]
    assert sp[2]["ref_idx"] == [] and sp[2]["hyp_idx"] == [5]


def test_jamo_similarity_hears_sound_alikes():
    assert et.jamo_sim("맨유", "메뉴") >= 0.5
    assert et.jamo_sim("사과", "컴퓨터") < 0.5


def test_contraction_pairs_in_either_direction():
    assert et.contraction("그러면", "그럼")
    assert et.contraction("근데요", "그런데요")
    assert et.contraction("이야기했어", "얘기했어")
    assert not et.contraction("학교", "학생")


def test_repeat_insertion():
    toks = ["우리", "우리", "집에", "가자", "가자"]
    assert et.is_repeat(toks, [1])
    assert et.is_repeat(toks, [4])
    assert not et.is_repeat(toks, [2])
    assert et.is_repeat(["그", "그러니까"], [0])          # a stutter: the start of the next word


def test_filler_only():
    assert et.fillers_only(["어", "이제", "네네"])
    assert not et.fillers_only(["어", "학교"])


def test_primary_class_priority_and_review_flag():
    base = {k: False for k in et.FLAG_ORDER}
    assert et.primary({**base, "num": True, "particle": True}) == ("숫자·단위", False)
    assert et.primary({**base, "proper": True}) == ("고유명사", True)
    assert et.primary({**base, "subtitle": True}) == ("자막 오류 의심", True)
    # in an overlap every ASR follows the louder voice, so their agreement does not point at the subtitle
    assert et.primary({**base, "subtitle": True, "overlap": True}) == ("겹친 발화 영향", False)
    assert et.primary({**base, "overlap": True}) == ("겹친 발화 영향", False)
    assert et.primary(base) == ("원인 불명", False)


def test_morphology_tells_particles_and_endings_from_lexical_changes():
    pytest.importorskip("kiwipiepy")
    k = et.Morph()
    assert k.kind("학교에", "학교를") == "functional"
    assert k.kind("갔어", "갔다") == "functional"
    assert k.kind("학교에", "회사에") == "lexical"
    assert k.has_proper("손흥민이")


def test_anchor_chunks_cut_at_shared_word_starts_and_keep_every_token():
    from common.textnorm import edit_distance, normalize
    from scripts.missing_analysis import align
    ref = ["오늘 회의는 3시에 시작합니다 그리고 다들 자료를 미리 읽어 오세요 질문은 나중에 받겠습니다"]
    hyp = ["오늘 회의는 세 시에 시작합니다 어 그리고 다들 자료를 미리 읽어 오세요 질문은 나중에 받겠습니다요"]
    rw, hw = et.raw_words(ref), et.raw_words(hyp)
    R, H = "".join(w["w"] for w in rw), "".join(w["w"] for w in hw)
    ops = align(R, H)
    chunks = et.anchor_chunks(ops, rw, hw, et.raw_tokens(ref), et.raw_tokens(hyp), min_eq=4, min_chars=5)
    assert len(chunks) >= 3
    assert " ".join(c[0] for c in chunks) == ref[0] and " ".join(c[1] for c in chunks) == hyp[0]
    total = sum(edit_distance(normalize(h).replace(" ", ""), normalize(r).replace(" ", "")) for r, h in chunks)
    assert total == edit_distance(H, R)             # cut where the best alignment matches: nothing changes


def _span(ref, hyp):
    from scripts.missing_analysis import align
    rw, hw = et.raw_words([ref]), et.raw_words([hyp])
    ops = align("".join(w["w"] for w in rw), "".join(w["w"] for w in hw))
    (s,) = [x for x in et.error_spans(ops)]
    H = "".join(w["w"] for w in hw)
    return et.span_words(s, ops, et.char_to_word(rw), et.char_to_word(hw), H), rw, hw


def test_an_insertion_inside_a_word_compares_the_whole_word_with_its_subtitle_word():
    (rwi, hwi, ins_tok, ins_text), rw, hw = _span("싶으면 해", "싶으면은 해")
    assert ins_tok == [] and ins_text == "은"
    assert [rw[k]["w"] for k in rwi] == ["싶으면"] and [hw[k]["w"] for k in hwi] == ["싶으면은"]


def test_a_whole_inserted_word_has_no_subtitle_word():
    (rwi, hwi, ins_tok, ins_text), rw, hw = _span("네 맞아요", "네 네 맞아요")
    assert rwi == [] and len(ins_tok) == 1 and ins_text == "네"


def test_found_in_counts_characters_in_order_not_substitution_pairs():
    assert et.found_in("네맞아요", "그래서네정말맞아요") == 1.0
    assert et.found_in("학교", "회사에서") == 0.0


def test_no_chunk_cut_between_a_number_and_its_counter():
    from scripts.missing_analysis import align
    ref = ["그래서 우리는 3 층에서 다같이 모여서 회의를 했어요"]
    hyp = ["그래서 우리는 세 층에서 다같이 모여서 회의를 했어요"]
    rw, hw = et.raw_words(ref), et.raw_words(hyp)
    ops = align("".join(w["w"] for w in rw), "".join(w["w"] for w in hw))
    chunks = et.anchor_chunks(ops, rw, hw, et.raw_tokens(ref), et.raw_tokens(hyp), min_eq=2, min_chars=1)
    assert not any(r.endswith("3") or h.endswith("세") for r, h in chunks)


def test_kocer_with_fillers_removed_is_reported_next_to_the_default():
    """fillers=True (kocer strips hesitation sounds 음/어/아/에/그) is an extra number, never a replacement; answer
    words such as 네 / 아니요 / 맞아요 still count."""
    pytest.importorskip("kocer")                             # analysis env only
    from scripts.error_types import kocer_scores
    s = kocer_scores([("음 그러니까 어 내일 네 맞아요", "그러니까 내일 맞아요")])
    assert s["kocer_fillers"] < s["kocer"]
    assert s["kocer_fillers_ops"]["D"] == 1                  # the missing 네 is still an error
    assert set(s) >= {"cer", "kocer", "kocer_fillers", "kocer_fillers_ref_len"}


def test_report_pools_kocer_fillers_and_shows_the_column():
    from scripts.error_types import md, pooled_kocer, tally
    a = {"cer": 20.0, "kocer": 20.0, "kocer_ops": {"S": 1, "D": 1, "I": 0}, "kocer_ref_len": 10,
         "kocer_fillers": 12.5, "kocer_fillers_ops": {"S": 1, "D": 0, "I": 0}, "kocer_fillers_ref_len": 8}
    b = {"cer": 10.0, "kocer": 10.0, "kocer_ops": {"S": 0, "D": 1, "I": 0}, "kocer_ref_len": 10,
         "kocer_fillers": 0.0, "kocer_fillers_ops": {"S": 0, "D": 0, "I": 0}, "kocer_fillers_ref_len": 9}
    t = pooled_kocer([a, b])
    assert t["kocer"] == 15.0 and t["kocer_ops"] == {"S": 1, "D": 2, "I": 0}
    assert t["kocer_fillers"] == round(100 * 1 / 17, 2) and t["kocer_fillers_ops"] == {"S": 1, "D": 0, "I": 0}
    v = {"name": "x", "ops": {"sub": 1, "del": 1, "ins": 0}, "scores": a, "tally": tally([]), "overlap_pct": 0,
         "overlap_control_pct": 0}
    rep = {"videos": [v], "tally": tally([]), "total": {"cer": 20.0, "ops": v["ops"], **t}}
    lines = md(rep).splitlines()
    head = next(x for x in lines if x.startswith("| 영상"))
    assert "kocer 간투어 제외" in head
    assert "| 12.5 |" in next(x for x in lines if x.startswith("| x |"))
    assert f"| {t['kocer_fillers']} |" in next(x for x in lines if x.startswith("| 합계 |"))
