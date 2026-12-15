from scripts import sep_score as ss


def test_fit_align_places_a_short_transcript_inside_the_reference():
    ref = "그래서오늘회의는여기까지네맞아요"
    ops = ss.fit_align(ref, "여기까지네")
    eq = [i for op, i, _ in ops if op == "eq"]
    assert [ref[i] for i in eq] == list("여기까지네")
    assert all(op != "del" for op, _, _ in ops)          # the reference outside the stretch is free


def test_add_window_inserts_only_new_words_at_their_time_and_keeps_the_live_text():
    toks = [{"n": n, "raw": n, "t0": t, "t1": t + 300, "added": None}
            for n, t in (("오늘", 0), ("회의는", 400), ("여기까지", 800), ("입니다", 1200))]
    out_a = [("회의는", "회의는", 400, 700), ("여기까지", "여기까지", 800, 1100)]          # what we already have
    out_b = [("네", "네,", 900, 1000), ("맞아요", "맞아요", 1000, 1200)]                  # the other voice
    groups = ss.add_window(toks, [("s1", out_a), ("s2", out_b)], 0, 1500, "w")
    assert [g["src"] for g in groups] == ["s2"]
    assert [t["n"] for t in toks] == ["오늘", "회의는", "여기까지", "네", "맞아요", "입니다"]
    assert [t["raw"] for t in toks if t["added"]] == ["네,", "맞아요"]


def test_a_word_already_added_from_one_output_is_not_added_again_from_the_other():
    toks = [{"n": "오늘", "raw": "오늘", "t0": 0, "t1": 300, "added": None}]
    w = [("맞아요", "맞아요", 500, 800)]
    ss.add_window(toks, [("s1", w), ("s2", w)], 0, 1000, "w")
    assert [t["n"] for t in toks] == ["오늘", "맞아요"]


def test_timed_tokens_spread_untimed_words():
    toks = ss.timed_tokens(None, "네 맞아요", 1000, 2000)
    assert [(t[0], t[2], t[3]) for t in toks] == [("네", 1000, 1500), ("맞아요", 1500, 2000)]
    toks = ss.timed_tokens([["네", 0, 200], ["맞아요", 200, 700]], "네 맞아요", 1000, 2000)
    assert [(t[2], t[3]) for t in toks] == [(1000, 1200), (1200, 1700)]


def test_lcs_matched_marks_characters_found_in_order():
    m = ss.lcs_matched("오늘회의는여기까지", "회의는네여기")
    assert list(m) == [True, True, True, False, True, True]


def _video(ref, live_tokens):
    """A minimal video record: reference text and live tokens [(word, t0, t1)]."""
    import numpy as np
    from scripts.missing_analysis import align
    hyp = "".join(w for w, _, _ in live_tokens)
    ops = align(ref, hyp)
    ok = np.zeros(len(ref), bool)
    dele = np.zeros(len(ref), bool)
    for op, i, _ in ops:
        if op == "eq":
            ok[i] = True
        elif op == "del":
            dele[i] = True
    toks = [{"n": w, "raw": w, "t0": a, "t1": b, "added": None} for w, a, b in live_tokens]
    return {"R": {"text": ref}, "orig_ok": ok, "deleted": dele, "a_del": dele.copy(), "cues": [ref]}, toks


def test_live_characters_moving_between_equal_matches_are_neither_recovered_nor_damaged():
    v, toks = _video("가나가", [("가", 0, 300)])
    ss.add_window(toks, [("s2", [("나", "나", 400, 600)])], 0, 1000, "w")
    ev = ss.evaluate(v, toks, [{"id": "w:s2:0"}], kocer=False)
    assert ev["errors"] == 1
    assert ev["recovered"] - ev["damaged"] == 1                # a tie shift may count on both sides, never in the net


def test_a_duplicate_of_a_live_word_gets_no_precision_credit():
    v, toks = _video("그래네맞아요", [("그래", 0, 300), ("네", 400, 500), ("맞아요", 600, 900)])
    toks.insert(2, {"n": "네", "raw": "네", "t0": 450, "t1": 520, "added": "w:s2:0"})
    ev = ss.evaluate(v, toks, [{"id": "w:s2:0"}], kocer=False)
    assert ev["ops"]["ins"] == 1
    assert ev["added_eq"] == 0 and ev["recovered"] == 0 and ev["damaged"] == 0


def test_a_new_word_is_judged_against_text_near_its_own_time_not_the_whole_window():
    toks = [{"n": "네", "raw": "네", "t0": 0, "t1": 200, "added": None}] + \
           [{"n": w, "raw": w, "t0": 1000 + 500 * k, "t1": 1400 + 500 * k, "added": None}
            for k, w in enumerate(["오늘", "회의는", "여기까지", "하고", "다음", "주에", "다시", "모여서", "정리하죠"])]
    ss.add_window(toks, [("s2", [("네", "네", 5200, 5400)])], 0, 6000, "w")
    assert [t["n"] for t in toks if t["added"]] == ["네"]       # the 네 five seconds earlier does not count


def test_stage1_counts_live_characters_by_where_the_live_transcript_put_them():
    import numpy as np
    from scripts.missing_analysis import align
    ref, hyp = "가나다라마바사", "가나다라마바"
    ops = align(ref, hyp)
    ok = np.array([op == "eq" for op, _, _ in ops])
    v = {"R": {"text": ref, "t": [1000, 1100, 1200, 1300, 1400, 1500, 1600]},
         "H": {"text": hyp, "t0": [1000, 1100, 1200, 1700, 1800, 1900]},       # 라마바 were said after the window
         "ops": ops, "orig_ok": ok, "deleted": ~ok, "a_del": ~ok}
    plan = {"conds": ["c"], "pads": [500],
            "stage1": [{"conds": ["c"], "video": "v", "windows": {"500": ["j"]}, "i0": 6, "i1": 6, "chars": 1,
                        "whole_word": True, "text": "사", "t0_ms": 1600}]}
    jobs = {"j": {"a": 1000, "b": 1500}}
    asr = {"j": {k: {"text": "가나다"} for k in ("mix", "s1", "s2")}}
    row = ss.stage1(plan, asr, jobs, {"v": v})["c@500"][0]
    assert row["ok_in"] == 3
    assert row["mix"]["kept_ok"] == 3


def test_md_has_a_stage1_row_and_a_stage2_row_per_condition_and_mode():
    agg1 = {"runs": 2, "chars": 10, "missing_utterances": 1, "dup_windows_pct": 50.0, "live_err": 3}
    for k in ("mix", "sep_both", "sep_oracle", "any_oracle"):
        agg1[k] = {"rec_chars": 4, "rec_pct": 40.0, "full": 1, "partial": 0, "none": 1, "utt_full": 1,
                   "utt_partial": 0, "utt_none": 0, "kept_ok_pct": 90.0, "new_err": 2}
    pool = {"cer": 17.0, "kocer": 16.8, "ops": {"sub": 1, "del": 2, "ins": 3}, "added_chars": 5,
            "precision_chars_pct": 60.0, "precision_any_pct": 80.0, "net_fixed_chars": 3, "groups": 2, "precision_groups_pct": 50.0, "recall_all_del_pct": 1.0,
            "recall_a_del_pct": 2.0, "damage_pct": 0.1, "damaged_chars": 1, "window_s": 9.0, "sep_s": 1.0, "asr_s": 2.0}
    rep = {"baseline": {"all": pool, "lz": pool}, "primary": "0.5/0.5/160@1000",
           "stage1": {"0.5/0.5/160@1000": {"all": agg1, "lz": agg1}},
           "stage2": {"0.5/0.5/160@1000": {m: {"all": pool, "lz": pool} for m in ("auto", "auto_energy", "auto_mix", "oracle")}},
           "sep_stats": {"rtf": 0.17, "peak_allocated_gb": 2.9}, "asr_stats": {"rtf": 0.03, "peak_allocated_gb": 4.1},
           "video_s": {"lz": 600}}
    out = ss.md(rep)
    assert out.count("| 0.5/0.5/160@1000 |") >= 1 + 4          # stage 1 row + one stage 2 row per mode
    assert "| 기준(실시간 전사) |" in out and "Oracle" in out


def test_shuffled_control_gives_each_window_another_windows_transcripts_of_the_same_video():
    import random
    plan = {"stage1": [{"conds": ["c"], "video": "v", "windows": {"500": ["a1", "a2"]}},
                       {"conds": ["c"], "video": "v", "windows": {"500": ["b1"]}},
                       {"conds": ["c"], "video": "w", "windows": {"500": ["c1"]}}]}
    asr = {j: {k: {"text": f"{j}-{k}"} for k in ("mix", "s1", "s2")} for j in ("a1", "a2", "b1", "c1")}
    out = ss.shuffled_asr(plan, asr, "c", 500, random.Random(0))
    assert out["a1"]["s1"]["text"] == "b1-s1" and out["a2"]["s1"]["text"] == ""
    assert out["b1"]["mix"]["text"] == "a1-mix a2-mix"
    assert out["c1"]["s2"]["text"] == "c1-s2"                     # alone in its video: nothing to swap with
    assert asr["a1"]["s1"]["text"] == "a1-s1"                     # the input is not changed


def test_filler_only_groups_are_left_out_by_the_filler_mode():
    groups = [{"id": "g1", "words": [("네", "네,", 0, 100)]},
              {"id": "g2", "words": [("어", "어", 0, 100), ("음", "음", 100, 200)]},
              {"id": "g3", "words": [("네", "네", 0, 100), ("회의는", "회의는", 100, 300)]}]
    assert ss.non_filler_groups(groups) == {"g3"}


def test_recovery_and_damage_are_counted_on_the_reference_side():
    v, toks = _video("네네맞아요", [("네", 0, 100), ("맞아요", 300, 600)])
    toks.insert(1, {"n": "네", "raw": "네", "t0": 150, "t1": 250, "added": "w:s2:0"})
    ev = ss.evaluate(v, toks, [{"id": "w:s2:0"}], kocer=False)
    assert ev["errors"] == 0
    assert ev["recovered"] == 1 and ev["damaged"] == 0         # whichever 네 the alignment gives to whom
    assert ev["added_any_eq"] == 1


def test_damage_counts_reference_characters_that_were_right_and_are_now_wrong():
    v, toks = _video("오늘회의", [("오늘", 0, 300), ("회의", 400, 700)])
    toks.insert(1, {"n": "늘회", "raw": "늘회", "t0": 310, "t1": 390, "added": "w:s1:0"})
    ev = ss.evaluate(v, toks, [{"id": "w:s1:0"}], kocer=False)
    assert ev["recovered"] == 0
    assert ev["damaged"] == ev["orig_ok"] - sum(op == "eq" for op, _, _ in ss.align("오늘회의", "오늘늘회회의"))


def test_per_word_groups_without_the_novelty_test_add_every_word_on_its_own():
    toks = [{"n": "오늘", "raw": "오늘", "t0": 0, "t1": 300, "added": None}]
    w = [("오늘", "오늘", 0, 300), ("네", "네", 400, 500), ("맞아요", "맞아요", 500, 800)]
    groups = ss.add_window(toks, [("s1", w)], 0, 1000, "w", per_word=True, novelty=False)
    assert [g["id"] for g in groups] == ["w:s1:0", "w:s1:1", "w:s1:2"]
    assert [t["n"] for t in toks] == ["오늘", "오늘", "네", "맞아요"]


def test_pool_reports_net_change_and_reference_side_rates():
    ev = {"errors": 10, "ref_chars": 100, "kocer_errors": 9, "kocer_ref_len": 100, "added_chars": 20, "added_eq": 5,
          "added_any_eq": 8, "groups": 4, "groups_ok": 1, "recovered": 6, "deleted": 30, "recovered_a": 3,
          "deleted_a": 10, "damaged": 2, "orig_ok": 50, "ops": {"sub": 3, "del": 4, "ins": 3},
          "window_s": 1.0, "sep_s": 0.5, "asr_s": 0.2}
    p = ss.pool({"v": ev})
    assert p["recall_all_del_pct"] == 20.0 and p["recall_a_del_pct"] == 30.0
    assert p["damage_pct"] == 4.0 and p["net_fixed_chars"] == 4
    assert p["precision_chars_pct"] == 25.0 and p["precision_any_pct"] == 40.0


def test_a_narrower_reach_judges_a_word_only_against_live_text_at_its_own_time():
    """reach_ms = how far from the word the live text is searched: a 네 0.6 s before the new 네 hides it at the default
    1 s, but not when only words within 0.3 s of it (word-time alignment) count."""
    def live():
        return [{"n": "네", "raw": "네", "t0": 0, "t1": 200, "added": None},
                {"n": "회의는", "raw": "회의는", "t0": 1500, "t1": 1900, "added": None}]
    cand = [("s2", [("네", "네", 800, 1000)])]
    wide, narrow = live(), live()
    ss.add_window(wide, cand, 0, 2000, "w")
    ss.add_window(narrow, cand, 0, 2000, "w", reach_ms=300)
    assert [t["n"] for t in wide if t["added"]] == []
    assert [t["n"] for t in narrow if t["added"]] == ["네"]
