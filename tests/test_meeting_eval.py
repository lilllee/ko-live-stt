"""Real-meeting evaluation helpers (scripts/meeting_eval.py, scripts/term_hint_eval.py): the verbatim transcript
format, time windows for scoring long meetings, answer words kept apart (yes / no meaning), and term recall vs terms
that were never said."""
import json
import os
import sys

import pytest

from scripts import meeting_eval as me
from scripts import term_hint_eval as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TSV = """speaker\tstart_s\tend_s\ttext\tnote
A\t0.0\t2.5\t네 오늘 예산 회의 시작할게요\t
B\t2.4\t3.0\t네네\t겹침
A\t3.0\t6.0\t[불명] 그 부분은 다음 주에\t
B\t65.0\t67.0\t아니요 그건 아니에요\t
"""


def test_reference_rows_and_inaudible_marks(tmp_path):
    p = tmp_path / "ref.tsv"
    p.write_text(TSV, encoding="utf-8")
    rows = me.read_ref(str(p))
    assert [r["speaker"] for r in rows] == ["A", "B", "A", "B"]
    assert rows[2]["text"] == "그 부분은 다음 주에" and rows[2]["inaudible"] == 1
    assert rows[1]["start_ms"] == 2400 and rows[1]["note"] == "겹침"


def test_windows_group_reference_and_hypothesis_by_time():
    ref = [{"start_ms": 0, "end_ms": 2500, "text": "가"}, {"start_ms": 65000, "end_ms": 67000, "text": "나"}]
    hyp = [{"start_ms": 100, "end_ms": 2000, "text": "가가"}, {"start_ms": 64000, "end_ms": 66000, "text": "나"}]
    assert me.windows(ref, hyp, win_ms=60000) == [("가", "가가"), ("나", "나")]


def test_answer_words_count_yes_and_no_and_flips():
    s = me.answer_stats([("네 맞아요 그래요", "네 그래요"), ("아니요 그건 아니에요", "네 그건 아니에요")])
    assert s["yes"] == {"ref": 2, "hyp_matched": 1} and s["no"] == {"ref": 1, "hyp_matched": 0}
    assert s["flips"] == 1                                # a window where 아니요 became 네


def test_term_recall_and_unspoken_term_insertions():
    s = th.term_stats(["예산안", "김부장"], [("예산안 검토는 김부장이", "예산 검토는 김 부장이"),
                                       ("다음 안건", "다음 안건 예산안")])
    assert s["ref_occurrences"] == 2 and s["recalled"] == 1      # spacing does not matter (김 부장), 예산안 is missed
    assert s["unspoken_inserted"] == 1                           # 예산안 in a stretch where nobody said it


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_terms_file_with_kinds_and_plain_lines(tmp_path):
    p = _write(tmp_path, "terms.tsv", "term\tkind\n# 주석\n예산안\tterm\n김부장\tname\n한빛전자\torg\n스마트링\tproduct\n"
                                      "분기보고\n")
    assert th.read_terms(p) == [("예산안", "term"), ("김부장", "name"), ("한빛전자", "org"), ("스마트링", "product"),
                                ("분기보고", "term")]
    assert th.read_list(p) == ["예산안", "김부장", "한빛전자", "스마트링", "분기보고"]


def test_term_recall_per_kind_and_terms_written_where_not_said():
    terms = [("예산안", "term"), ("김부장", "name"), ("한빛전자", "org")]
    s = me.term_kind_stats(terms, [("예산안은 김부장이 한빛전자와", "예산은 김 부장이 한빛 전자와"), ("다음", "다음 김부장")])
    assert s["term"]["recall_pct"] == 0.0 and s["name"]["recall_pct"] == 100.0 and s["org"]["recall_pct"] == 100.0
    assert s["name"]["unspoken_inserted"] == 1 and "product" not in s


def test_number_recall_precision_and_mismatches():
    s = me.number_stats([("회의는 삼십 분이고 세 명이 와요", "회의는 30분이고 3명이 와요"),
                         ("예산은 3,500원", "예산은 삼천 원 그리고 2개")], ["00:00-01:00", "01:00-02:00"])
    assert (s["ref"], s["hyp"], s["matched"]) == (3, 4, 2)
    assert s["recall_pct"] == 66.7 and s["precision_pct"] == 50.0
    assert s["mismatches"] == [{"window": "01:00-02:00", "ref_only": [{"text": "3,500원", "value": 3500}],
                                "hyp_only": [{"text": "삼천 원", "value": 3000}, {"text": "2개", "value": 2}]}]


def test_window_labels_follow_the_windows():
    ref = [{"start_ms": 0, "end_ms": 2500, "text": "가"}, {"start_ms": 125000, "end_ms": 127000, "text": "나"}]
    hyp = [{"start_ms": 100, "end_ms": 2000, "text": "가"}]
    assert me.window_labels(ref, hyp) == ["00:00-01:00", "02:00-03:00"]


def test_timed_hypothesis_rows_from_a_json_file(tmp_path):
    rows = [{"start_ms": 0, "end_ms": 1000, "text": "가", "speaker": "S1"}]
    p = _write(tmp_path, "hyp.json", json.dumps(rows, ensure_ascii=False))
    assert me.hyp_rows({"hyp_rows": p}) == rows


def test_speaker_attributed_cer_uses_the_best_label_mapping():
    ref = [{"start_ms": 0, "end_ms": 5000, "speaker": "A", "text": "가나다"},
           {"start_ms": 5000, "end_ms": 10000, "speaker": "B", "text": "라마바"}]
    hyp = [{"start_ms": 0, "end_ms": 5000, "speaker": "S2", "text": "가나다"},
           {"start_ms": 5000, "end_ms": 10000, "speaker": "S1", "text": "라마사"},
           {"start_ms": 10000, "end_ms": 12000, "speaker": None, "text": "아"}]   # 미확인: never attributed
    s = me.speaker_cer(ref, hyp)
    assert (s["errors"], s["ref_chars"], s["speaker_cer"]) == (2, 6, 33.33)
    assert s["mapping"] == {"S2": "A", "S1": "B"}


REF_OK = """speaker\tstart_s\tend_s\ttext\tnote
A\t0.0\t3.0\t네 시작할게요\t
B\t2.0\t4.0\t네네\t
A\t5.0\t4.0\t거꾸로\t
B\t6.0\t7.0\t\t
김철수\t8.0\t9.0\t이름을 적음\t
"""


def test_check_reports_transcript_format_problems(tmp_path):
    probs = me.check_ref(_write(tmp_path, "ref.tsv", REF_OK))
    assert [(line, level) for line, level, _ in probs] == [(3, "오류"), (4, "오류"), (5, "오류"), (6, "경고")]
    assert "겹침" in probs[0][2] and "2행" in probs[0][2]
    bad = me.check_ref(_write(tmp_path, "bad.tsv", "speaker\tstart\tend\ttext\nA\t0\t1\t가\n"))
    assert len(bad) == 1 and bad[0][:2] == (1, "오류") and "start_s" in bad[0][2] and "end_s" in bad[0][2]


def test_check_reports_term_file_problems(tmp_path):
    p = _write(tmp_path, "terms.tsv", "예산안\tterm\n김부장\tperson\n\tname\n예산안\n한빛전자\torg\t덤\n")
    assert [(line, level) for line, level, _ in me.check_terms(p)] == [(2, "오류"), (3, "오류"), (4, "경고"), (5, "오류")]


def test_templates_pass_the_check():
    assert me.check_ref(os.path.join(ROOT, "docs", "phase3", "transcript_template.tsv")) == []
    assert me.check_terms(os.path.join(ROOT, "docs", "phase3", "terms_template.tsv")) == []


def test_check_command_exit_code(tmp_path, capsys):
    assert me.check_main([_write(tmp_path, "ref.tsv", REF_OK)]) == 1
    out = capsys.readouterr().out
    assert "ref.tsv:4: 오류" in out and "오류 3건" in out
    ok = _write(tmp_path, "ok.tsv", "speaker\tstart_s\tend_s\ttext\tnote\nA\t0\t1\t네\t\n")
    assert me.check_main([ok]) == 0 and "문제 없음" in capsys.readouterr().out


def _meeting(tmp_path):
    ref = _write(tmp_path, "ref.tsv", "speaker\tstart_s\tend_s\ttext\tnote\n"
                                      "A\t0.0\t4.0\t예산안은 삼십 분 안에 정리하고\t\n"
                                      "B\t4.0\t6.0\t아니요 김부장이 해요\t\n")
    terms = _write(tmp_path, "terms.tsv", "예산안\tterm\n김부장\tname\n")
    live = _write(tmp_path, "live.json", json.dumps([
        {"start_ms": 0, "end_ms": 4000, "text": "예산안은 30분 안에 정리하고", "speaker": "S1"},
        {"start_ms": 4000, "end_ms": 6000, "text": "네 김 부장이 해요", "speaker": "S2"}], ensure_ascii=False))
    off = _write(tmp_path, "off.json", json.dumps([
        {"start_ms": 0, "end_ms": 6000, "text": "예산은 사십 분 안에 정리하고 아니요 김부장이 해요", "speaker": None}],
        ensure_ascii=False))
    base = {"name": "m1", "split": "eval", "ref": ref, "terms": terms}
    return [{**base, "model": "cohere", "mode": "live", "hyp_rows": live},
            {**base, "model": "qwen_ko", "mode": "offline", "hyp_rows": off}]


def test_score_meeting_adds_numbers_terms_by_kind_and_diarization(tmp_path):
    pytest.importorskip("kocer")
    live, off = (me.score_meeting(m) for m in _meeting(tmp_path))
    assert live["model"] == "cohere" and live["mode"] == "live" and live["cer"] > 0       # 아니요 -> 네
    assert live["numbers"]["recall_pct"] == 100.0 and off["numbers"]["recall_pct"] == 0.0
    assert live["terms_by_kind"]["name"]["recall_pct"] == 100.0 and off["terms_by_kind"]["term"]["recall_pct"] == 0.0
    assert live["speakers"]["label_accuracy"] == 1.0 and live["diarization"]["der_pct"] == 0.0
    assert "diarization" not in off                                     # no labels: no speaker scores
    assert {"kind": "응답어", "window": "00:00-01:00", "ref": "아니요", "hyp": "네"} in live["review"]
    assert any(r["kind"] == "숫자" and r["ref"] == "삼십 분 (30)" for r in off["review"])


def test_report_has_one_row_per_model_and_unverified_review_items(tmp_path):
    pytest.importorskip("kocer")
    res = [me.score_meeting(m) for m in _meeting(tmp_path)]
    md = me.report_md(res)
    assert "## m1" in md and "| cohere/live |" in md and "| qwen_ko/offline |" in md
    assert "검토 필요" in md and "미검증" in md
    rows = me.review_rows(res)
    assert rows and all(r["사람_판정"] == "" and r["meeting"] == "m1" for r in rows)


def test_main_writes_outputs_and_never_overwrites(tmp_path, monkeypatch, capsys):
    pytest.importorskip("kocer")
    man = _write(tmp_path, "manifest.json", json.dumps(_meeting(tmp_path), ensure_ascii=False))
    out = str(tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["meeting_eval.py", man, out])
    me.main()
    with open(os.path.join(out, "meeting_eval.json"), encoding="utf-8") as f:
        j = json.load(f)
    assert [m["model"] for m in j["meetings"]] == ["cohere", "qwen_ko"]
    assert set(j["by_system"]) == {"cohere/live", "qwen_ko/offline"} and j["by_split"] == {}
    assert os.path.exists(os.path.join(out, "report.md")) and os.path.exists(os.path.join(out, "review.tsv"))
    with pytest.raises(SystemExit):
        me.main()                                                     # the same out dir again: refused


def test_quotes_in_text_are_kept_verbatim_and_never_swallow_rows(tmp_path):
    p = _write(tmp_path, "q.tsv", 'speaker\tstart_s\tend_s\ttext\tnote\n'
                                  'A\t0\t2\t"안녕 하세요 라고 했어요\t\n'
                                  'B\t2\t4\t그는 "네" 라고\t\n'
                                  'A\t5\t4\t거꾸로\t\n')
    assert [r["text"] for r in me.read_ref(p)] == ['"안녕 하세요 라고 했어요', '그는 "네" 라고', "거꾸로"]
    assert [(line, level) for line, level, _ in me.check_ref(p)] == [(4, "오류")]


def test_numbers_match_over_the_whole_meeting_not_per_window():
    ref = [{"start_ms": 50000, "end_ms": 70000, "text": "삼천 원 입니다"}]
    hyp = [{"start_ms": 50000, "end_ms": 59000, "text": "삼천 원"}, {"start_ms": 61000, "end_ms": 70000, "text": "입니다"}]
    s = me.number_stats(me.windows(ref, hyp), me.window_labels(ref, hyp))
    assert (s["recall_pct"], s["precision_pct"]) == (100.0, 100.0)
    assert s["mismatches"]                                              # per-window hints stay for review


def test_check_catches_empty_files_bad_times_and_a_negated_overlap_note(tmp_path):
    head = "speaker\tstart_s\tend_s\ttext\tnote\n"
    assert [(line, level) for line, level, _ in me.check_ref(_write(tmp_path, "h.tsv", head))] == [(1, "오류")]
    p = _write(tmp_path, "t.tsv", head + "A\tnan\t1\t가\t\n"
                                         "A\t0\tinf\t나\t\n"
                                         "B\t30000\t32000\t다\t\n"            # milliseconds written as seconds
                                         "A\t40\t43\t라\t\n"
                                         "B\t41\t44\t마\t겹침 아님\n")
    assert [(line, level) for line, level, _ in me.check_ref(p)] == [(2, "오류"), (3, "오류"), (4, "오류"), (6, "오류")]


def test_check_terms_same_term_with_another_kind_is_an_error(tmp_path):
    p = _write(tmp_path, "t.tsv", "한빛\torg\n한빛\tproduct\n예산안\n예산안\tterm\n")
    assert [(line, level) for line, level, _ in me.check_terms(p)] == [(2, "오류"), (4, "경고")]


def test_unknown_split_is_rejected_before_scoring(tmp_path):
    ms = _meeting(tmp_path)
    ms[0]["split"] = "test"
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        me.main([_write(tmp_path, "m.json", json.dumps(ms, ensure_ascii=False)), str(out)])
    assert not os.path.exists(out / "meeting_eval.json")


def test_report_warns_when_systems_cover_different_meetings(tmp_path):
    pytest.importorskip("kocer")
    ms = _meeting(tmp_path)
    res = [me.score_meeting(m) for m in ms + [{**ms[0], "name": "m2"}]]       # cohere/live has m1 and m2
    md = me.report_md(res)
    assert "회의 집합이 다릅니다" in md and "±0.5초" in md
    assert "회의 집합이 다릅니다" not in me.report_md(res[:2])


def test_outputs_are_written_as_utf8(tmp_path, monkeypatch):
    pytest.importorskip("kocer")
    seen, real = [], open

    def spy(path, mode="r", *a, **kw):
        if "w" in mode:
            seen.append((os.path.basename(str(path)), kw.get("encoding")))
        return real(path, mode, *a, **kw)
    monkeypatch.setattr(me, "open", spy, raising=False)
    me.main([_write(tmp_path, "m.json", json.dumps(_meeting(tmp_path), ensure_ascii=False)), str(tmp_path / "out")])
    assert {n for n, _ in seen} == {"meeting_eval.json", "report.md", "review.tsv"}
    assert all(enc == "utf-8" for _, enc in seen)
