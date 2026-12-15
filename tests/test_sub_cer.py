import json

from scripts.sub_cer import hyp_from_session, parse_subs, score_text

SRT = """1
00:00:01,000 --> 00:00:03,500
안녕하세요 <i>여러분</i>

2
00:00:04,000 --> 00:00:06,000
오늘 회의를
시작하겠습니다

3
00:01:10,000 --> 00:01:12,000
범위 밖 문장
"""

VTT = """WEBVTT
Kind: captions

00:00:01.000 --> 00:00:03.000 align:start
<c>안녕하세요</c>

00:00:03.000 --> 00:00:05.000
안녕하세요
반갑습니다

00:00:05.000 --> 00:00:07.000
반갑습니다
"""


def test_srt_text_and_tags():
    cues = parse_subs(SRT)
    assert [c["text"] for c in cues] == ["안녕하세요 여러분", "오늘 회의를 시작하겠습니다", "범위 밖 문장"]
    assert cues[1]["start_s"] == 4.0 and cues[2]["end_s"] == 72.0


def test_vtt_rolling_lines_not_doubled():
    cues = parse_subs(VTT)
    assert " ".join(c["text"] for c in cues) == "안녕하세요 반갑습니다"


def test_window_cuts_cues():
    cues = parse_subs(SRT, from_s=0, to_s=60)
    assert len(cues) == 2


def test_score_ignores_space_and_punct():
    r = score_text("오늘 회의를 시작하겠습니다.", "오늘회의를 시작 하겠습니다")
    assert r["cer"] == 0.0 and r["ref_chars"] == 12


def test_score_counts_errors():
    r = score_text("인식하잖아", "이직하잖아")
    assert r["errors"] == 2 and r["cer"] == 40.0          # 인→이, 식→직


def test_hyp_from_session(tmp_path):
    d = tmp_path / "20261211_000000_aaaaaaaa"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"id": "aaaaaaaa-0000-4000-8000-000000000000", "created_unix_ms": 1}))
    lines = [{"type": "final", "utt_id": "mic-0", "source": "mic", "start_ms": 0, "end_ms": 900, "text": "첫 줄"},
             {"type": "final", "utt_id": "mic-1000", "source": "mic", "start_ms": 1000, "end_ms": 1900, "text": ""},
             {"type": "final", "utt_id": "mic-2000", "source": "mic", "start_ms": 2000, "end_ms": 2900, "text": "둘째"}]
    (d / "transcript.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in lines))
    assert hyp_from_session(str(tmp_path), "aaaaaaaa-0000-4000-8000-000000000000") == "첫 줄 둘째"


def test_escaped_font_tags_and_entities_removed():
    vtt = ("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n"
           "- 그렇죠 - &lt;font color=#00FF96FF&gt;우리나라보다 더?&lt;/font&gt; A&amp;B\n")
    assert parse_subs(vtt)[0]["text"] == "- 그렇죠 - 우리나라보다 더? A&B"
