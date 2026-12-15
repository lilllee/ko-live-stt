from server.gateway import FRAME, Endpointer
from tests.fakes import continuous_talk, speech_like

CH = 1600   # 100 ms chunks


def run(ep, audio, t_of=lambda i: None):
    ev = []
    for i in range(0, len(audio), CH):
        for kind, _, _, pos in ep.push(audio[i:i + CH], t_arrival=t_of(i // CH)):
            ev.append((kind, pos, i // CH, ep.commit_pos(), ep.utt_start_pos))
    return ev


def test_start_pos_offsets_positions():
    ep = Endpointer(start_pos=16000 * 5)
    ev = run(ep, speech_like(reps=1))
    starts = [e for e in ev if e[0] == "start"]
    assert starts and starts[0][1] >= 80000
    assert ep.pos == 80000 + len(speech_like(reps=1)) // FRAME * FRAME


def test_last_voiced_tracks_arrival():
    ep = Endpointer()
    ev = run(ep, speech_like(reps=1), t_of=lambda i: float(i))
    ends = [e for e in ev if e[0] == "end"]
    assert ends, "utterance did not end"
    e = ends[0][2]
    assert e - 10 <= ep.last_voiced_t <= e - 6
    assert ep.last_voiced_pos <= ends[0][1] - 16000 * 0.6


def test_commit_pos_inside_and_outside_utterance():
    ep = Endpointer()
    ev = run(ep, speech_like(reps=1))
    inside = [e for e in ev if e[0] == "audio"]
    assert inside and all(c == u for _, _, _, c, u in inside)
    end = [e for e in ev if e[0] == "end"][0]
    assert end[3] >= end[4]
    assert ep.commit_pos() <= ep.pos


def test_defaults_unchanged():
    ep = Endpointer()
    assert ep.pos == 0 and ep.commit_pos() == 0


def ends_s(ep, audio):
    return [round(pos / 16000, 2) for kind, pos, *_ in run(ep, audio) if kind == "end"]


def utt_lengths(ep, audio):
    return [(pos - start) / 16000 for kind, pos, _, _, start in run(ep, audio) if kind == "end"]


def test_default_waits_for_long_pause_up_to_28s():
    assert ends_s(Endpointer(), continuous_talk(0.4, 10))[0] == 28.0


def test_long_utterance_ends_at_a_short_pause():
    from server.gateway import SESSION_END_STEPS, SESSION_MAX_UTT_S
    ep = Endpointer(end_steps=SESSION_END_STEPS, max_utt_s=SESSION_MAX_UTT_S)
    lengths = utt_lengths(ep, continuous_talk(0.4, 10))
    assert len(lengths) >= 3
    assert 6.0 <= lengths[0] <= 12.0
    assert max(lengths) <= SESSION_MAX_UTT_S + 0.1


def test_no_early_cut_at_short_pause():
    from server.gateway import SESSION_END_STEPS, SESSION_MAX_UTT_S
    ep = Endpointer(end_steps=SESSION_END_STEPS, max_utt_s=SESSION_MAX_UTT_S)
    assert min(utt_lengths(ep, continuous_talk(0.25, 10))) >= 6.0 - 0.1


def test_no_pause_at_all_capped():
    from server.gateway import SESSION_END_STEPS, SESSION_MAX_UTT_S
    ep = Endpointer(end_steps=SESSION_END_STEPS, max_utt_s=SESSION_MAX_UTT_S)
    assert max(utt_lengths(ep, continuous_talk(0.0, 8))) <= SESSION_MAX_UTT_S + 0.1
