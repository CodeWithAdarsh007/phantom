"""T22 (logic): constrained command parser, English + Hinglish, validated speaker numbers."""
import pytest

from backend.commands import ACTIONS, parse_command


@pytest.mark.parametrize("text,action,spk", [
    ("solo speaker two", "solo", 2), ("Mute speaker 1", "mute", 1), ("only listen to speaker three", "solo", 3),
    ("solo speaker teen", "solo", 3), ("speaker do ko mute karo", "mute", 2), ("unmute speaker 2", "unmute", 2),
])
def test_speaker_actions(text, action, spk):
    r = parse_command(text, 3)
    assert r["ok"] and r["action"] == action and r["speaker"] == spk


@pytest.mark.parametrize("text,action", [
    ("restore all", "restore_all"), ("play the original", "original"), ("reduce background noise", "noise_on"),
    ("stop recording", "stop")])
def test_global_actions(text, action):
    assert parse_command(text)["action"] == action


def test_out_of_range_speaker_refused():
    r = parse_command("solo speaker 5", 3)
    assert not r["ok"] and "no speaker 5" in r["error"]


def test_volume_percent_clamped():
    r = parse_command("set speaker 2 volume to 250 percent", 3)
    assert r["action"] == "volume" and r["gain"] == 2.0


def test_unknown_is_not_an_action():
    r = parse_command("open my email and send everything", 3)
    assert not r.get("ok") or r.get("action") in ACTIONS
    assert r.get("action") not in ("open", "send")
