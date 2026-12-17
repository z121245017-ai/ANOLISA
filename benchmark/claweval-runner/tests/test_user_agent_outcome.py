# Copyright 2026 Alibaba Cloud
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exclude incomplete simulated dialogues from grading."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ce_runner import agent


def _reply(text):
    message = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def dialogue(tmp_path, monkeypatch):
    task = tmp_path / "task.yaml"
    task.write_text(
        "task_id: C01\nprompt: Ask for a date\nuser_agent:\n  enabled: true\n",
        encoding="utf-8",
    )
    session = tmp_path / "trial.jsonl"
    session.write_text(
        '{"type":"message","message":{"role":"assistant","content":"Which day?"}}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(agent._tls, "reason", "", raising=False)
    monkeypatch.setattr(agent, "run_agent", Mock(return_value=str(session)))
    followup = Mock(return_value=str(session))
    monkeypatch.setattr(agent, "_run_agent_continue", followup)
    sleep = Mock()
    monkeypatch.setattr(agent.time, "sleep", sleep)
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "openai", sdk)
    send = sdk.OpenAI.return_value.chat.completions.create

    def run():
        cfg = {"api_key": "offline", "base_url": "http://localhost", "model_id": "test"}
        return agent.run_agent_with_user_agent("trial", str(task), 10, cfg)

    return run, session, send, followup, sleep


@pytest.mark.parametrize(
    ("failure", "error", "attempts"),
    [
        (TimeoutError("request details"), "TimeoutError", 10),
        ([_reply("  ")], "empty reply", 1),
        ([_reply(None)], "empty reply", 1),
        (None, "openai", 0),
    ],
)
def test_failed_simulated_turn_excludes_partial_session(
    dialogue, monkeypatch, failure, error, attempts
):
    run, session, send, followup, sleep = dialogue
    if failure is None:
        monkeypatch.setitem(sys.modules, "openai", None)
    else:
        send.side_effect = failure

    assert run() == ""
    assert error in agent.last_agent_error()
    assert "request details" not in agent.last_agent_error()
    assert session.is_file()
    assert send.call_count == attempts
    assert sleep.call_count == max(0, attempts - 1)
    followup.assert_not_called()


def test_failed_second_turn_excludes_the_followup_session(dialogue):
    run, session, send, followup, _ = dialogue
    send.side_effect = [_reply("Friday")] + [TimeoutError()] * 10

    assert run() == ""
    assert "TimeoutError after 10 attempts at round 2" in agent.last_agent_error()
    assert session.is_file()
    followup.assert_called_once()


def test_successful_retry_and_explicit_done_keep_dialogue(dialogue):
    run, session, send, followup, sleep = dialogue
    send.side_effect = [TimeoutError(), _reply("Friday"), _reply("[DONE]")]

    assert run() == str(session)
    assert agent.last_agent_error() == ""
    assert send.call_count == 3
    sleep.assert_called_once()
    followup.assert_called_once()
    assert followup.call_args.args[1] == "[user_agent]\nFriday"
