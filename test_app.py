"""Throwaway verification for app.py using streamlit.testing.v1.AppTest.

Usage:
    set TEST_VIDEO_ID=<11-char video id>   (PowerShell: $env:TEST_VIDEO_ID="...")
    python test_app.py

No video id is hardcoded in this file on purpose — it's a test input, not
project content.
"""
import os
import sys

from streamlit.testing.v1 import AppTest

VIDEO_ID = os.environ.get("TEST_VIDEO_ID", "").strip()
if not VIDEO_ID:
    print("Set TEST_VIDEO_ID=<11-char video id> to run this test. Skipping.")
    sys.exit(0)

at = AppTest.from_file("app.py", default_timeout=600)

# 1) boot with no video -> should show info, no exception
at.run()
assert not at.exception, f"boot failed: {at.exception}"
assert at.info, "expected the 'paste a URL' info message"
print("boot OK (info shown)")

# 2) set the video, run -> index loads, page renders
at.text_input(key="video_input_widget").set_value(VIDEO_ID)
at.run()
assert not at.exception, f"video load failed: {at.exception}"
assert at.session_state["video_id"] == VIDEO_ID
print("video load OK (index prepared)")

# 3) ask a question -> chat messages render
at.chat_input[0].set_value("Tell me about LLMOps")
at.run()
assert not at.exception, f"chat failed: {at.exception}"
msgs = at.session_state["messages"]
assert msgs and msgs[-1]["role"] == "assistant" and len(msgs[-1]["content"]) > 50, \
    f"assistant reply missing: {msgs[-1] if msgs else 'no messages'}"
answer = msgs[-1]["content"]
import re as _re
citations = _re.findall(r"\[\d{1,3}:\d{2}\]", answer)
print("citations found:", citations)
print("sources stored:", len(msgs[-1].get("sources", [])))
print("ALL APP TESTS PASSED")
