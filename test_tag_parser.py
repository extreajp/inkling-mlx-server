"""Minimal self-check for TagParser."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from inkling_openai_server import TagParser


def run_feed(chunks):
    parser = TagParser()
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    tail = []
    parser.finish(tail)
    events.extend(tail)
    return events


def main() -> None:
    chunks = [
        "<|message_model|><|content_thinking|>think ",
        "more<|end_message|><|message_model|><|content_text|>hello",
        " world<|end_message|>",
    ]
    events = run_feed(chunks)
    reasoning = "".join(p for k, p in events if k == "reasoning")
    content = "".join(p for k, p in events if k == "content")
    assert reasoning == "think more" and content == "hello world", events

    chunks2 = [
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Osaka\"}}<|end_message|>"
        "<|message_model|>get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"tz\":\"JST\"}}<|end_message|>",
    ]
    events2 = run_feed(chunks2)
    assert len(events2) == 2 and all(e[0] == "tool_call" for e in events2), events2
    assert [e[1]["index"] for e in events2] == [0, 1], events2
    assert events2[0][1]["function"]["name"] == "get_weather", events2
    assert events2[1][1]["function"]["name"] == "get_time", events2

    # partial tag handling
    chunks3 = ["hello<|content", "_text|>world"]
    events3 = run_feed(chunks3)
    assert events3 == [("content", "world")], events3

    print("tag parser self-check: OK")


if __name__ == "__main__":
    main()