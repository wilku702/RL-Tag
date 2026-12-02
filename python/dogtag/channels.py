"""Side channel for game events. Mirrors DogTagEventChannel.cs."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from mlagents_envs.side_channel.side_channel import IncomingMessage, SideChannel

CHANNEL_ID = uuid.UUID("3f1a9b52-7c4e-4d8a-9e61-0b2d5c7a8e14")
EVENT_NAMES = {0: "tag", 1: "fall", 2: "timeout", 3: "out_of_bounds"}


@dataclass(frozen=True)
class GameEvent:
    kind: str  # "tag", "fall", "timeout" or "out_of_bounds"
    arena: int
    dog: int  # the tagger or the dog that fell; -1 when no dog applies
    seconds: float  # since the episode started


class DogTagEventChannel(SideChannel):
    def __init__(self) -> None:
        super().__init__(CHANNEL_ID)
        self._events: list[GameEvent] = []

    def on_message_received(self, msg: IncomingMessage) -> None:
        kind = msg.read_int32()
        self._events.append(
            GameEvent(EVENT_NAMES.get(kind, str(kind)), msg.read_int32(), msg.read_int32(), msg.read_float32())
        )

    def pop(self) -> list[GameEvent]:
        events, self._events = self._events, []
        return events
