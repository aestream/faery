from __future__ import annotations

import collections.abc
import socket
import typing

import numpy

from . import enums, events_stream_state


def encode(
    stream: collections.abc.Iterable[numpy.ndarray],
    address: tuple[str, int] | tuple[str, int, int | None, str | None],
    events_per_packet: int | None = None,
    format: enums.UdpFormat = "t64_x16_y16_on8",
    on_progress: typing.Callable[
        [events_stream_state.EventsStreamState], None
    ] = lambda _: None,
):
    if events_per_packet is None:
        # spiffer transfers batches of up to 256 events (SPIFFER_BATCH_SIZE)
        events_per_packet = 256 if format == "spiffer" else 100

    ipv6 = len(address) == 4
    if ipv6:
        if address[2] is None and address[3] is None:
            address = (address[0], address[1])
        elif address[3] is None:
            address = (address[0], address[1], address[2])  # type: ignore
    udp_socket = socket.socket(
        socket.AF_INET6 if ipv6 else socket.AF_INET,
        socket.SOCK_DGRAM,
    )
    state_manager = events_stream_state.StateManager(
        stream=stream, on_progress=on_progress
    )
    if format == "t64_x16_y16_on8":
        state_manager.start()
        for events in stream:
            for index in range(0, len(events), events_per_packet):
                udp_socket.sendto(
                    events[index : index + events_per_packet].tobytes(), address
                )
            state_manager.commit(events=events)
        state_manager.end()
    elif format == "t32_x16_y15_on1":
        buffer = numpy.zeros(
            events_per_packet,
            [("t", "<u4"), ("x", "<u2"), ("y+on", "<u2")],
        )
        state_manager.start()
        for events in stream:
            for index in range(0, len(events), events_per_packet):
                selection = events[index : index + events_per_packet]
                buffer[0 : len(selection)]["t"] = selection["t"] & 0xFFFFFFFF
                buffer[0 : len(selection)]["x"] = selection["x"]
                buffer[0 : len(selection)]["y+on"] = (
                    (selection["y"] << 1) & 0x7FFF
                ) | (selection["on"] & 1)
                udp_socket.sendto(buffer[0 : len(selection)].tobytes(), address)
            state_manager.commit(events=events)
        state_manager.end()
    elif format.lower().startswith("spif"):
        # spiffer events are 32-bit words in host (little-endian) byte order:
        # [31] timestamp flag (set: absent), [30:16] x, [15] polarity, [14:0] y.
        # Timestamps are dropped, as spiffer does not transmit them.
        buffer = numpy.zeros(events_per_packet, dtype="<u4")
        state_manager.start()
        for events in stream:
            for index in range(0, len(events), events_per_packet):
                selection = events[index : index + events_per_packet]
                buffer[0 : len(selection)] = (
                    0x80000000
                    | ((selection["x"].astype("<u4") & 0x7FFF) << 16)
                    | (selection["on"].astype("<u4") << 15)
                    | (selection["y"].astype("<u4") & 0x7FFF)
                )
                udp_socket.sendto(buffer[0 : len(selection)].tobytes(), address)
            state_manager.commit(events=events)
        state_manager.end()
    else:
        raise Exception(f'unknown format "{format}"')
