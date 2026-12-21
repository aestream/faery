from __future__ import annotations

import collections.abc
import socket
import threading
import time
import types

import numpy
import numpy.typing

from . import enums, events_stream


class Receiver:
    def target(self):
        while self.running:
            try:
                read = self.socket.recv_into(self.buffer)
                if read > 0:
                    self.queue.append(
                        (
                            bytes(self.buffer[0:read]),
                            time.perf_counter_ns() // 1000,
                        )
                    )
            except socket.timeout:
                pass

    def __init__(
        self,
        address: tuple[str, int] | tuple[str, int, int | None, str | None],
    ):
        ipv6 = len(address) == 4
        if ipv6:
            if address[2] is None and address[3] is None:
                self.address = (address[0], address[1])
            elif address[3] is None:
                self.address = (address[0], address[1], address[2])
        self.socket = socket.socket(
            socket.AF_INET6 if ipv6 else socket.AF_INET,
            socket.SOCK_DGRAM,
        )
        self.socket.settimeout(0.1)
        self.socket.bind(address)
        self.buffer = bytearray(65536)
        self.queue: collections.deque[tuple[bytes, int]] = collections.deque()
        self.running = True
        self.thread = threading.Thread(target=self.target, daemon=True)
        self.thread.start()

    def __enter__(self) -> Receiver:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> bool:
        self.running = False
        self.thread.join()
        return False

    def next(self) -> tuple[bytes, int]:
        """Returns the next packet and its arrival time in microseconds."""
        while True:
            try:
                return self.queue.popleft()
            except IndexError:
                time.sleep(0.02)


class Decoder(events_stream.EventsStream):
    def __init__(
        self,
        dimensions: tuple[int, int],
        address: tuple[str, int] | tuple[str, int, int | None, str | None],
        format: enums.UdpFormat = "t64_x16_y16_on8",
    ):
        super().__init__()
        self.inner_dimensions = dimensions
        self.address = address

        self.format = format

    def dimensions(self) -> tuple[int, int]:
        return self.inner_dimensions

    def __iter__(self) -> collections.abc.Iterator[numpy.ndarray]:
        previous_t = 0
        if self.format == "t64_x16_y16_on8":
            with Receiver(self.address) as receiver:
                while True:
                    raw_bytes, _ = receiver.next()
                    events = numpy.frombuffer(
                        raw_bytes[0 : (len(raw_bytes) // 13) * 13],
                        dtype=events_stream.EVENTS_DTYPE,
                    )
                    if len(events) > 0 and events["t"][0] >= previous_t:
                        previous_t = events["t"][-1]
                        yield events
        elif self.format == "t32_x16_y15_on1":
            offset = 0
            with Receiver(self.address) as receiver:
                dtype = numpy.dtype([("t", "<u4"), ("x", "<u2"), ("y+on", "<u2")])
                while True:
                    raw_bytes, _ = receiver.next()
                    raw_events: numpy.typing.NDArray[numpy.void] = numpy.frombuffer(
                        raw_bytes[0 : (len(raw_bytes) // 8) * 8],
                        dtype=dtype,
                    )
                    if len(raw_events) > 0:
                        events: numpy.typing.NDArray[numpy.void] = numpy.ndarray(
                            len(raw_events),
                            dtype=events_stream.EVENTS_DTYPE,
                        )
                        events["t"] = raw_events["t"]
                        events["x"] = raw_events["x"]
                        events["y"] = raw_events["y+on"] >> 1
                        events["on"] = raw_events["y+on"] & 1
                        events["t"] += offset
                        if events["t"][0] >= previous_t:
                            previous_t = events["t"][-1]
                            yield events
                        elif previous_t - events["t"][0] > (1 << 31):
                            # if the time difference between the current packet and the previous packet
                            # is more than 2**31, assume a timestamp wrap around rather than a packet drop
                            offset += 1 << 32
                            events["t"] += 1 << 32
                            yield events
        elif self.format.lower().startswith("spif"):
            # spiffer events are 32-bit words in host (little-endian) byte order:
            # [31] timestamp flag (always 1: absent), [30:16] x, [15] polarity, [14:0] y.
            # spiffer does not transmit timestamps, so each packet is stamped with
            # its arrival time (microseconds, monotonic clock).
            with Receiver(self.address) as receiver:
                while True:
                    raw_bytes, arrival_time = receiver.next()
                    words = numpy.frombuffer(
                        raw_bytes[0 : (len(raw_bytes) // 4) * 4], dtype="<u4"
                    )
                    if len(words) > 0:
                        events: numpy.typing.NDArray[numpy.void] = numpy.ndarray(
                            len(words),
                            dtype=events_stream.EVENTS_DTYPE,
                        )
                        events["t"] = arrival_time
                        events["x"] = (words >> 16) & 0x7FFF
                        events["y"] = words & 0x7FFF
                        events["on"] = (words >> 15) & 1
                        yield events
        else:
            raise Exception(f'unknown format "{self.format}"')
