"""Stream events over UDP on localhost: an infinite source, sliced to finite.

Run from the repository root:

    python skills/live-streaming/examples/udp_loopback.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/udp_loopback.py

Requires: pip install faery numpy
"""

import threading
import time

import numpy

import faery

DIMENSIONS = (640, 480)
ADDRESS = ("localhost", 29911)
FORMAT = "t64_x16_y16_on8"
NUM_EVENTS = 500

# Deterministic test events: no randomness, so the received count is stable.
events = numpy.zeros(NUM_EVENTS, dtype=faery.EVENTS_DTYPE)
events["t"] = numpy.arange(0, NUM_EVENTS * 1000, 1000, dtype=numpy.uint64)
events["x"] = numpy.arange(NUM_EVENTS, dtype=numpy.uint16) % DIMENSIONS[0]
events["y"] = numpy.arange(NUM_EVENTS, dtype=numpy.uint16) % DIMENSIONS[1]
events["on"] = numpy.arange(NUM_EVENTS, dtype=numpy.uint16) % 2 == 0


def run_once(port: int) -> int:
    """Send NUM_EVENTS over UDP and return how many the receiver collected."""
    address = ("localhost", port)
    received = []
    stop = threading.Event()

    def receiver():
        stream = faery.events_stream_from_udp(
            dimensions=DIMENSIONS, address=address, format=FORMAT
        )
        # The UDP decoder is an infinite stream: it has no known end.
        # Slice it to bound the collection.
        for packet in stream.time_slice(0 * faery.us, 10 * faery.s):
            received.append(packet)
            if stop.is_set():
                break

    def sender():
        time.sleep(1.0)  # give the receiver time to start listening
        faery.events_stream_from_array(events, DIMENSIONS).to_udp(
            address, format=FORMAT, events_per_packet=99
        )
        time.sleep(1.0)  # give the receiver time to collect all packets
        stop.set()

    receiver_thread = threading.Thread(target=receiver, daemon=True)
    sender_thread = threading.Thread(target=sender, daemon=True)
    receiver_thread.start()
    sender_thread.start()
    sender_thread.join()
    receiver_thread.join(timeout=10.0)
    return sum(len(packet) for packet in received)


# Loopback UDP can drop packets transiently; retry, and print only the
# confirmed result so the output stays deterministic.
received = 0
for attempt in range(5):
    received = run_once(29911 + attempt)
    if received == NUM_EVENTS:
        break
print(f"sent {NUM_EVENTS} events over UDP, received {received}")

# Guardrail: the raw UDP decoder stream is infinite (EventsStream) — collecting
# it with to_array does not exist; time_slice makes it finite.
live = faery.events_stream_from_udp(dimensions=DIMENSIONS, address=ADDRESS, format=FORMAT)
print(f"udp stream to_array exists: {hasattr(live, 'to_array')}")
finite = live.time_slice(0 * faery.s, 5 * faery.s)
print(f"after time_slice, to_array exists: {hasattr(finite, 'to_array')}")
