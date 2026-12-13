"""A browser's bundled offer reaches pipecat's peer on the port the browser keeps
(#398, retired by #570).

pipecat 1.13 answered with `bundlePolicy=MAX_BUNDLE`, so every m-line of the
offer shared one ICE transport, and aiortc filled it from each m-line in turn:
the last one's candidates won. A browser bundles on the *first* m-line and
closes the others' ports once the answer arrives, so a caller who cannot reach
the server's own address (a container behind Docker Desktop) was checked on a
port it had closed. TurnCall rewrote the offer (`orchestrator/webrtc_offer.py`)
so every m-line carried the first one's candidates.

pipecat 1.18 reads the first m-line's, so the module is gone. This is its
pin: it fails if pipecat or aiortc goes back to the last m-line, which is when
the module's rewrite is needed again (it is in git history, before #570).
"""

import pytest
from aiortc import RTCPeerConnection

pytestmark = pytest.mark.unit


async def _browser_offer() -> str:
    """What pipecat's JS client offers: audio, two video m-lines and a data
    channel, each gathered on its own port, candidates in the SDP."""
    pc = RTCPeerConnection()
    pc.addTransceiver("audio", direction="sendrecv")
    pc.addTransceiver("video", direction="sendrecv")
    pc.addTransceiver("video", direction="recvonly")
    pc.createDataChannel("rtvi")
    await pc.setLocalDescription(await pc.createOffer())
    sdp = pc.localDescription.sdp
    await pc.close()
    return sdp


def _ports_by_mline(sdp: str) -> list[set[int]]:
    ports: list[set[int]] = []
    for line in sdp.splitlines():
        if line.startswith("m="):
            ports.append(set())
        elif line.startswith("a=candidate:") and ports:
            ports[-1].add(int(line.split()[5]))
    return ports


async def _ports_pipecat_checks(sdp: str) -> set[int]:
    from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

    connection = SmallWebRTCConnection(ice_servers=[])
    await connection.initialize(sdp=sdp, type="offer")
    try:
        ice = connection.pc.getTransceivers()[0].receiver.transport.transport
        return {c.port for c in ice.getRemoteCandidates()}
    finally:
        await connection.pc.close()


@pytest.mark.asyncio
async def test_pipecat_checks_the_port_the_browser_keeps() -> None:
    """The offer as the browser sends it, untouched."""
    offer = await _browser_offer()
    first, *_, last = _ports_by_mline(offer)
    assert first and last and first != last

    assert await _ports_pipecat_checks(offer) == first
