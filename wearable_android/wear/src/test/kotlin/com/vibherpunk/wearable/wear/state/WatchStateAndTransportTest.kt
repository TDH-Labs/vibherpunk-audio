package com.vibherpunk.wearable.wear.state

import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.wear.transport.PhoneChannelTransport
import com.vibherpunk.wearable.wear.transport.PhoneChannelTransport.NodeSelection
import com.vibherpunk.wearable.wear.transport.PhoneChannelTransport.NodeSnapshot
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class WatchStateAndTransportTest {
    @Test
    fun channelClientStrictlyRequiresNearbyNode() {
        val empty = PhoneChannelTransport.selectNearbyPhoneNode(emptyList())
        assertIs<NodeSelection.Blocked>(empty)

        val cloudOnly = PhoneChannelTransport.selectNearbyPhoneNode(
            listOf(NodeSnapshot(id = "p1", displayName = "Pixel Phone", isNearby = false)),
        )
        assertIs<NodeSelection.Blocked>(cloudOnly)
        assertTrue(cloudOnly.reason.contains("isNearby=false"))

        val nearby = PhoneChannelTransport.selectNearbyPhoneNode(
            listOf(
                NodeSnapshot(id = "p1", displayName = "Cloud Phone", isNearby = false),
                NodeSnapshot(id = "p2", displayName = "GrapheneOS Phone", isNearby = true),
            ),
        )
        val selected = assertIs<NodeSelection.Selected>(nearby)
        assertEquals("p2", selected.node.id)
    }

    @Test
    fun callApprovalOverlayParsesAndBuildsApproveRejectPayloads() {
        val promptJson = """
            {
              "type": "call.approval_prompt",
              "request_id": "req-123",
              "nonce": "n-456",
              "to": "+15035550199",
              "recipient_label": "Dentist",
              "purpose": "Confirm 2pm appointment",
              "is_external": true,
              "expires_at_ms": 1765160000000
            }
        """.trimIndent()
        val decoded = ControlPlaneCodec.decode(promptJson)
        val next = WatchConversationStateMachine.applyControlMessage(
            WatchConversationStateMachine.UiState(sessionRunning = true),
            decoded,
        )
        val prompt = next.pendingCallPrompt
        assertNotNull(prompt)
        assertEquals("req-123", prompt.requestId)
        assertEquals("n-456", prompt.nonce)
        assertTrue(prompt.isExternal)

        val approveJson = WatchConversationStateMachine.buildCallDecisionJson(
            approve = true,
            requestId = prompt.requestId,
            nonce = prompt.nonce,
        )
        assertTrue(approveJson.contains("\"type\":\"call.approve\""))
        assertTrue(approveJson.contains("\"request_id\":\"req-123\""))
        assertTrue(approveJson.contains("\"nonce\":\"n-456\""))

        val cleared = WatchConversationStateMachine.applyControlMessage(
            next,
            ControlPlaneCodec.decode("""{"type":"call.dialing"}"""),
        )
        assertNull(cleared.pendingCallPrompt)
    }

    @Test
    fun sessionReadyTransitionsConnectingToListeningWithoutClobberingSpeaking() {
        val connecting = WatchConversationStateMachine.UiState(
            sessionRunning = true,
            phase = WatchConversationStateMachine.SessionPhase.CONNECTING,
            transportStatus = "Linked: Pixel 10 Pro · awaiting bridge",
        )
        val ready = ControlPlaneCodec.decode(
            """{"type":"session.ready","session_id":"wb-903","utterance_id":3,"frame_ms":20}""",
        )
        val listening = WatchConversationStateMachine.applyControlMessage(connecting, ready)
        assertEquals(WatchConversationStateMachine.SessionPhase.LISTENING, listening.phase)
        assertEquals("Connected", listening.transportStatus)
        assertEquals(3, listening.activeUtteranceId)

        val speaking = WatchConversationStateMachine.applyControlMessage(
            listening,
            ControlPlaneCodec.decode("""{"type":"tts.start","utterance_id":4,"frame_ms":20,"sample_rate":24000}"""),
        )
        assertEquals(WatchConversationStateMachine.SessionPhase.SPEAKING, speaking.phase)
        assertEquals(4, speaking.activeUtteranceId)

        val afterDuplicateReady = WatchConversationStateMachine.applyControlMessage(speaking, ready)
        assertEquals(WatchConversationStateMachine.SessionPhase.SPEAKING, afterDuplicateReady.phase)
        assertEquals(4, afterDuplicateReady.activeUtteranceId)
    }

    @Test
    fun phoneChannelTransportBuildsSessionStartHandshakeAndBoundedBackoff() {
        val handshake = ControlPlaneCodec.decode(PhoneChannelTransport.buildInitialHandshakeJson())
        val start = assertIs<ControlPlaneCodec.SessionStart>(handshake)
        assertEquals(20, start.frameMs)

        assertEquals(1_000L, PhoneChannelTransport.nextReconnectDelayMs(1))
        assertEquals(2_000L, PhoneChannelTransport.nextReconnectDelayMs(2))
        assertEquals(4_000L, PhoneChannelTransport.nextReconnectDelayMs(3))
        assertEquals(5_000L, PhoneChannelTransport.nextReconnectDelayMs(4))
        assertEquals(5_000L, PhoneChannelTransport.nextReconnectDelayMs(9))
    }

    @Test
    fun bridgeDownStatesClearConnectedStatusAndAllowUtteranceResetOnReconnect() {
        val connected = WatchConversationStateMachine.UiState(
            sessionRunning = true,
            phase = WatchConversationStateMachine.SessionPhase.LISTENING,
            transportStatus = "Connected",
            activeUtteranceId = 5,
        )

        val reconnecting = WatchConversationStateMachine.applyControlMessage(
            connected,
            ControlPlaneCodec.decode("""{"type":"state","state":"reconnecting","reason":"Closed (1011)"}"""),
        )
        assertEquals(WatchConversationStateMachine.SessionPhase.CONNECTING, reconnecting.phase)
        assertEquals("Bridge reconnecting: Closed (1011)", reconnecting.transportStatus)

        val failed = WatchConversationStateMachine.applyControlMessage(
            reconnecting,
            ControlPlaneCodec.decode("""{"type":"state","state":"failed","reason":"Auth rejected (HTTP 403)"}"""),
        )
        assertEquals(WatchConversationStateMachine.SessionPhase.CONNECTING, failed.phase)
        assertEquals("Bridge failed: Auth rejected (HTTP 403)", failed.transportStatus)

        val disconnected = WatchConversationStateMachine.applyControlMessage(
            connected,
            ControlPlaneCodec.decode("""{"type":"state","state":"disconnected"}"""),
        )
        assertEquals(WatchConversationStateMachine.SessionPhase.CONNECTING, disconnected.phase)
        assertEquals("Bridge disconnected", disconnected.transportStatus)

        val reconnected = WatchConversationStateMachine.applyControlMessage(
            reconnecting,
            ControlPlaneCodec.decode("""{"type":"session.ready","session_id":"wb-new","utterance_id":1,"frame_ms":20}"""),
        )
        assertEquals(WatchConversationStateMachine.SessionPhase.LISTENING, reconnected.phase)
        assertEquals("Connected", reconnected.transportStatus)
        assertEquals(1, reconnected.activeUtteranceId)
    }
}
