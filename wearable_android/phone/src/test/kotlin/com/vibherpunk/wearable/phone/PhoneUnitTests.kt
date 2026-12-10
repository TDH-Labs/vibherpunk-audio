package com.vibherpunk.wearable.phone

import com.vibherpunk.wearable.phone.net.BridgeWebSocketClient
import com.vibherpunk.wearable.phone.service.RelaySessionCoordinator
import com.vibherpunk.wearable.phone.transport.WatchDataLayerTransport
import com.vibherpunk.wearable.protocol.ControlPlaneCodec
import com.vibherpunk.wearable.protocol.OpusPacketCodec
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertTrue
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer

class PhoneUnitTests {
    @Test
    fun watchDataLayerBlocksNonNearbyCloudNodes() {
        val cloudOnly = listOf(
            WatchDataLayerTransport.NodeSnapshot(
                id = "watch-1",
                displayName = "Pixel Watch",
                isNearby = false,
            ),
        )
        val blocked = WatchDataLayerTransport.selectNearbyWatchNode(cloudOnly)
        assertIs<WatchDataLayerTransport.NodeSelection.Blocked>(blocked)
        assertTrue(blocked.reason.contains("isNearby=false"))

        val nearby = listOf(
            WatchDataLayerTransport.NodeSnapshot(
                id = "watch-1",
                displayName = "Pixel Watch",
                isNearby = true,
            ),
        )
        val selected = WatchDataLayerTransport.selectNearbyWatchNode(nearby)
        assertIs<WatchDataLayerTransport.NodeSelection.Selected>(selected)
        assertEquals("watch-1", selected.node.id)
    }

    @Test
    fun bridgeWebSocketClientSendsHeadersAndResumesSessionId() {
        val server = MockWebServer()
        val firstStartLatch = CountDownLatch(1)
        val secondStartLatch = CountDownLatch(1)
        val clientSecondReadyLatch = CountDownLatch(2)
        var capturedAuth: String? = null
        var capturedDevice: String? = null
        var resumedSessionId: String? = null

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    capturedAuth = response.request.header("Authorization")
                    capturedDevice = response.request.header("X-Device-Id")
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    val msg = ControlPlaneCodec.decode(text)
                    if (msg is ControlPlaneCodec.SessionStart) {
                        webSocket.send(
                            """{"type":"session.ready","session_id":"wb-session-42","frame_ms":20}""",
                        )
                        firstStartLatch.countDown()
                        // Force drop so client auto-reconnects with resume_session_id
                        webSocket.close(1011, "simulated_drop")
                    }
                }
            }),
        )

        server.enqueue(
            MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    val msg = ControlPlaneCodec.decode(text)
                    if (msg is ControlPlaneCodec.SessionStart) {
                        resumedSessionId = msg.resumeSessionId
                        webSocket.send(
                            """{"type":"session.ready","session_id":"wb-session-42","frame_ms":20}""",
                        )
                        secondStartLatch.countDown()
                        webSocket.close(1000, "done")
                    }
                }
            }),
        )

        server.start()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val client = BridgeWebSocketClient(scope)
        try {
            val url = server.url("/ws").toString().replaceFirst("http://", "ws://")
            client.connect(
                wssUrl = url,
                token = "secret-tok",
                deviceId = "graphene-9",
                frameMs = OpusPacketCodec.DEFAULT_FRAME_MS,
                listener = object : BridgeWebSocketClient.Listener {
                    override fun onSessionReady(msg: ControlPlaneCodec.SessionReady) {
                        clientSecondReadyLatch.countDown()
                    }
                },
            )
            assertTrue(firstStartLatch.await(5, TimeUnit.SECONDS))
            assertTrue(secondStartLatch.await(5, TimeUnit.SECONDS))
            assertTrue(clientSecondReadyLatch.await(5, TimeUnit.SECONDS))
            assertEquals("Bearer secret-tok", capturedAuth)
            assertEquals("graphene-9", capturedDevice)
            assertEquals("wb-session-42", resumedSessionId)
        } finally {
            client.disconnect()
            scope.cancel()
            runCatching { server.shutdown() }
        }
    }

    @Test
    fun relaySessionCoordinatorReplaysSessionReadyToLateJoiningWatch() {
        val sentToWatch = mutableListOf<String>()
        val sentToBridge = mutableListOf<String>()
        val coordinator = RelaySessionCoordinator(
            defaultFrameMs = 20,
            sendToWatchControl = { sentToWatch += it },
            sendToBridgeControl = {
                sentToBridge += it
                true
            },
        )

        val readyJson = """{"type":"session.ready","session_id":"wb-live-1","utterance_id":3,"frame_ms":20}"""
        val readyDecoded = ControlPlaneCodec.decode(readyJson)

        coordinator.onBridgeStateChanged(BridgeWebSocketClient.ConnectionState.Connected("wb-live-1", resumed = false))
        coordinator.onBridgeControlMessage(readyJson, readyDecoded)
        assertTrue(sentToWatch.isEmpty())

        coordinator.onWatchChannelConnected()
        assertEquals(listOf(readyJson), sentToWatch)
        assertTrue(sentToBridge.isEmpty())

        coordinator.onWatchControlMessage(ControlPlaneCodec.encode(ControlPlaneCodec.SessionStart(frameMs = 20)))
        assertEquals(2, sentToWatch.size)
        assertEquals(readyJson, sentToWatch.last())
        assertTrue(sentToBridge.isEmpty())

        val bargeInJson = ControlPlaneCodec.encode(ControlPlaneCodec.BargeIn(tsMs = 1234L))
        coordinator.onWatchControlMessage(bargeInJson)
        assertEquals(listOf(bargeInJson), sentToBridge)

        coordinator.onWatchChannelDisconnected()
        coordinator.onBridgeStateChanged(
            BridgeWebSocketClient.ConnectionState.Reconnecting(attempt = 1, nextDelayMs = 1000L, reason = "drop"),
        )
        coordinator.onWatchChannelConnected()
        assertEquals(2, sentToWatch.size)

        coordinator.onWatchChannelDisconnected()
        coordinator.onBridgeStateChanged(BridgeWebSocketClient.ConnectionState.Connected(null, resumed = true))
        coordinator.onWatchChannelConnected()
        assertEquals(2, sentToBridge.size)
        val probe = assertIs<ControlPlaneCodec.SessionStart>(ControlPlaneCodec.decode(sentToBridge.last()))
        assertEquals(20, probe.frameMs)
    }

    @Test
    fun relaySessionCoordinatorNotifiesConnectedWatchOnBridgeDisconnectStates() {
        val sentToWatch = mutableListOf<String>()
        val coordinator = RelaySessionCoordinator(
            defaultFrameMs = 20,
            sendToWatchControl = { sentToWatch += it },
            sendToBridgeControl = { true },
        )

        val readyJson = """{"type":"session.ready","session_id":"wb-live-1","utterance_id":5,"frame_ms":20}"""
        coordinator.onWatchChannelConnected()
        coordinator.onBridgeStateChanged(BridgeWebSocketClient.ConnectionState.Connected("wb-live-1", resumed = false))
        coordinator.onBridgeControlMessage(readyJson, ControlPlaneCodec.decode(readyJson))
        assertEquals(1, sentToWatch.size)

        coordinator.onBridgeStateChanged(
            BridgeWebSocketClient.ConnectionState.Reconnecting(attempt = 1, nextDelayMs = 1000L, reason = "network drop"),
        )
        val reconnectingMsg = assertIs<ControlPlaneCodec.BridgeState>(ControlPlaneCodec.decode(sentToWatch.last()))
        assertEquals("reconnecting", reconnectingMsg.state)
        assertEquals("network drop", reconnectingMsg.reason)

        coordinator.onBridgeStateChanged(
            BridgeWebSocketClient.ConnectionState.Failed(reason = "Auth rejected (HTTP 403)"),
        )
        val failedMsg = assertIs<ControlPlaneCodec.BridgeState>(ControlPlaneCodec.decode(sentToWatch.last()))
        assertEquals("failed", failedMsg.state)
        assertEquals("Auth rejected (HTTP 403)", failedMsg.reason)

        coordinator.onBridgeStateChanged(BridgeWebSocketClient.ConnectionState.Disconnected)
        val disconnectedMsg = assertIs<ControlPlaneCodec.BridgeState>(ControlPlaneCodec.decode(sentToWatch.last()))
        assertEquals("disconnected", disconnectedMsg.state)
        assertEquals(null, disconnectedMsg.reason)
        assertEquals(4, sentToWatch.size)
    }
}
