package com.vibherpunk.wearable.protocol

import java.io.ByteArrayInputStream
import java.io.EOFException
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ProtocolTests {
    @Test
    fun opusPacketRoundtripLittleEndian9ByteHeader() {
        val payload = byteArrayOf(0x11, 0x22, 0x33, 0x44, 0x55)
        val packed = OpusPacketCodec.pack(
            frameType = OpusPacketCodec.FRAME_TYPE_AUDIO_UP,
            utteranceId = 0x1234,
            seq = 0xABCD,
            tsMs = 0x89ABCDEF.toLong() and 0xFFFFFFFFL,
            opusPayload = payload,
        )
        assertEquals(OpusPacketCodec.HEADER_SIZE + payload.size, packed.size)
        // Verify exact little-endian byte layout matching Python struct.Struct("<BHHI")
        assertEquals(0x01.toByte(), packed[0])
        assertEquals(0x34.toByte(), packed[1])
        assertEquals(0x12.toByte(), packed[2])
        assertEquals(0xCD.toByte(), packed[3])
        assertEquals(0xAB.toByte(), packed[4])
        assertEquals(0xEF.toByte(), packed[5])
        assertEquals(0xCD.toByte(), packed[6])
        assertEquals(0xAB.toByte(), packed[7])
        assertEquals(0x89.toByte(), packed[8])

        val unpacked = OpusPacketCodec.unpack(packed)
        assertEquals(OpusPacketCodec.FRAME_TYPE_AUDIO_UP, unpacked.header.frameType)
        assertEquals(0x1234, unpacked.header.utteranceId)
        assertEquals(0xABCD, unpacked.header.seq)
        assertEquals(0x89ABCDEF.toLong() and 0xFFFFFFFFL, unpacked.header.tsMs)
        assertContentEquals(payload, unpacked.opusPayload)
    }

    @Test
    fun opusPacketRejectsShortHeader() {
        assertFailsWith<IllegalArgumentException> {
            OpusPacketCodec.unpack(byteArrayOf(1, 2, 3, 4))
        }
    }

    @Test
    fun negotiateFrameMsAccepts20_40_60AndFallsBackTo20() {
        assertEquals(20, OpusPacketCodec.negotiateFrameMs(20))
        assertEquals(40, OpusPacketCodec.negotiateFrameMs(40))
        assertEquals(60, OpusPacketCodec.negotiateFrameMs(60))
        assertEquals(20, OpusPacketCodec.negotiateFrameMs(15))
        assertEquals(20, OpusPacketCodec.negotiateFrameMs(null))
    }

    @Test
    fun controlPlaneRoundtripsSessionStartReadyAndTtsClear() {
        val startJson = ControlPlaneCodec.encode(
            ControlPlaneCodec.SessionStart(frameMs = 60, resumeSessionId = "wb-abc123"),
        )
        val decodedStart = ControlPlaneCodec.decode(startJson)
        assertIs<ControlPlaneCodec.SessionStart>(decodedStart)
        assertEquals(60, decodedStart.frameMs)
        assertEquals("wb-abc123", decodedStart.resumeSessionId)

        val readyRaw = """{"type":"session.ready","session_id":"wb-1","user_id":"default","device_id":"pixel-9","frame_ms":20,"sample_rate_in":16000,"sample_rate_out":24000,"utterance_id":3,"perf_bar":"local_balanced"}"""
        val ready = ControlPlaneCodec.decode(readyRaw)
        assertIs<ControlPlaneCodec.SessionReady>(ready)
        assertEquals("wb-1", ready.sessionId)
        assertEquals(3, ready.utteranceId)

        val clearRaw = """{"type":"tts.clear","utterance_id":7,"reason":"barge_in","ts_ms":999}"""
        val clear = ControlPlaneCodec.decode(clearRaw)
        assertIs<ControlPlaneCodec.TtsClear>(clear)
        assertEquals(7, clear.utteranceId)
        assertEquals("barge_in", clear.reason)

        val callRaw = """{"type":"call.approval_prompt","request_id":"req-1","is_external":true}"""
        val callMsg = ControlPlaneCodec.decode(callRaw)
        assertIs<ControlPlaneCodec.CallEvent>(callMsg)
        assertEquals("call.approval_prompt", callMsg.type)
    }

    @Test
    fun channelFrameCodecRoundtripAndStreamRead() {
        val f1 = ChannelFrameCodec.encode(ChannelFrameCodec.KIND_AUDIO_UP, byteArrayOf(1, 2, 3))
        val f2 = ChannelFrameCodec.encode(
            ChannelFrameCodec.KIND_CONTROL_JSON,
            """{"type":"ping"}""".encodeToByteArray(),
        )
        val decoded1 = ChannelFrameCodec.decode(f1)
        assertEquals(ChannelFrameCodec.KIND_AUDIO_UP, decoded1.kind)
        assertContentEquals(byteArrayOf(1, 2, 3), decoded1.payload)

        val stream = ByteArrayInputStream(f1 + f2)
        val r1 = ChannelFrameCodec.readNext(stream)
        val r2 = ChannelFrameCodec.readNext(stream)
        val r3 = ChannelFrameCodec.readNext(stream)
        assertEquals(decoded1, r1)
        assertEquals(ChannelFrameCodec.KIND_CONTROL_JSON, r2?.kind)
        assertNull(r3)

        val truncated = ByteArrayInputStream(f1.copyOfRange(0, 3))
        assertFailsWith<EOFException> {
            ChannelFrameCodec.readNext(truncated)
        }
    }

    @Test
    fun boundedDropOldestQueueDropsOldestOnOverflow() {
        val q = BoundedDropOldestQueue<Int>(capacity = 3)
        q.offer(1)
        q.offer(2)
        q.offer(3)
        val overflow = q.offer(4)
        assertEquals(1, overflow.dropped)
        assertEquals(3, overflow.currentSize)
        assertEquals(1L, q.droppedCount)
        assertEquals(listOf(2, 3, 4), q.drain())
        assertTrue(q.size == 0)
    }

    @Test
    fun pairingCodecParsesUriJsonAndSixDigitCode() {
        val uri = "vibherpunk://pair?url=wss%3A%2F%2Fbridge.example.ts.net%3A8449%2Fws&token=tok123&device_id=pixel-graphene"
        val parsedUri = PairingCodec.parse(uri)
        assertIs<PairingCodec.ParsedInput.Direct>(parsedUri)
        assertEquals("wss://bridge.example.ts.net:8449/ws", parsedUri.payload.wssUrl)
        assertEquals("tok123", parsedUri.payload.token)
        assertEquals("pixel-graphene", parsedUri.payload.deviceId)

        val parsedCode = PairingCodec.parse("482-910")
        assertIs<PairingCodec.ParsedInput.OneTimeCode>(parsedCode)
        assertEquals("482910", parsedCode.sixDigits)
    }
}
