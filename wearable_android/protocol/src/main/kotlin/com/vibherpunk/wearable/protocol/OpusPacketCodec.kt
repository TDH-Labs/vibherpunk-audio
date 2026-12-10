package com.vibherpunk.wearable.protocol

import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Binary 9-byte Opus packet framing matching wearable_bridge/protocol.py:
 * [1B type][2B utterance_id_le][2B seq_le][4B ts_ms_le][raw Opus]
 */
object OpusPacketCodec {
    const val HEADER_SIZE: Int = 9
    const val FRAME_TYPE_AUDIO_UP: Byte = 0x01
    const val FRAME_TYPE_AUDIO_DOWN: Byte = 0x02

    const val UPLINK_SAMPLE_RATE: Int = 16_000
    const val DOWNLINK_SAMPLE_RATE: Int = 24_000
    const val AUDIO_CHANNELS: Int = 1
    const val DEFAULT_FRAME_MS: Int = 20
    val SUPPORTED_FRAME_MS: Set<Int> = setOf(20, 40, 60)

    data class Header(
        val frameType: Byte,
        val utteranceId: Int,
        val seq: Int,
        val tsMs: Long,
    )

    data class Packet(
        val header: Header,
        val opusPayload: ByteArray,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is Packet) return false
            return header == other.header && opusPayload.contentEquals(other.opusPayload)
        }

        override fun hashCode(): Int {
            var result = header.hashCode()
            result = 31 * result + opusPayload.contentHashCode()
            return result
        }
    }

    fun negotiateFrameMs(requested: Int?): Int {
        return if (requested != null && requested in SUPPORTED_FRAME_MS) requested else DEFAULT_FRAME_MS
    }

    fun pack(
        frameType: Byte,
        utteranceId: Int,
        seq: Int,
        tsMs: Long,
        opusPayload: ByteArray,
    ): ByteArray {
        val out = ByteArray(HEADER_SIZE + opusPayload.size)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(frameType)
        buf.putShort((utteranceId and 0xFFFF).toShort())
        buf.putShort((seq and 0xFFFF).toShort())
        buf.putInt((tsMs and 0xFFFFFFFFL).toInt())
        System.arraycopy(opusPayload, 0, out, HEADER_SIZE, opusPayload.size)
        return out
    }

    fun unpack(data: ByteArray): Packet {
        require(data.size >= HEADER_SIZE) {
            "Audio packet too short: ${data.size} < $HEADER_SIZE"
        }
        val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
        val frameType = buf.get()
        val utteranceId = buf.short.toInt() and 0xFFFF
        val seq = buf.short.toInt() and 0xFFFF
        val tsMs = buf.int.toLong() and 0xFFFFFFFFL
        val payload = data.copyOfRange(HEADER_SIZE, data.size)
        return Packet(
            header = Header(
                frameType = frameType,
                utteranceId = utteranceId,
                seq = seq,
                tsMs = tsMs,
            ),
            opusPayload = payload,
        )
    }
}
