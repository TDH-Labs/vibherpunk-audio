package com.vibherpunk.wearable.protocol

import java.io.EOFException
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Wear OS ChannelClient stream framing: [4B len][1B kind][payload]
 * where `len` is the big-endian uint32 byte length of `payload`.
 */
object ChannelFrameCodec {
    const val HEADER_SIZE: Int = 5
    const val MAX_PAYLOAD_BYTES: Int = 64 * 1024

    const val KIND_AUDIO_UP: Byte = 0x01
    const val KIND_AUDIO_DOWN: Byte = 0x02
    const val KIND_CONTROL_JSON: Byte = 0x03

    data class ChannelFrame(
        val kind: Byte,
        val payload: ByteArray,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is ChannelFrame) return false
            return kind == other.kind && payload.contentEquals(other.payload)
        }

        override fun hashCode(): Int {
            var result = kind.toInt()
            result = 31 * result + payload.contentHashCode()
            return result
        }
    }

    fun encode(kind: Byte, payload: ByteArray): ByteArray {
        require(payload.size <= MAX_PAYLOAD_BYTES) {
            "Channel frame payload exceeds max: ${payload.size} > $MAX_PAYLOAD_BYTES"
        }
        val out = ByteArray(HEADER_SIZE + payload.size)
        val buf = ByteBuffer.wrap(out).order(ByteOrder.BIG_ENDIAN)
        buf.putInt(payload.size)
        buf.put(kind)
        System.arraycopy(payload, 0, out, HEADER_SIZE, payload.size)
        return out
    }

    fun decode(bytes: ByteArray): ChannelFrame {
        require(bytes.size >= HEADER_SIZE) {
            "Channel frame too short: ${bytes.size} < $HEADER_SIZE"
        }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN)
        val len = buf.int
        val kind = buf.get()
        require(len in 0..MAX_PAYLOAD_BYTES) {
            "Invalid channel frame length: $len"
        }
        require(bytes.size == HEADER_SIZE + len) {
            "Channel frame size mismatch: expected ${HEADER_SIZE + len}, got ${bytes.size}"
        }
        return ChannelFrame(kind = kind, payload = bytes.copyOfRange(HEADER_SIZE, bytes.size))
    }

    /**
     * Reads one framed message from a blocking InputStream. Returns null on clean EOF at frame boundary.
     */
    fun readNext(input: InputStream): ChannelFrame? {
        val header = ByteArray(HEADER_SIZE)
        var read = 0
        while (read < HEADER_SIZE) {
            val n = input.read(header, read, HEADER_SIZE - read)
            if (n < 0) {
                if (read == 0) return null
                throw EOFException("Truncated channel frame header ($read/$HEADER_SIZE bytes)")
            }
            read += n
        }
        val buf = ByteBuffer.wrap(header).order(ByteOrder.BIG_ENDIAN)
        val len = buf.int
        val kind = buf.get()
        require(len in 0..MAX_PAYLOAD_BYTES) {
            "Invalid channel frame length: $len"
        }
        val payload = ByteArray(len)
        var payloadRead = 0
        while (payloadRead < len) {
            val n = input.read(payload, payloadRead, len - payloadRead)
            if (n < 0) {
                throw EOFException("Truncated channel frame payload ($payloadRead/$len bytes)")
            }
            payloadRead += n
        }
        return ChannelFrame(kind = kind, payload = payload)
    }
}
