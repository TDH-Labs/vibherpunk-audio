package com.vibherpunk.wearable.opus

import java.io.Closeable

/**
 * Dual-ABI (armeabi-v7a + arm64-v8a) NDK libopus JNI wrapper for VOIP 20 ms and 60 ms frames.
 */
object OpusCodec {
    @Volatile
    private var nativeLoaded = false

    fun ensureLoaded() {
        if (nativeLoaded) return
        synchronized(this) {
            if (!nativeLoaded) {
                val explicitPath = System.getProperty("vibherpunk.opus.nativeLibPath")
                if (!explicitPath.isNullOrBlank()) {
                    System.load(explicitPath)
                } else {
                    System.loadLibrary("vibherpunk_opus")
                }
                nativeLoaded = true
            }
        }
    }

    val SUPPORTED_SAMPLE_RATES = setOf(8_000, 12_000, 16_000, 24_000, 48_000)
    val SUPPORTED_FRAME_MS = setOf(20, 40, 60)

    fun samplesPerFrame(sampleRate: Int, frameMs: Int): Int {
        require(sampleRate in SUPPORTED_SAMPLE_RATES) { "Unsupported sampleRate: $sampleRate" }
        require(frameMs in SUPPORTED_FRAME_MS) { "Unsupported frameMs: $frameMs" }
        return (sampleRate * frameMs) / 1000
    }

    class Encoder(
        val sampleRate: Int = 16_000,
        val channels: Int = 1,
        val frameMs: Int = 20,
        val bitrate: Int = 24_000,
    ) : Closeable {
        val frameSizeSamples: Int = samplesPerFrame(sampleRate, frameMs)
        private var handle: Long = 0L

        init {
            ensureLoaded()
            handle = nativeCreateEncoder(sampleRate, channels, bitrate)
            check(handle != 0L) { "Failed to create libopus encoder ($sampleRate Hz, ch=$channels)" }
        }

        fun encode(pcm16: ShortArray): ByteArray {
            check(handle != 0L) { "Opus Encoder is closed" }
            require(pcm16.size == frameSizeSamples * channels) {
                "Expected ${frameSizeSamples * channels} PCM samples for ${frameMs}ms @ $sampleRate Hz, got ${pcm16.size}"
            }
            return nativeEncode(handle, pcm16, frameSizeSamples)
                ?: error("libopus encode failed")
        }

        fun reset() {
            if (handle != 0L) {
                nativeResetEncoder(handle)
            }
        }

        override fun close() {
            if (handle != 0L) {
                nativeDestroyEncoder(handle)
                handle = 0L
            }
        }
    }

    class Decoder(
        val sampleRate: Int = 24_000,
        val channels: Int = 1,
    ) : Closeable {
        private var handle: Long = 0L

        init {
            ensureLoaded()
            handle = nativeCreateDecoder(sampleRate, channels)
            check(handle != 0L) { "Failed to create libopus decoder ($sampleRate Hz, ch=$channels)" }
        }

        fun decode(opusPacket: ByteArray, maxFrameMs: Int = 60): ShortArray {
            check(handle != 0L) { "Opus Decoder is closed" }
            val maxSamples = (sampleRate * maxFrameMs) / 1000
            return nativeDecode(handle, opusPacket, maxSamples, channels)
                ?: error("libopus decode failed")
        }

        fun decodePlc(frameMs: Int = 20): ShortArray {
            check(handle != 0L) { "Opus Decoder is closed" }
            val samples = samplesPerFrame(sampleRate, frameMs)
            return nativeDecode(handle, null, samples, channels)
                ?: error("libopus PLC decode failed")
        }

        fun reset() {
            if (handle != 0L) {
                nativeResetDecoder(handle)
            }
        }

        override fun close() {
            if (handle != 0L) {
                nativeDestroyDecoder(handle)
                handle = 0L
            }
        }
    }

    @JvmStatic
    private external fun nativeCreateEncoder(sampleRate: Int, channels: Int, bitrate: Int): Long

    @JvmStatic
    private external fun nativeDestroyEncoder(handle: Long)

    @JvmStatic
    private external fun nativeResetEncoder(handle: Long)

    @JvmStatic
    private external fun nativeEncode(handle: Long, pcm: ShortArray, frameSizeSamples: Int): ByteArray?

    @JvmStatic
    private external fun nativeCreateDecoder(sampleRate: Int, channels: Int): Long

    @JvmStatic
    private external fun nativeDestroyDecoder(handle: Long)

    @JvmStatic
    private external fun nativeResetDecoder(handle: Long)

    @JvmStatic
    private external fun nativeDecode(
        handle: Long,
        opusPacket: ByteArray?,
        maxFrameSamples: Int,
        channels: Int,
    ): ShortArray?
}
