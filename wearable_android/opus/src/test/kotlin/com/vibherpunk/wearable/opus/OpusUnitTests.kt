package com.vibherpunk.wearable.opus

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class OpusUnitTests {
    @Test
    fun samplesPerFrameMatches20And60MsAt16kAnd24k() {
        assertEquals(320, OpusCodec.samplesPerFrame(16_000, 20))
        assertEquals(960, OpusCodec.samplesPerFrame(16_000, 60))
        assertEquals(480, OpusCodec.samplesPerFrame(24_000, 20))
        assertEquals(1440, OpusCodec.samplesPerFrame(24_000, 60))
    }

    @Test
    fun rejectsUnsupportedSampleRateOrFrameDuration() {
        assertFailsWith<IllegalArgumentException> {
            OpusCodec.samplesPerFrame(44_100, 20)
        }
        assertFailsWith<IllegalArgumentException> {
            OpusCodec.samplesPerFrame(16_000, 15)
        }
    }
}
