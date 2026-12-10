package com.vibherpunk.wearable.wear.audio

import com.vibherpunk.wearable.wear.audio.PlaybackLipSyncEngine.MouthFrame
import kotlin.math.pow
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class PlaybackLipSyncEngineTest {
    private fun pcmAtDbfs(dbfs: Float, samples: Int = 480): ShortArray {
        val amp = (32767.0 * 10.0.pow(dbfs / 20.0)).toInt().coerceIn(0, 32767).toShort()
        return ShortArray(samples) { amp }
    }

    @Test
    fun hysteresisOpensAtMinus42AndClosesBelowMinus46() {
        val engine = PlaybackLipSyncEngine()
        engine.enqueueDecodedPcm(pcmAtDbfs(-44f), startSample = 0L, utteranceId = 1)
        val initial = engine.sampleAtPlaybackHead(playbackHeadSample = 100L, dtMs = 20f)
        assertFalse(initial.gateOpen)
        assertEquals(MouthFrame.CLOSED, initial.frame)

        engine.enqueueDecodedPcm(pcmAtDbfs(-40f), startSample = 480L, utteranceId = 1)
        val opened = engine.sampleAtPlaybackHead(playbackHeadSample = 600L, dtMs = 20f)
        assertTrue(opened.gateOpen)

        engine.enqueueDecodedPcm(pcmAtDbfs(-44f), startSample = 960L, utteranceId = 1)
        val held = engine.sampleAtPlaybackHead(playbackHeadSample = 1100L, dtMs = 20f)
        assertTrue(held.gateOpen)

        engine.enqueueDecodedPcm(pcmAtDbfs(-50f), startSample = 1440L, utteranceId = 1)
        val closed = engine.sampleAtPlaybackHead(playbackHeadSample = 1500L, dtMs = 20f)
        assertFalse(closed.gateOpen)
    }

    @Test
    fun loudnessSweepAdvancesMonotonicallyAcrossAllFourMouthFrames() {
        val engine = PlaybackLipSyncEngine()
        var offset = 0L

        fun feedLevel(dbfs: Float, ticks: Int): PlaybackLipSyncEngine.LipSyncOutput {
            var out = engine.sampleAtPlaybackHead(playbackHeadSample = offset, dtMs = 40f)
            repeat(ticks) {
                engine.enqueueDecodedPcm(pcmAtDbfs(dbfs), startSample = offset, utteranceId = 1)
                out = engine.sampleAtPlaybackHead(playbackHeadSample = offset + 100L, dtMs = 40f)
                offset += 480L
            }
            return out
        }

        val silent = feedLevel(-60f, ticks = 2)
        assertEquals(MouthFrame.CLOSED, silent.frame)

        // -35 dBFS stays normalized against the -22 dBFS AGC floor rather than jumping to full open.
        val quiet = feedLevel(-35f, ticks = 8)
        assertEquals(PlaybackLipSyncEngine.AGC_FLOOR_DBFS, quiet.rollingPeakDbfs, 0.01f)
        assertEquals(MouthFrame.MID, quiet.frame)

        val medium = feedLevel(-26f, ticks = 8)
        assertEquals(MouthFrame.WIDE, medium.frame)

        val loud = feedLevel(-10f, ticks = 8)
        assertEquals(MouthFrame.OPEN, loud.frame)
        assertTrue(loud.openness >= PlaybackLipSyncEngine.FULL_OPEN_THRESHOLD)

        val settled = feedLevel(-70f, ticks = 12)
        assertFalse(settled.gateOpen)
        assertEquals(MouthFrame.CLOSED, settled.frame)
    }

    @Test
    fun flushClearsRingBufferAndRejectsStaleUtteranceIds() {
        val engine = PlaybackLipSyncEngine()
        engine.enqueueDecodedPcm(pcmAtDbfs(-12f), startSample = 0L, utteranceId = 3)
        val active = engine.sampleAtPlaybackHead(playbackHeadSample = 100L, dtMs = 45f)
        assertTrue(active.openness > 0.3f)

        engine.flush(nextMinUtteranceId = 4)
        assertEquals(0, engine.bufferedCount())
        assertEquals(4, engine.activeUtteranceId)

        engine.enqueueDecodedPcm(pcmAtDbfs(-10f), startSample = 0L, utteranceId = 3)
        assertEquals(0, engine.bufferedCount())

        val afterFlush = engine.sampleAtPlaybackHead(playbackHeadSample = 100L, dtMs = 20f)
        assertFalse(afterFlush.gateOpen)
        assertEquals(0f, afterFlush.openness)
        assertEquals(MouthFrame.CLOSED, afterFlush.frame)
    }

    @Test
    fun resetForSessionLowersActiveUtteranceIdAndAllowsRestartedUtterances() {
        val engine = PlaybackLipSyncEngine()
        engine.enqueueDecodedPcm(pcmAtDbfs(-12f), startSample = 0L, utteranceId = 5)
        assertEquals(5, engine.activeUtteranceId)
        assertEquals(1, engine.bufferedCount())

        // Reconnected bridge session resets utterance_id back to 1.
        engine.resetForSession(utteranceId = 1)
        assertEquals(1, engine.activeUtteranceId)
        assertEquals(0, engine.bufferedCount())

        // Stale utterance 0 is still rejected, while restarted utterance 1 is accepted.
        engine.enqueueDecodedPcm(pcmAtDbfs(-12f), startSample = 0L, utteranceId = 0)
        assertEquals(0, engine.bufferedCount())

        engine.enqueueDecodedPcm(pcmAtDbfs(-12f), startSample = 0L, utteranceId = 1)
        assertEquals(1, engine.bufferedCount())
    }
}
