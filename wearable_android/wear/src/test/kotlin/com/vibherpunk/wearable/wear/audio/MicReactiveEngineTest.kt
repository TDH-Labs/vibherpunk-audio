package com.vibherpunk.wearable.wear.audio

import kotlin.math.pow
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class MicReactiveEngineTest {
    private fun pcmAtDbfs(dbfs: Float, samples: Int = 320): ShortArray {
        val amp = (32767.0 * 10.0.pow(dbfs / 20.0)).toInt().coerceIn(0, 32767).toShort()
        return ShortArray(samples) { amp }
    }

    @Test
    fun triggersEarPerkAndHaloImmediatelyAndHoldsFor150Ms() {
        val engine = MicReactiveEngine()
        // Single 20 ms speech frame at -30 dBFS triggers immediately (< 30 ms)
        val hit = engine.processMicFrame(
            pcm16k = pcmAtDbfs(-30f),
            dtMs = 20f,
            isSpeaking = false,
            continuousBargeInEnabled = true,
        )
        assertTrue(hit.earPerk)
        assertTrue(hit.haloIntensity > 0.2f)

        // Silence for 100 ms -> still held (150 ms hold)
        var held = hit
        repeat(5) {
            held = engine.processMicFrame(
                pcm16k = pcmAtDbfs(-70f),
                dtMs = 20f,
                isSpeaking = false,
                continuousBargeInEnabled = true,
            )
        }
        assertTrue(held.earPerk)

        // Additional 60 ms silence -> hold expires
        var expired = held
        repeat(3) {
            expired = engine.processMicFrame(
                pcm16k = pcmAtDbfs(-70f),
                dtMs = 20f,
                isSpeaking = false,
                continuousBargeInEnabled = true,
            )
        }
        assertFalse(expired.earPerk)
        assertTrue(expired.haloIntensity == 0f)
    }

    @Test
    fun suppressesEarPerkWhileSpeakingAndTriggersVoiceBargeInOnlyInContinuousMode() {
        val engine = MicReactiveEngine()
        // While speaking in half-duplex mode, loud mic never perks ears or triggers voice barge-in
        repeat(6) {
            val halfDuplex = engine.processMicFrame(
                pcm16k = pcmAtDbfs(-20f),
                dtMs = 20f,
                isSpeaking = true,
                continuousBargeInEnabled = false,
            )
            assertFalse(halfDuplex.earPerk)
            assertTrue(halfDuplex.haloIntensity == 0f)
            assertFalse(halfDuplex.voiceBargeInTriggered)
        }

        // In continuous_barge_in mode, >= 80 ms sustained speech triggers barge-in while earPerk stays false
        var triggered = false
        repeat(5) {
            val res = engine.processMicFrame(
                pcm16k = pcmAtDbfs(-20f),
                dtMs = 20f,
                isSpeaking = true,
                continuousBargeInEnabled = true,
            )
            assertFalse(res.earPerk)
            if (res.voiceBargeInTriggered) triggered = true
        }
        assertTrue(triggered)
    }
}
