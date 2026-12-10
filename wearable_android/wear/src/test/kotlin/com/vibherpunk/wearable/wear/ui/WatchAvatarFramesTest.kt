package com.vibherpunk.wearable.wear.ui

import com.vibherpunk.wearable.wear.R
import com.vibherpunk.wearable.wear.audio.PlaybackLipSyncEngine.MouthFrame
import com.vibherpunk.wearable.wear.state.AvatarVisualState
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class WatchAvatarFramesTest {
    @Test
    fun resolvesDistinctFullPortraitDrawableForEveryVisualState() {
        val idleRes = WatchAvatarFrames.resolveDrawableRes(
            AvatarVisualState(mouthFrame = MouthFrame.CLOSED, earPerk = false, isSpeaking = false),
            isAmbient = false,
        )
        assertEquals(R.drawable.vibherpunk_closed, idleRes)

        val earPerkRes = WatchAvatarFrames.resolveDrawableRes(
            AvatarVisualState(mouthFrame = MouthFrame.CLOSED, earPerk = true, isSpeaking = false),
            isAmbient = false,
        )
        assertEquals(R.drawable.vibherpunk_ear_perk, earPerkRes)

        val speakingMap = mapOf(
            MouthFrame.CLOSED to R.drawable.vibherpunk_closed,
            MouthFrame.MID to R.drawable.vibherpunk_mid,
            MouthFrame.WIDE to R.drawable.vibherpunk_wide,
            MouthFrame.OPEN to R.drawable.vibherpunk_open,
        )
        for ((frame, expectedRes) in speakingMap) {
            val resolved = WatchAvatarFrames.resolveDrawableRes(
                AvatarVisualState(mouthFrame = frame, earPerk = true, isSpeaking = true),
                isAmbient = false,
            )
            assertEquals(expectedRes, resolved)
        }

        val ambientRes = WatchAvatarFrames.resolveDrawableRes(
            AvatarVisualState(mouthFrame = MouthFrame.OPEN, earPerk = true, isSpeaking = true),
            isAmbient = true,
        )
        assertEquals(R.drawable.vibherpunk_ambient, ambientRes)

        val preloaded = WatchAvatarFrames.ALL_DRAWABLE_RES_IDS.toSet()
        assertEquals(6, preloaded.size)
        for (resId in speakingMap.values + listOf(earPerkRes, ambientRes)) {
            assertTrue(resId in preloaded)
        }
    }

    @Test
    fun bundledFullImageSwapDrawablesExistWithExpectedDimensionsAndDistinctPixels() {
        val drawableDir = File("src/main/res/drawable-nodpi")
        assertTrue(drawableDir.isDirectory, "Missing drawable-nodpi directory at ${drawableDir.absolutePath}")

        assertFalse(File(drawableDir, "vibherpunk_round.png").exists())

        val activeFiles = listOf(
            "vibherpunk_closed.png",
            "vibherpunk_mid.png",
            "vibherpunk_wide.png",
            "vibherpunk_open.png",
            "vibherpunk_ear_perk.png",
        )
        val hashes = mutableSetOf<String>()
        for (name in activeFiles) {
            val file = File(drawableDir, name)
            assertTrue(file.isFile, "Missing active watch drawable: $name")
            val bytes = file.readBytes()
            val (width, height) = readPngDimensions(bytes)
            assertEquals(240, width, "$name width")
            assertEquals(240, height, "$name height")
            assertEquals(6, readPngColorType(bytes), "$name must be RGBA so the watch background shows through")
            hashes += sha256(bytes)
        }
        assertEquals(activeFiles.size, hashes.size, "All 5 active watch portrait frames must be distinct")

        val ambientFile = File(drawableDir, "vibherpunk_ambient.png")
        assertTrue(ambientFile.isFile, "Missing ambient drawable")
        val ambientBytes = ambientFile.readBytes()
        val (ambW, ambH) = readPngDimensions(ambientBytes)
        assertEquals(128, ambW)
        assertEquals(128, ambH)
        assertEquals(6, readPngColorType(ambientBytes), "vibherpunk_ambient.png must be RGBA")
    }

    private fun readPngColorType(bytes: ByteArray): Int {
        assertTrue(bytes.size >= 26, "PNG shorter than IHDR color type")
        return bytes[25].toInt() and 0xFF
    }

    private fun readPngDimensions(bytes: ByteArray): Pair<Int, Int> {
        assertTrue(bytes.size >= 24, "PNG shorter than IHDR header")
        val pngMagic = byteArrayOf(
            0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A,
        )
        for (i in pngMagic.indices) {
            assertEquals(pngMagic[i], bytes[i], "Invalid PNG signature byte $i")
        }
        assertEquals('I'.code.toByte(), bytes[12])
        assertEquals('H'.code.toByte(), bytes[13])
        assertEquals('D'.code.toByte(), bytes[14])
        assertEquals('R'.code.toByte(), bytes[15])
        val buf = ByteBuffer.wrap(bytes, 16, 8).order(ByteOrder.BIG_ENDIAN)
        return buf.int to buf.int
    }

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256")
            .digest(bytes)
            .joinToString("") { "%02x".format(it) }
}
