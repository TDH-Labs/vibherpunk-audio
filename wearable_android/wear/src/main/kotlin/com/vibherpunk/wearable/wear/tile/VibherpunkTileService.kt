package com.vibherpunk.wearable.wear.tile

import androidx.wear.protolayout.ActionBuilders
import androidx.wear.protolayout.ColorBuilders.argb
import androidx.wear.protolayout.DimensionBuilders.dp
import androidx.wear.protolayout.LayoutElementBuilders
import androidx.wear.protolayout.ModifiersBuilders
import androidx.wear.protolayout.ResourceBuilders
import androidx.wear.protolayout.TimelineBuilders
import androidx.wear.protolayout.material.Text
import androidx.wear.protolayout.material.Typography
import androidx.wear.protolayout.material.layouts.PrimaryLayout
import androidx.wear.tiles.RequestBuilders
import androidx.wear.tiles.TileBuilders
import androidx.wear.tiles.TileService
import com.google.common.util.concurrent.Futures
import com.google.common.util.concurrent.ListenableFuture
import com.vibherpunk.wearable.wear.MainActivity
import com.vibherpunk.wearable.wear.R

/**
 * Wear OS Tile shortcut launching Vibherpunk into an immediate voice session.
 */
class VibherpunkTileService : TileService() {
    override fun onTileRequest(requestParams: RequestBuilders.TileRequest): ListenableFuture<TileBuilders.Tile> {
        val launchAction = ActionBuilders.LaunchAction.Builder()
            .setAndroidActivity(
                ActionBuilders.AndroidActivity.Builder()
                    .setPackageName(packageName)
                    .setClassName(MainActivity::class.java.name)
                    .addKeyToExtraMapping(
                        MainActivity.EXTRA_AUTO_START,
                        ActionBuilders.booleanExtra(true),
                    )
                    .build(),
            )
            .build()

        val clickable = ModifiersBuilders.Clickable.Builder()
            .setId("launch_vibherpunk")
            .setOnClick(launchAction)
            .build()

        val avatarImage = LayoutElementBuilders.Image.Builder()
            .setResourceId(RES_AVATAR)
            .setWidth(dp(72f))
            .setHeight(dp(72f))
            .setModifiers(
                ModifiersBuilders.Modifiers.Builder()
                    .setClickable(clickable)
                    .build(),
            )
            .build()

        val label = Text.Builder(this, getString(R.string.tile_tap_to_talk))
            .setTypography(Typography.TYPOGRAPHY_TITLE3)
            .setColor(argb(0xFFFFD166.toInt()))
            .build()

        val layout = PrimaryLayout.Builder(requestParams.deviceConfiguration)
            .setContent(avatarImage)
            .setPrimaryLabelTextContent(label)
            .build()

        val timeline = TimelineBuilders.Timeline.Builder()
            .addTimelineEntry(
                TimelineBuilders.TimelineEntry.Builder()
                    .setLayout(LayoutElementBuilders.Layout.Builder().setRoot(layout).build())
                    .build(),
            )
            .build()

        val tile = TileBuilders.Tile.Builder()
            .setResourcesVersion(RESOURCES_VERSION)
            .setTileTimeline(timeline)
            .build()

        return Futures.immediateFuture(tile)
    }

    override fun onTileResourcesRequest(
        requestParams: RequestBuilders.ResourcesRequest,
    ): ListenableFuture<ResourceBuilders.Resources> {
        val resources = ResourceBuilders.Resources.Builder()
            .setVersion(RESOURCES_VERSION)
            .addIdToImageMapping(
                RES_AVATAR,
                ResourceBuilders.ImageResource.Builder()
                    .setAndroidResourceByResId(
                        ResourceBuilders.AndroidImageResourceByResId.Builder()
                            .setResourceId(R.drawable.vibherpunk_closed)
                            .build(),
                    )
                    .build(),
            )
            .build()
        return Futures.immediateFuture(resources)
    }

    companion object {
        // Bump whenever bundled Tile avatar artwork changes so Wear OS invalidates its Tile cache.
        private const val RESOURCES_VERSION = "2"
        private const val RES_AVATAR = "vibherpunk_avatar"
    }
}
