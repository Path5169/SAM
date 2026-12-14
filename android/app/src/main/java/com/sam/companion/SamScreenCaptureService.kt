package com.sam.companion

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.IBinder
import android.util.Base64
import androidx.core.app.NotificationCompat
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.ByteArrayOutputStream

enum class ScreenCaptureState { INACTIVE, ACTIVE, PAUSED }

/**
 * Explicit user-initiated MediaProjection screen-awareness service.
 *
 * - Requires explicit MediaProjection consent from the user.
 * - Shows a persistent foreground notification with Pause / Stop controls.
 * - Never records hidden video or bypasses FLAG_SECURE apps.
 */
class SamScreenCaptureService : Service() {

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    override fun onCreate() {
        super.onCreate()
        createChannel()
        instance = this
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopProjection()
                stopSelf()
                return START_NOT_STICKY
            }
            ACTION_PAUSE -> {
                _captureState.value = ScreenCaptureState.PAUSED
                updateNotification("Screen awareness paused")
                return START_NOT_STICKY
            }
            ACTION_RESUME -> {
                if (projection != null) {
                    _captureState.value = ScreenCaptureState.ACTIVE
                    updateNotification("Screen awareness active")
                }
                return START_NOT_STICKY
            }
        }

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        val data = intent?.getParcelableExtra<Intent>(EXTRA_DATA)
        if (resultCode != Activity.RESULT_OK || data == null) {
            stopSelf()
            return START_NOT_STICKY
        }

        startForeground(NOTIFICATION_ID, buildNotification("Screen awareness active"))
        val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        projection = mgr.getMediaProjection(resultCode, data)?.apply {
            registerCallback(object : MediaProjection.Callback() {
                override fun onStop() {
                    stopProjection()
                    stopSelf()
                }
            }, null)
        }

        val metrics = resources.displayMetrics
        val width = (metrics.widthPixels / 2).coerceAtLeast(360)
        val height = (metrics.heightPixels / 2).coerceAtLeast(640)
        imageReader = ImageReader.newInstance(width, height, PixelFormat.RGBA_8888, 2)
        virtualDisplay = projection?.createVirtualDisplay(
            "SAM-Screen-Awareness",
            width,
            height,
            metrics.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader?.surface,
            null,
            null,
        )
        _captureState.value = ScreenCaptureState.ACTIVE
        return START_NOT_STICKY
    }

    override fun onDestroy() {
        stopProjection()
        instance = null
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun stopProjection() {
        _captureState.value = ScreenCaptureState.INACTIVE
        virtualDisplay?.release()
        virtualDisplay = null
        imageReader?.close()
        imageReader = null
        projection?.stop()
        projection = null
    }

    fun captureCurrentFrameBase64(): String? {
        if (_captureState.value != ScreenCaptureState.ACTIVE) return null
        val reader = imageReader ?: return null
        val image = reader.acquireLatestImage() ?: return null
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val bitmap = Bitmap.createBitmap(
                image.width + rowPadding / pixelStride,
                image.height,
                Bitmap.Config.ARGB_8888,
            )
            bitmap.copyPixelsFromBuffer(buffer)
            val cropped = Bitmap.createBitmap(bitmap, 0, 0, image.width, image.height)
            val out = ByteArrayOutputStream()
            cropped.compress(Bitmap.CompressFormat.JPEG, 75, out)
            bitmap.recycle()
            cropped.recycle()
            Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
        } catch (_: Exception) {
            null
        } finally {
            image.close()
        }
    }

    private fun createChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val ch = NotificationChannel(CHANNEL_ID, "SAM Screen Awareness", NotificationManager.IMPORTANCE_LOW)
        nm.createNotificationChannel(ch)
    }

    private fun updateNotification(text: String) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification(text))
    }

    private fun buildNotification(text: String): Notification {
        val stopIntent = PendingIntent.getService(
            this, 1, Intent(this, SamScreenCaptureService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE,
        )
        val pauseIntent = PendingIntent.getService(
            this, 2,
            Intent(this, SamScreenCaptureService::class.java).setAction(
                if (_captureState.value == ScreenCaptureState.PAUSED) ACTION_RESUME else ACTION_PAUSE
            ),
            PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("SAM Screen Awareness")
            .setContentText(text)
            .setOngoing(true)
            .addAction(0, if (_captureState.value == ScreenCaptureState.PAUSED) "Resume" else "Pause", pauseIntent)
            .addAction(0, "Stop", stopIntent)
            .build()
    }

    companion object {
        private const val CHANNEL_ID = "sam_screen_capture"
        private const val NOTIFICATION_ID = 1002
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "data"
        const val ACTION_STOP = "com.sam.companion.SCREEN_STOP"
        const val ACTION_PAUSE = "com.sam.companion.SCREEN_PAUSE"
        const val ACTION_RESUME = "com.sam.companion.SCREEN_RESUME"

        private val _captureState = MutableStateFlow(ScreenCaptureState.INACTIVE)
        val captureState: StateFlow<ScreenCaptureState> = _captureState.asStateFlow()

        @Volatile
        private var instance: SamScreenCaptureService? = null

        fun captureSnapshotBase64(): String? = instance?.captureCurrentFrameBase64()

        fun stop(context: Context) {
            context.startService(Intent(context, SamScreenCaptureService::class.java).setAction(ACTION_STOP))
        }
    }
}
