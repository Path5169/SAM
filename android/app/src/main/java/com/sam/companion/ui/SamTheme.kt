package com.sam.companion.ui

import androidx.compose.animation.core.*
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * SAM OS visual tokens, mirrored from SAM Desktop (frontend/src/styles.css):
 * Obsidian void (#0B0C10), subtle atmospheric glow, 1dp hairlines,
 * Ice Cyan (#7DD3FC) + Neural Violet (#A78BFA) accents, and monospace telemetry.
 */
object SamColors {
    val Bg = Color(0xFF0B0C10)
    val Surface = Color(0xFF111319)
    val Surface2 = Color(0xFF171A22)
    val SurfaceGlass = Color(0xD112151D)
    val TerminalBg = Color(0xFF080A0E)
    val Hairline = Color(0x14FFFFFF)
    val HairlineStrong = Color(0x26FFFFFF)
    val Text = Color(0xFFF1F5F9)
    val Subtle = Color(0xFF8B95A5)
    val Ice = Color(0xFF7DD3FC)
    val IceDim = Color(0x227DD3FC)
    val Violet = Color(0xFFA78BFA)
    val VioletDim = Color(0x22A78BFA)
    val Ok = Color(0xFF34D399)
    val OkDim = Color(0x2234D399)
    val Warn = Color(0xFFFBBF24)
    val WarnDim = Color(0x22FBBF24)
    val Err = Color(0xFFF87171)
    val ErrDim = Color(0x22F87171)
}

private val SamColorScheme = darkColorScheme(
    primary = SamColors.Ice,
    onPrimary = SamColors.Bg,
    secondary = SamColors.Violet,
    onSecondary = SamColors.Bg,
    background = SamColors.Bg,
    onBackground = SamColors.Text,
    surface = SamColors.Surface,
    onSurface = SamColors.Text,
    surfaceVariant = SamColors.Surface2,
    onSurfaceVariant = SamColors.Subtle,
    outline = SamColors.HairlineStrong,
    error = SamColors.Err,
)

@Composable
fun SamTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = SamColorScheme,
        content = content,
    )
}

@Composable
fun SamBackdrop(
    modifier: Modifier = Modifier,
    content: @Composable BoxScope.() -> Unit,
) {
    Box(
        modifier = modifier
            .fillMaxSize()
            .background(SamColors.Bg)
            .background(
                Brush.radialGradient(
                    colors = listOf(Color(0x147DD3FC), Color.Transparent),
                    center = Offset(220f, 180f),
                    radius = 900f,
                ),
            )
            .background(
                Brush.radialGradient(
                    colors = listOf(Color(0x12A78BFA), Color.Transparent),
                    center = Offset(900f, 1600f),
                    radius = 1000f,
                ),
            ),
        content = content,
    )
}

@Composable
fun SamGlassCard(
    modifier: Modifier = Modifier,
    borderColor: Color = SamColors.Hairline,
    containerColor: Color = SamColors.SurfaceGlass,
    content: @Composable ColumnScope.() -> Unit,
) {
    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        color = containerColor,
        border = BorderStroke(1.dp, borderColor),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            content = content,
        )
    }
}

@Composable
fun SamPillBadge(
    text: String,
    color: Color = SamColors.Ice,
    bgColor: Color = SamColors.IceDim,
    modifier: Modifier = Modifier,
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(999.dp),
        color = bgColor,
        border = BorderStroke(1.dp, color.copy(alpha = 0.35f)),
    ) {
        Text(
            text = text,
            color = color,
            fontSize = 11.sp,
            fontFamily = FontFamily.Monospace,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
        )
    }
}

@Composable
fun SamStatusDot(color: Color, size: Dp = 8.dp) {
    Box(
        modifier = Modifier
            .size(size)
            .clip(CircleShape)
            .background(color),
    )
}

/**
 * Animated orbital Neural Core inspired by SAM Desktop's SpatialNeuralCore.
 */
@Composable
fun SamNeuralCoreOrb(
    connected: Boolean,
    modifier: Modifier = Modifier,
    size: Dp = 88.dp,
) {
    val transition = rememberInfiniteTransition(label = "neural_orb")
    val pulse by transition.animateFloat(
        initialValue = 0.78f,
        targetValue = 1.0f,
        animationSpec = infiniteRepeatable(
            animation = tween(2200, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "pulse",
    )
    val rotation by transition.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(
            animation = tween(9000, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "orbit",
    )

    val coreColor = if (connected) SamColors.Ice else SamColors.Warn
    val ringColor = if (connected) SamColors.Violet else SamColors.Err

    Box(modifier = modifier.size(size), contentAlignment = Alignment.Center) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val c = Offset(this.size.width / 2f, this.size.height / 2f)
            val maxR = this.size.minDimension / 2f

            // Outer ambient halo
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(coreColor.copy(alpha = 0.25f * pulse), Color.Transparent),
                    center = c,
                    radius = maxR,
                ),
                radius = maxR,
                center = c,
            )

            // Orbital rings
            drawCircle(
                color = coreColor.copy(alpha = 0.32f),
                radius = maxR * 0.78f,
                center = c,
                style = Stroke(width = 1.5f),
            )
            drawArc(
                color = ringColor.copy(alpha = 0.65f),
                startAngle = rotation,
                sweepAngle = 110f,
                useCenter = false,
                style = Stroke(width = 2.5f),
            )
            drawArc(
                color = coreColor.copy(alpha = 0.8f),
                startAngle = -rotation * 1.3f,
                sweepAngle = 70f,
                useCenter = false,
                style = Stroke(width = 2f),
            )

            // Inner core
            drawCircle(
                color = coreColor.copy(alpha = 0.9f),
                radius = maxR * 0.22f * pulse,
                center = c,
            )
        }
    }
}
