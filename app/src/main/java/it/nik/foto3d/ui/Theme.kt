package it.nik.foto3d.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/*
 * Stile «officina»: arancio filamento su fondi caldi e neutri (chiaro) o grafite (scuro), angoli morbidi,
 * titoli decisi. Colori fissi (niente colori del telefono): l'app ha sempre la stessa faccia.
 */
val Orange = Color(0xFFE8621F)
val OrangeDark = Color(0xFFFF8A3D)
val Teal = Color(0xFF1E7A72)
val TealDark = Color(0xFF5CC6BA)

private val Light = lightColorScheme(
    primary = Orange, onPrimary = Color.White,
    primaryContainer = Color(0xFFFFE3D3), onPrimaryContainer = Color(0xFF4A1A00),
    secondary = Teal, onSecondary = Color.White,
    secondaryContainer = Color(0xFFD3F0EC), onSecondaryContainer = Color(0xFF00302B),
    tertiary = Color(0xFF9A6B00), onTertiary = Color.White,
    background = Color(0xFFF7F4F0), onBackground = Color(0xFF1D1B19),
    surface = Color(0xFFF7F4F0), onSurface = Color(0xFF1D1B19),
    surfaceVariant = Color(0xFFEDE7E0), onSurfaceVariant = Color(0xFF5E5750),
    surfaceContainerLowest = Color.White, surfaceContainerLow = Color(0xFFFCFAF8),
    surfaceContainer = Color(0xFFFFFFFF), surfaceContainerHigh = Color(0xFFFFFFFF),
    surfaceContainerHighest = Color(0xFFFFFFFF),
    outline = Color(0xFFD8D0C7), outlineVariant = Color(0xFFE9E2DA),
    error = Color(0xFFC62828),
)

private val Dark = darkColorScheme(
    primary = OrangeDark, onPrimary = Color(0xFF2A0F00),
    primaryContainer = Color(0xFF5A2508), onPrimaryContainer = Color(0xFFFFDCC8),
    secondary = TealDark, onSecondary = Color(0xFF00201C),
    secondaryContainer = Color(0xFF0F3D38), onSecondaryContainer = Color(0xFFB8EDE5),
    tertiary = Color(0xFFF2C14E), onTertiary = Color(0xFF2B1D00),
    background = Color(0xFF121416), onBackground = Color(0xFFE8E6E3),
    surface = Color(0xFF121416), onSurface = Color(0xFFE8E6E3),
    surfaceVariant = Color(0xFF262A2F), onSurfaceVariant = Color(0xFFA9AFB6),
    surfaceContainerLowest = Color(0xFF0D0F11), surfaceContainerLow = Color(0xFF17191C),
    surfaceContainer = Color(0xFF1B1E22), surfaceContainerHigh = Color(0xFF1E2126),
    surfaceContainerHighest = Color(0xFF1E2126),
    outline = Color(0xFF3A3F46), outlineVariant = Color(0xFF2B3036),
    error = Color(0xFFFF6B6B),
)

private val Type = Typography().let { t ->
    t.copy(
        headlineSmall = t.headlineSmall.copy(fontWeight = FontWeight.ExtraBold, letterSpacing = (-0.3).sp),
        titleLarge = t.titleLarge.copy(fontWeight = FontWeight.Bold, letterSpacing = (-0.2).sp),
        titleMedium = t.titleMedium.copy(fontWeight = FontWeight.Bold),
        labelLarge = t.labelLarge.copy(fontWeight = FontWeight.SemiBold),
        labelMedium = TextStyle(fontSize = 12.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.8.sp),
        bodySmall = t.bodySmall.copy(lineHeight = 18.sp),
    )
}

private val Shape = Shapes(
    extraSmall = RoundedCornerShape(8.dp), small = RoundedCornerShape(12.dp), medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(22.dp), extraLarge = RoundedCornerShape(28.dp),
)

@Composable
fun Foto3DTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Dark else Light, typography = Type, shapes = Shape, content = content)
}
