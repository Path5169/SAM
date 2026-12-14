package com.sam.companion

import android.accessibilityservice.AccessibilityService
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Explicitly user-enabled AccessibilityService for assistive screen text reading.
 *
 * - Off by default; user must enable in Android Accessibility Settings.
 * - Never bypasses FLAG_SECURE or Android security boundaries.
 * - Clearly reports when an app restricts window content retrieval.
 */
class SamAccessibilityService : AccessibilityService() {

    override fun onServiceConnected() {
        super.onServiceConnected()
        _enabled.value = true
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Passive; only reads active window text when explicitly requested by user.
    }

    override fun onInterrupt() {
        _enabled.value = false
    }

    override fun onDestroy() {
        _enabled.value = false
        instance = null
        super.onDestroy()
    }

    fun readVisibleScreenText(): Pair<Boolean, String> {
        val root = rootInActiveWindow
            ?: return false to "Window content unavailable (app may restrict accessibility or use FLAG_SECURE)."
        val sb = StringBuilder()
        collectText(root, sb, 0)
        val text = sb.toString().trim()
        return if (text.isEmpty()) {
            false to "No readable text exposed by the current app."
        } else {
            true to text.take(4000)
        }
    }

    private fun collectText(node: AccessibilityNodeInfo, out: StringBuilder, depth: Int) {
        if (depth > 18 || out.length > 4000) return
        node.text?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let {
            out.append(it).append('\n')
        }
        for (i in 0 until node.childCount) {
            val child = node.getChild(i) ?: continue
            collectText(child, out, depth + 1)
        }
    }

    companion object {
        private val _enabled = MutableStateFlow(false)
        val enabled: StateFlow<Boolean> = _enabled.asStateFlow()

        @Volatile
        private var instance: SamAccessibilityService? = null

        fun readCurrentScreen(): Pair<Boolean, String> =
            instance?.readVisibleScreenText()
                ?: (false to "SAM Accessibility Service is not enabled in Android Settings.")
    }
}
