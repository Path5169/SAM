use crate::NativeError;

#[cfg(windows)]
pub fn read_clipboard_text() -> Result<String, NativeError> {
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, GetClipboardData, IsClipboardFormatAvailable, OpenClipboard,
    };
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalUnlock};

    const CF_UNICODETEXT: u32 = 13;

    unsafe {
        if IsClipboardFormatAvailable(CF_UNICODETEXT) == 0 {
            return Ok(String::new());
        }
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return Err(NativeError::WindowsApi("OpenClipboard failed".into()));
        }
        struct ClipboardGuard;
        impl Drop for ClipboardGuard {
            fn drop(&mut self) {
                unsafe {
                    CloseClipboard();
                }
            }
        }
        let _guard = ClipboardGuard;

        let handle = GetClipboardData(CF_UNICODETEXT);
        if handle.is_null() {
            return Ok(String::new());
        }
        let ptr = GlobalLock(handle) as *const u16;
        if ptr.is_null() {
            return Err(NativeError::WindowsApi("GlobalLock failed".into()));
        }
        let mut len = 0usize;
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        let text = String::from_utf16_lossy(slice);
        GlobalUnlock(handle);
        Ok(text)
    }
}

#[cfg(windows)]
pub fn write_clipboard_text(text: &str) -> Result<(), NativeError> {
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData,
    };
    use windows_sys::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};

    const CF_UNICODETEXT: u32 = 13;

    let wide: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * std::mem::size_of::<u16>();

    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return Err(NativeError::WindowsApi("OpenClipboard failed".into()));
        }
        struct ClipboardGuard;
        impl Drop for ClipboardGuard {
            fn drop(&mut self) {
                unsafe {
                    CloseClipboard();
                }
            }
        }
        let _guard = ClipboardGuard;

        if EmptyClipboard() == 0 {
            return Err(NativeError::WindowsApi("EmptyClipboard failed".into()));
        }
        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if hmem.is_null() {
            return Err(NativeError::WindowsApi("GlobalAlloc failed".into()));
        }
        let dst = GlobalLock(hmem) as *mut u16;
        if dst.is_null() {
            return Err(NativeError::WindowsApi("GlobalLock failed".into()));
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        GlobalUnlock(hmem);

        if SetClipboardData(CF_UNICODETEXT, hmem).is_null() {
            return Err(NativeError::WindowsApi("SetClipboardData failed".into()));
        }
        Ok(())
    }
}

#[cfg(not(windows))]
pub fn read_clipboard_text() -> Result<String, NativeError> {
    Err(NativeError::Unsupported("Clipboard requires Windows".into()))
}

#[cfg(not(windows))]
pub fn write_clipboard_text(_text: &str) -> Result<(), NativeError> {
    Err(NativeError::Unsupported("Clipboard requires Windows".into()))
}
