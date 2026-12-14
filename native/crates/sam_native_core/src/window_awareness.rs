use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowInfo {
    pub hwnd: isize,
    pub pid: u32,
    pub process_name: String,
    pub title: String,
    pub class_name: String,
    pub is_foreground: bool,
}

#[cfg(windows)]
fn process_name_from_pid(pid: u32) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, MAX_PATH};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    if pid == 0 {
        return String::new();
    }
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return String::new();
        }
        let mut buf = vec![0u16; MAX_PATH as usize * 2];
        let mut size = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size);
        CloseHandle(handle);
        if ok == 0 || size == 0 {
            return String::new();
        }
        let full = String::from_utf16_lossy(&buf[..size as usize]);
        std::path::Path::new(&full)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or(full)
    }
}

#[cfg(windows)]
unsafe fn read_window_info(hwnd: windows_sys::Win32::Foundation::HWND, fg: windows_sys::Win32::Foundation::HWND) -> WindowInfo {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetClassNameW, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
    };

    let len = GetWindowTextLengthW(hwnd);
    let title = if len > 0 {
        let mut buf = vec![0u16; (len as usize) + 1];
        let copied = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        String::from_utf16_lossy(&buf[..copied.max(0) as usize])
    } else {
        String::new()
    };

    let mut cls_buf = vec![0u16; 256];
    let cls_len = GetClassNameW(hwnd, cls_buf.as_mut_ptr(), cls_buf.len() as i32);
    let class_name = String::from_utf16_lossy(&cls_buf[..cls_len.max(0) as usize]);

    let mut pid: u32 = 0;
    GetWindowThreadProcessId(hwnd, &mut pid);

    WindowInfo {
        hwnd: hwnd as isize,
        pid,
        process_name: process_name_from_pid(pid),
        title,
        class_name,
        is_foreground: hwnd == fg,
    }
}

#[cfg(windows)]
pub fn get_active_window() -> Option<WindowInfo> {
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return None;
        }
        Some(read_window_info(hwnd, hwnd))
    }
}

#[cfg(windows)]
pub fn list_visible_windows(limit: usize) -> Vec<WindowInfo> {
    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM};
    use windows_sys::Win32::UI::WindowsAndMessaging::{EnumWindows, GetForegroundWindow, IsWindowVisible};

    struct CollectState {
        fg: HWND,
        limit: usize,
        items: Vec<WindowInfo>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let state = &mut *(lparam as *mut CollectState);
        if state.items.len() >= state.limit {
            return 0;
        }
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let info = read_window_info(hwnd, state.fg);
        if !info.title.trim().is_empty() {
            state.items.push(info);
        }
        1
    }

    let fg = unsafe { GetForegroundWindow() };
    let mut state = CollectState {
        fg,
        limit: limit.max(1),
        items: Vec::new(),
    };
    unsafe {
        EnumWindows(Some(enum_cb), (&mut state as *mut CollectState) as LPARAM);
    }
    state.items
}

#[cfg(not(windows))]
pub fn get_active_window() -> Option<WindowInfo> {
    None
}

#[cfg(not(windows))]
pub fn list_visible_windows(_limit: usize) -> Vec<WindowInfo> {
    Vec::new()
}
