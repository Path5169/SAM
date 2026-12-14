use serde::{Deserialize, Serialize};
use sysinfo::{Disks, Networks, System};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiskSnapshot {
    pub name: String,
    pub mount_point: String,
    pub total_gb: f64,
    pub available_gb: f64,
    pub used_percent: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkInterfaceSnapshot {
    pub name: String,
    pub received_bytes: u64,
    pub transmitted_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatterySnapshot {
    pub percent: Option<u8>,
    pub plugged_in: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemHealthSnapshot {
    pub os_name: String,
    pub os_version: String,
    pub host_name: String,
    pub cpu_cores: usize,
    pub cpu_percent: f32,
    pub ram_total_gb: f64,
    pub ram_used_gb: f64,
    pub ram_percent: f64,
    pub uptime_seconds: u64,
    pub disks: Vec<DiskSnapshot>,
    pub networks: Vec<NetworkInterfaceSnapshot>,
    pub battery: BatterySnapshot,
}

#[cfg(windows)]
fn read_battery() -> BatterySnapshot {
    use windows_sys::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    let mut status = SYSTEM_POWER_STATUS {
        ACLineStatus: 255,
        BatteryFlag: 255,
        BatteryLifePercent: 255,
        SystemStatusFlag: 0,
        BatteryLifeTime: 0,
        BatteryFullLifeTime: 0,
    };
    let ok = unsafe { GetSystemPowerStatus(&mut status) };
    if ok == 0 {
        return BatterySnapshot {
            percent: None,
            plugged_in: None,
        };
    }
    let percent = if status.BatteryLifePercent <= 100 {
        Some(status.BatteryLifePercent)
    } else {
        None
    };
    let plugged_in = match status.ACLineStatus {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    BatterySnapshot {
        percent,
        plugged_in,
    }
}

#[cfg(not(windows))]
fn read_battery() -> BatterySnapshot {
    BatterySnapshot {
        percent: None,
        plugged_in: None,
    }
}

pub fn collect_system_health() -> SystemHealthSnapshot {
    let mut sys = System::new();
    sys.refresh_cpu_usage();
    sys.refresh_memory();
    // Brief sleep so CPU usage delta is non-zero on cold call
    std::thread::sleep(std::time::Duration::from_millis(80));
    sys.refresh_cpu_usage();

    let total_mem = sys.total_memory() as f64;
    let used_mem = sys.used_memory() as f64;
    let gb = 1024.0 * 1024.0 * 1024.0;
    let ram_total_gb = (total_mem / gb * 100.0).round() / 100.0;
    let ram_used_gb = (used_mem / gb * 100.0).round() / 100.0;
    let ram_percent = if total_mem > 0.0 {
        ((used_mem / total_mem) * 1000.0).round() / 10.0
    } else {
        0.0
    };

    let disks_info = Disks::new_with_refreshed_list();
    let disks = disks_info
        .list()
        .iter()
        .map(|d| {
            let total = d.total_space() as f64;
            let avail = d.available_space() as f64;
            let used_pct = if total > 0.0 {
                (((total - avail) / total) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            DiskSnapshot {
                name: d.name().to_string_lossy().into_owned(),
                mount_point: d.mount_point().to_string_lossy().into_owned(),
                total_gb: (total / gb * 100.0).round() / 100.0,
                available_gb: (avail / gb * 100.0).round() / 100.0,
                used_percent: used_pct,
            }
        })
        .collect();

    let nets_info = Networks::new_with_refreshed_list();
    let networks = nets_info
        .list()
        .iter()
        .map(|(name, data)| NetworkInterfaceSnapshot {
            name: name.clone(),
            received_bytes: data.total_received(),
            transmitted_bytes: data.total_transmitted(),
        })
        .collect();

    SystemHealthSnapshot {
        os_name: System::name().unwrap_or_else(|| "Windows".to_string()),
        os_version: System::os_version().unwrap_or_default(),
        host_name: System::host_name().unwrap_or_default(),
        cpu_cores: sys.cpus().len(),
        cpu_percent: (sys.global_cpu_usage() * 10.0).round() / 10.0,
        ram_total_gb,
        ram_used_gb,
        ram_percent,
        uptime_seconds: System::uptime(),
        disks,
        networks,
        battery: read_battery(),
    }
}
