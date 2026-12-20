//! Android Debug Bridge device discovery.
//!
//! The dashboard polls `adb devices` periodically (as a subscription) and
//! shows the connected serials in the system card.

use std::process::Stdio;
use tokio::process::Command;

/// Check whether `adb` is installed and list connected devices.
pub async fn probe() -> (bool, Vec<String>) {
    let installed = Command::new("which")
        .arg("adb")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await
        .map(|o| o.status.success())
        .unwrap_or(false);

    if !installed {
        return (false, Vec::new());
    }

    (true, devices().await)
}

/// List the serials of connected Android devices.
pub async fn devices() -> Vec<String> {
    let output = Command::new("adb")
        .arg("devices")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .await;

    let mut devs = Vec::new();
    if let Ok(out) = output {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines().skip(1) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 && parts[1] == "device" {
                devs.push(parts[0].to_string());
            }
        }
    }
    devs
}
