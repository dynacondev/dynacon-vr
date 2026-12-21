//! Android Debug Bridge device discovery and USB tunneling.
//!
//! The dashboard polls `adb devices` periodically (as a subscription) and
//! checks whether an ADB reverse tunnel exists for the configured server
//! port. The USB connect action sets up that tunnel and launches the
//! headset client through it.

use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;

/// Maximum time an `adb` invocation may take before it is aborted.
const ADB_TIMEOUT: Duration = Duration::from_secs(15);

/// Check whether `adb` is installed and inspect connected devices and the
/// USB tunnel for `port`.
///
/// Returns `(adb_installed, online_device_serials, reverse_tunnel_active)`.
pub async fn probe(port: u16) -> (bool, Vec<String>, bool) {
    if !is_installed().await {
        return (false, Vec::new(), false);
    }

    let (devices, reverse_active) = poll(port).await;
    (true, devices, reverse_active)
}

/// Poll online device serials and whether the first one has an ADB reverse
/// tunnel for `port`.
pub async fn poll(port: u16) -> (Vec<String>, bool) {
    let devices = devices().await;
    let reverse_active = match devices.first() {
        Some(serial) => reverse_active(serial, port).await,
        None => false,
    };
    (devices, reverse_active)
}

async fn is_installed() -> bool {
    tokio::time::timeout(
        ADB_TIMEOUT,
        Command::new("which")
            .arg("adb")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .ok()
    .and_then(Result::ok)
    .map(|o| o.status.success())
    .unwrap_or(false)
}

/// List the serials of online Android devices.
async fn devices() -> Vec<String> {
    let output = tokio::time::timeout(
        ADB_TIMEOUT,
        Command::new("adb")
            .arg("devices")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await;

    match output {
        Ok(Ok(out)) => parse_devices(&String::from_utf8_lossy(&out.stdout)),
        _ => Vec::new(),
    }
}

fn parse_devices(output: &str) -> Vec<String> {
    let mut devs = Vec::new();
    for line in output.lines().skip(1) {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 && parts[1] == "device" {
            devs.push(parts[0].to_string());
        }
    }
    devs
}

async fn reverse_active(serial: &str, port: u16) -> bool {
    run_adb(&["-s", serial, "reverse", "--list"])
        .await
        .map(|output| parse_reverse_active(&output, port))
        .unwrap_or(false)
}

fn parse_reverse_active(output: &str, port: u16) -> bool {
    let wanted = format!("tcp:{port}");
    output.lines().any(|line| {
        let mut specs = line
            .split_whitespace()
            .filter(|token| token.starts_with("tcp:"));
        matches!(
            (specs.next(), specs.next()),
            (Some(device), Some(host)) if device == wanted && host == wanted
        )
    })
}

/// Set up an ADB reverse tunnel for `port` on `serial` and launch the
/// headset client pointing at it.
pub async fn connect_usb(serial: &str, port: u16, pin: &str) -> Result<(), String> {
    let port_spec = format!("tcp:{port}");
    run_adb(&["-s", serial, "reverse", &port_spec, &port_spec])
        .await
        .map_err(|err| format!("adb reverse failed: {err}"))?;

    let uri = client_uri(port, pin);
    let output = run_adb(&[
        "-s",
        serial,
        "shell",
        "am",
        "start",
        "-a",
        "android.intent.action.VIEW",
        "-d",
        &uri,
    ])
    .await
    .map_err(|err| format!("could not launch the headset client: {err}"))?;

    if let Some(err) = am_start_error(&output) {
        return Err(format!("could not launch the headset client: {err}"));
    }

    Ok(())
}

fn client_uri(port: u16, pin: &str) -> String {
    let pin = pin.trim();
    if pin.is_empty() {
        format!("dcvr+tcp://127.0.0.1:{port}")
    } else {
        format!("dcvr+tcp://:{}@127.0.0.1:{port}", encode_userinfo(pin))
    }
}

fn encode_userinfo(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(byte as char);
        } else {
            encoded.push_str(&format!("%{byte:02X}"));
        }
    }
    encoded
}

fn am_start_error(output: &str) -> Option<String> {
    output
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with("Error") || line.starts_with("Exception"))
        .map(str::to_string)
}

async fn run_adb(args: &[&str]) -> Result<String, String> {
    let output = tokio::time::timeout(
        ADB_TIMEOUT,
        Command::new("adb")
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .map_err(|_| "adb timed out".to_string())?
    .map_err(|err| format!("could not run adb: {err}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    if output.status.success() {
        return Ok(stdout.into_owned());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut parts = Vec::new();
    if !stderr.trim().is_empty() {
        parts.push(stderr.trim().replace('\n', " "));
    }
    if !stdout.trim().is_empty() {
        parts.push(stdout.trim().replace('\n', " "));
    }
    let detail = if parts.is_empty() {
        format!("adb exited with {}", output.status)
    } else {
        parts.join(": ")
    };
    Err(detail)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_online_devices_only() {
        let output = "\
List of devices attached
SERIAL1\tdevice
SERIAL2\toffline
SERIAL3\tunauthorized
SERIAL4\tdevice product:foo model:bar
";
        assert_eq!(parse_devices(output), vec!["SERIAL1", "SERIAL4"]);
    }

    #[test]
    fn detects_reverse_mapping_for_port() {
        let output = "UsbFfs tcp:9757 tcp:9757\n";
        assert!(parse_reverse_active(output, 9757));
        assert!(!parse_reverse_active(output, 9758));

        let custom = "host-1 tcp:12345 tcp:12345\r\n";
        assert!(parse_reverse_active(custom, 12345));
    }

    #[test]
    fn ignores_reverse_mapping_with_wrong_destination() {
        assert!(!parse_reverse_active("UsbFfs tcp:9757 tcp:1234\n", 9757));
        assert!(!parse_reverse_active("UsbFfs tcp:1234 tcp:9757\n", 9757));
    }

    #[test]
    fn ignores_empty_reverse_list() {
        assert!(!parse_reverse_active("", 9757));
    }

    #[test]
    fn builds_client_uri() {
        assert_eq!(client_uri(9757, ""), "dcvr+tcp://127.0.0.1:9757");
        assert_eq!(
            client_uri(12345, "123456"),
            "dcvr+tcp://:123456@127.0.0.1:12345"
        );
        assert_eq!(
            client_uri(9757, "12:34@x"),
            "dcvr+tcp://:12%3A34%40x@127.0.0.1:9757"
        );
    }

    #[test]
    fn detects_am_start_errors() {
        assert_eq!(
            am_start_error(
                "Starting: Intent { act=android.intent.action.VIEW }\nError: Activity not started\n"
            )
            .as_deref(),
            Some("Error: Activity not started")
        );
        assert_eq!(am_start_error("Starting: Intent { }\n"), None);
        assert_eq!(
            am_start_error("Warning: Activity not started, brought to front\n"),
            None
        );
    }
}
