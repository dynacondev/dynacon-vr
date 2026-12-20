//! Firewall (ufw) status checks and one-click setup.
//!
//! The goal is to be honest about reachability, not to nag: we only ask
//! for a fixup when ufw is actually active and the configured port is
//! not allowed by any rule or application profile.

use std::path::Path;

/// Where ufw keeps its application profiles.
const UFW_APP_PROFILE: &str = "/etc/ufw/applications.d/dcvr";
/// ufw's enable flag.
const UFW_CONF: &str = "/etc/ufw/ufw.conf";
/// ufw's user rule sets.
const UFW_USER_RULES: &[&str] = &["/etc/ufw/user.rules", "/etc/ufw/user6.rules"];

/// The outcome of a firewall check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallStatus {
    /// No supported firewall installed.
    NoFirewall,
    /// ufw is installed but switched off.
    Inactive,
    /// The port is allowed (profile or explicit rule).
    Allowed,
    /// ufw is active and the port is not allowed.
    NeedsSetup,
}

fn ufw_installed() -> bool {
    std::process::Command::new("which")
        .arg("ufw")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn ufw_enabled() -> Option<bool> {
    // /etc/ufw/ufw.conf is world-readable on stock ufw; `None` means we
    // could not tell (fall back to assuming it is on).
    let conf = std::fs::read_to_string(UFW_CONF).ok()?;
    for line in conf.lines() {
        let mut parts = line.trim().splitn(2, '=');
        if parts.next() == Some("ENABLED") {
            return Some(parts.next().unwrap_or("").trim() == "yes");
        }
    }
    Some(false)
}

fn port_allowed(port: u16) -> bool {
    for rules in UFW_USER_RULES {
        let Ok(text) = std::fs::read_to_string(rules) else {
            continue;
        };
        // ufw rules files carry the port as a bare token in the tuple
        // headers, e.g. `### tuple ### allow tcp 9757 0.0.0.0/0 ...`.
        for token in text.split_whitespace() {
            if token == "any" {
                continue;
            }
            // Ignore app names in `ufw allow <app>` style rules: those do
            // not carry the port and are covered by the profile check.
            if token.parse::<u16>().is_ok_and(|p| p == port) {
                return true;
            }
        }
    }
    false
}

/// Check whether the given port is reachable, given the host firewall.
///
/// Reading ufw's state does not need root: the config and rule files are
/// world-readable, so this is safe to call from the dashboard at any
/// time.
pub fn check(port: u16) -> FirewallStatus {
    if !ufw_installed() {
        return FirewallStatus::NoFirewall;
    }

    if ufw_enabled() == Some(false) {
        return FirewallStatus::Inactive;
    }

    if Path::new(UFW_APP_PROFILE).exists() || port_allowed(port) {
        return FirewallStatus::Allowed;
    }

    FirewallStatus::NeedsSetup
}

/// Install an application profile for the given port and allow it.
///
/// This needs root; `pkexec` asks the user for permission.
pub async fn do_setup(port: u32) {
    let cmd = format!(
        "printf '[DynaconVR]\\ntitle=DynaconVR Server\\ndescription=DynaconVR OpenXR streaming server\\nports={port}\\n' > {UFW_APP_PROFILE} && ufw allow dcvr"
    );
    let _ = tokio::process::Command::new("pkexec")
        .arg("sh")
        .arg("-c")
        .arg(cmd)
        .stdout(std::process::Stdio::inherit())
        .stderr(std::process::Stdio::inherit())
        .status()
        .await;
}
