use std::process::Stdio;
use tokio::process::Command;

pub fn ufw_installed() -> bool {
    std::process::Command::new("which")
        .arg("ufw")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

pub fn need_setup() -> bool {
    !std::path::Path::new("/etc/ufw/applications.d/dcvr").exists() && ufw_installed()
}

pub async fn do_setup(port: u32) {
    let cmd = format!(
        "printf '[DynaconVR]\\ntitle=DynaconVR Server\\ndescription=DynaconVR OpenXR streaming server\\nports={port}\\n' > /etc/ufw/applications.d/dcvr && ufw allow dcvr"
    );
    let _ = Command::new("pkexec")
        .arg("sh")
        .arg("-c")
        .arg(cmd)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .await;
}
