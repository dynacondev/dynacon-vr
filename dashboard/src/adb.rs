use crate::Message;
use iced::Task;
use std::process::Stdio;
use tokio::process::Command;

pub fn poll_devices() -> Task<Message> {
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(async move {
        loop {
            let output = Command::new("adb")
                .arg("devices")
                .stdout(Stdio::piped())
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
            let _ = tx.send(Message::AdbDevices(devs));
            tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        }
    });
    Task::stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx))
}
