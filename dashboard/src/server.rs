//! Server process management and D-Bus event stream.
//!
//! The dashboard either launches the server itself (and pipes its output
//! into the activity log) or attaches to a server started elsewhere. The
//! D-Bus listener runs as an iced subscription so its lifetime follows
//! the UI state instead of leaking background tasks.

use crate::dbus::{self, INTERFACE, PATH, SERVICE};
use crate::logs::ServerLog;
use crate::{DbusMode, Message, ServerSnapshot};
use futures::{Stream, StreamExt};
use iced::Task;
use std::collections::HashMap;
use std::ops::Deref;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use zbus::fdo::PropertiesProxy;
use zbus::names::InterfaceName;
use zbus::wire::{OwnedVariant, Variant};

static SERVER_CHILD: Mutex<Option<tokio::process::Child>> = Mutex::new(None);

/// How often to retry the D-Bus connection while the server is not up.
const RETRY_INTERVAL: Duration = Duration::from_secs(2);
/// How long `DbusMode::Attach` keeps looking before giving up.
const ATTACH_TRIES: u32 = 15;

// ---------------------------------------------------------------------------
// Server process
// ---------------------------------------------------------------------------

/// Spawn the server process and stream its output into the log.
pub fn start_process() -> Task<Message> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let path = if let Ok(p) = std::env::var("DCVR_SERVER") {
            std::path::PathBuf::from(p)
        } else {
            let exe = std::env::current_exe().ok();
            let mut candidates: Vec<std::path::PathBuf> = Vec::new();
            if let Some(parent) = exe.as_ref().and_then(|p| p.parent()) {
                candidates.push(parent.join("dynacon-vr-server"));
                candidates.push(parent.join("dcvr-server"));
                // Walk up for Bazel runfiles/build tree.
                let mut dir = Some(parent);
                for _ in 0..6 {
                    if let Some(d) = dir {
                        candidates.push(d.join("bazel-bin/server/dynacon-vr-server"));
                        candidates.push(d.join("bazel-bin/server/dcvr-server"));
                        dir = d.parent();
                    } else {
                        break;
                    }
                }
            }
            // PATH lookup.
            for name in ["dynacon-vr-server", "dcvr-server"] {
                if let Ok(out) = std::process::Command::new("which").arg(name).output()
                    && out.status.success()
                {
                    let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if !p.is_empty() {
                        candidates.push(std::path::PathBuf::from(p));
                    }
                }
            }
            candidates.push(std::path::PathBuf::from("dynacon-vr-server"));
            candidates
                .into_iter()
                .find(|p| p.exists())
                .unwrap_or_else(|| std::path::PathBuf::from("dynacon-vr-server"))
        };

        let log = match ServerLog::create() {
            Ok(log) => Some(Arc::new(log)),
            Err(e) => {
                let _ = tx.send(Message::ServerLogFailed(e.to_string()));
                None
            }
        };

        let mut child = match Command::new(&path)
            .kill_on_drop(true)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let _ = tx.send(Message::ServerSpawnFailed(format!(
                    "failed to start server: {e}"
                )));
                return;
            }
        };

        if let Some(stdout) = child.stdout.take() {
            let tx = tx.clone();
            let log = log.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stdout).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(log) = &log {
                        log.write_line(&line);
                    }
                    let _ = tx.send(Message::ServerProcessLine(format!("{line}\n")));
                }
            });
        }
        if let Some(stderr) = child.stderr.take() {
            let tx = tx.clone();
            let log = log.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(log) = &log {
                        log.write_line(&line);
                    }
                    let _ = tx.send(Message::ServerProcessLine(format!("{line}\n")));
                }
            });
        }

        *SERVER_CHILD.lock().unwrap() = Some(child);
        let tx_wait = tx.clone();
        tokio::spawn(async move {
            #[derive(Debug)]
            enum WaitResult {
                Exited(Option<i32>),
                StillRunning,
                Error(String),
                NoChild,
            }
            loop {
                let result = {
                    let mut guard = SERVER_CHILD.lock().unwrap();
                    if let Some(child) = guard.as_mut() {
                        match child.try_wait() {
                            Ok(Some(status)) => {
                                guard.take();
                                WaitResult::Exited(status.code())
                            }
                            Ok(None) => WaitResult::StillRunning,
                            Err(e) => {
                                guard.take();
                                WaitResult::Error(e.to_string())
                            }
                        }
                    } else {
                        WaitResult::NoChild
                    }
                };
                match result {
                    WaitResult::Exited(code) => {
                        let _ = tx_wait.send(Message::ServerProcessExited(code));
                        break;
                    }
                    WaitResult::StillRunning => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    WaitResult::Error(e) => {
                        let _ = tx_wait.send(Message::ServerProcessExited(None));
                        let _ = tx_wait.send(Message::DbusError(format!("wait failed: {e}")));
                        break;
                    }
                    WaitResult::NoChild => break,
                }
            }
        });
    });

    Task::stream(UnboundedReceiverStream::new(rx))
}

/// Stop the server: ask it to quit over D-Bus, then make sure it is gone.
pub async fn stop_server() {
    if let Ok(conn) = zbus::Connection::session().await
        && let Ok(proxy) = dbus::ServerProxy::new(&conn).await
    {
        let _ = proxy.quit().await;
    }
    // Escalate to kill if still alive.
    let mut child_opt = SERVER_CHILD.lock().unwrap().take();
    if let Some(mut child) = child_opt.take() {
        let _ = child.kill().await;
        let _ = child.wait().await;
    }
}

// ---------------------------------------------------------------------------
// D-Bus event stream (run as a subscription)
// ---------------------------------------------------------------------------

/// The D-Bus event stream for the dashboard.
///
/// Runs while the subscription is alive: it connects to the server,
/// forwards snapshots on every property change and reconnects when the
/// server goes away. In [`DbusMode::Attach`] it gives up after a while if
/// no server shows up.
pub fn dbus_events(mode: &DbusMode) -> Pin<Box<dyn Stream<Item = Message> + Send>> {
    let mode = *mode;
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(dbus_loop(mode, tx));
    Box::pin(UnboundedReceiverStream::new(rx))
}

async fn dbus_loop(mode: DbusMode, tx: mpsc::UnboundedSender<Message>) {
    let mut attempts: u32 = 0;

    loop {
        match connect_once(&tx).await {
            Ok(()) => {
                // The property stream ended: the server is gone.
                if tx.send(Message::DbusDisconnected).is_err() {
                    return;
                }
                attempts = 0;
            }
            Err(e) => {
                attempts += 1;
                if attempts == 1 {
                    // One quiet note while we keep looking; the dashboard
                    // will report it if this never resolves.
                    if tx
                        .send(Message::DbusError(format!(
                            "waiting for the server on D-Bus ({e})"
                        )))
                        .is_err()
                    {
                        return;
                    }
                }
                if mode == DbusMode::Attach && attempts >= ATTACH_TRIES {
                    let _ = tx.send(Message::DbusAttachFailed);
                    return;
                }
            }
        }

        tokio::time::sleep(RETRY_INTERVAL).await;
    }
}

async fn connect_once(tx: &mpsc::UnboundedSender<Message>) -> Result<(), zbus::Error> {
    let conn = zbus::Connection::session().await?;
    let props = PropertiesProxy::builder(&conn)
        .destination(SERVICE)
        .path(PATH)
        .build()
        .await?;

    // Subscribe to the server's error signal.
    if let Ok(proxy) = dbus::ServerProxy::new(&conn).await
        && let Ok(mut stream) = proxy.receive_server_error().await
    {
        let tx_err = tx.clone();
        tokio::spawn(async move {
            while let Some(signal) = stream.next().await {
                if let Ok(args) = signal.args()
                    && tx_err
                        .send(Message::ServerError(format!(
                            "{}: {}",
                            args.where_(),
                            args.message()
                        )))
                        .is_err()
                {
                    break;
                }
            }
        });
    }

    let iface =
        InterfaceName::try_from(INTERFACE).expect("the interface name is a valid D-Bus name");

    // A proxy builds without the service present; `get_all` tells us whether
    // the server is actually up.
    let map = props.get_all(iface.clone()).await?;
    if tx
        .send(Message::DbusSnapshot(Box::new(snapshot_from_hashmap(&map))))
        .is_err()
    {
        return Ok(());
    }

    let mut stream = props.receive_properties_changed().await?;
    while let Some(signal) = stream.next().await {
        // Filter by interface name if available.
        if let Ok(args) = signal.args()
            && args.interface_name() != INTERFACE
        {
            continue;
        }
        // Refresh the full property set to keep parsing simple.
        match props.get_all(iface.clone()).await {
            Ok(m) => {
                if tx
                    .send(Message::DbusSnapshot(Box::new(snapshot_from_hashmap(&m))))
                    .is_err()
                {
                    return Ok(());
                }
            }
            Err(e) => {
                if tx
                    .send(Message::DbusError(format!(
                        "failed to read server state: {e}"
                    )))
                    .is_err()
                {
                    return Ok(());
                }
            }
        }
    }

    Ok(())
}

fn snapshot_from_hashmap(map: &HashMap<String, OwnedVariant>) -> ServerSnapshot {
    let mut snap = ServerSnapshot::default();
    if let Some(v) = map.get("HeadsetConnected") {
        snap.headset_connected = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("SessionRunning") {
        snap.session_running = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("Pin")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.pin = s.to_string();
    }
    if let Some(v) = map.get("PairingEnabled") {
        snap.pairing_enabled = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("EncryptionEnabled") {
        snap.encryption_enabled = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("JsonConfiguration")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.json_configuration = s.to_string();
    }
    if let Some(v) = map.get("ConfigFiles")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.config_files = s.to_string();
    }
    if let Some(v) = map.get("SteamCommand")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.steam_command = s.to_string();
    }
    if let Some(v) = map.get("SystemName")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.system_name = s.to_string();
    }
    if let Some(v) = map.get("Bitrate") {
        snap.bitrate = v.downcast_ref::<u32>().unwrap_or(0);
    }

    if let Some(v) = map.get("PreferredRefreshRate") {
        snap.preferred_refresh_rate = v.downcast_ref::<f64>().unwrap_or(0.0);
    }
    if let Some(v) = map.get("SpeakerChannels") {
        snap.speaker_channels = v.downcast_ref::<u32>().unwrap_or(0);
    }
    if let Some(v) = map.get("SpeakerSampleRate") {
        snap.speaker_sample_rate = v.downcast_ref::<u32>().unwrap_or(0);
    }
    if let Some(v) = map.get("MicChannels") {
        snap.mic_channels = v.downcast_ref::<u32>().unwrap_or(0);
    }
    if let Some(v) = map.get("MicSampleRate") {
        snap.mic_sample_rate = v.downcast_ref::<u32>().unwrap_or(0);
    }
    if let Some(v) = map.get("HandTracking") {
        snap.hand_tracking = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("EyeGaze") {
        snap.eye_gaze = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("FaceTracking") {
        snap.face_tracking = v.downcast_ref::<bool>().unwrap_or(false);
    }
    if let Some(v) = map.get("AvailableRefreshRates")
        && let Variant::Array(arr) = v.deref()
    {
        snap.available_refresh_rates = arr
            .iter()
            .filter_map(|x| x.downcast_ref::<f64>().ok())
            .collect();
    }
    if let Some(v) = map.get("SupportedCodecs")
        && let Variant::Array(arr) = v.deref()
    {
        snap.supported_codecs = arr
            .iter()
            .filter_map(|x| x.downcast_ref::<&str>().ok().map(|s| s.to_string()))
            .collect();
    }
    if let Some(v) = map.get("KnownKeys")
        && let Variant::Array(arr) = v.deref()
    {
        for item in arr.iter() {
            if let Variant::Structure(s) = item {
                let fields = s.fields();
                if fields.len() >= 3 {
                    let name = fields[0]
                        .downcast_ref::<&str>()
                        .ok()
                        .map(|x| x.to_string())
                        .unwrap_or_default();
                    let key = fields[1]
                        .downcast_ref::<&str>()
                        .ok()
                        .map(|x| x.to_string())
                        .unwrap_or_default();
                    let ts = fields[2].downcast_ref::<i64>().ok().unwrap_or(0);
                    snap.known_keys.push((name, key, ts));
                }
            }
        }
    }

    if let Some(v) = map.get("ClientTab")
        && let Ok(s) = v.downcast_ref::<&str>()
    {
        snap.client_tab = s.to_string();
    }
    snap
}
