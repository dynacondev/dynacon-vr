mod adb;
mod dbus;
mod firewall;
mod server;
mod settings;

use iced::widget::{button, checkbox, column, container, pick_list, scrollable, text, text_input};
use iced::{Element, Task};
use settings::Settings;

#[derive(Debug, Clone, Default)]
pub struct ServerSnapshot {
    pub headset_connected: bool,
    pub session_running: bool,
    pub pin: String,
    pub pairing_enabled: bool,
    pub encryption_enabled: bool,
    pub json_configuration: String,
    pub config_files: String,
    pub steam_command: String,
    pub system_name: String,
    pub bitrate: u32,
    pub available_refresh_rates: Vec<f64>,
    pub preferred_refresh_rate: f64,
    pub speaker_channels: u32,
    pub speaker_sample_rate: u32,
    pub mic_channels: u32,
    pub mic_sample_rate: u32,
    pub hand_tracking: bool,
    pub eye_gaze: bool,
    pub face_tracking: bool,
    pub supported_codecs: Vec<String>,
    pub known_keys: Vec<(String, String, i64)>,
    pub client_tab: String,
}

#[derive(Debug, Clone)]
pub enum Message {
    StartServer,
    StopServer,
    ServerProcessLine(String),
    ServerProcessExited(Option<i32>),
    DbusSnapshot(Box<ServerSnapshot>),
    DbusError(String),
    DbusDisconnected,
    AdbDevices(Vec<String>),
    SaveSettings,
    SettingsSaved,
    EnablePairing,
    DisablePairing,
    FixFirewall,
    ConnectDbus,
    ServerError(String),
    DisconnectClient,
    RevokeKey(String),
    BeginRename(String, String),
    RenameTextChanged(String),
    ConfirmRename,
    SetEncoder(settings::Encoder),
    SetCodec(settings::Codec),
    SetTenbit(bool),
    SetTcpOnly(bool),
    SetPort(String),
    SetHostname(String),
    SetApplication(String),
    SetOpenvr(String),
    SetHid(bool),
    SetDebug(bool),
    SetSteamvrLh(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ServerStatus {
    #[default]
    Stopped,
    Starting,
    Started,
    Stopping,
    Failed,
}

#[derive(Default)]
pub struct Dashboard {
    pub server_status: ServerStatus,
    pub server_process_running: bool,
    pub dbus_connected: bool,
    pub snapshot: ServerSnapshot,
    pub settings: Settings,
    pub adb_devices: Vec<String>,
    pub rename_target: Option<String>,
    pub rename_text: String,
    pub logs: Vec<String>,
}

impl Dashboard {
    pub fn new() -> (Self, Task<Message>) {
        (
            Self {
                server_status: ServerStatus::Stopped,
                ..Self::default()
            },
            Task::none(),
        )
    }

    pub fn title(&self) -> String {
        "DynaconVR Dashboard".to_string()
    }

    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::StartServer => {
                if self.server_process_running {
                    return Task::none();
                }
                self.server_status = ServerStatus::Starting;
                self.server_process_running = true;
                self.logs.clear();
                Task::batch([server::start_process(), server::connect_dbus(), adb::poll_devices()])
            }
            Message::StopServer => {
                self.server_status = ServerStatus::Stopping;
                self.server_process_running = false;
                Task::perform(server::stop_server(), |_| Message::ServerProcessExited(None))
            }
            Message::ServerProcessLine(line) => {
                self.logs.push(line);
                if self.logs.len() > 1000 {
                    self.logs.drain(0..100);
                }
                Task::none()
            }
            Message::ServerProcessExited(code) => {
                self.server_process_running = false;
                self.dbus_connected = false;
                self.server_status = match code {
                    Some(0) | None => ServerStatus::Stopped,
                    Some(_) => ServerStatus::Failed,
                };
                let _ = code;
                Task::none()
            }
            Message::DbusSnapshot(snap) => {
                self.dbus_connected = true;
                self.settings = Settings::from_str(&snap.json_configuration);
                self.snapshot = *snap;
                if self.server_process_running {
                    self.server_status = ServerStatus::Started;
                }
                Task::none()
            }
            Message::DbusError(err) => {
                self.logs.push(format!("[dbus] {err}\n"));
                Task::none()
            }
            Message::DbusDisconnected => {
                self.dbus_connected = false;
                Task::none()
            }
            Message::AdbDevices(devs) => {
                self.adb_devices = devs;
                Task::none()
            }
            Message::SaveSettings => {
                let json = self.settings.to_string_pretty();
                Task::perform(
                    async move {
                        if let Ok(conn) = zbus::Connection::session().await
                            && let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                                let _ = proxy.set_json_configuration(&json).await;
                            }
                    },
                    |_| Message::SettingsSaved,
                )
            }
            Message::SettingsSaved => Task::none(),
            Message::EnablePairing => Task::perform(
                async {
                    if let Ok(conn) = zbus::Connection::session().await
                        && let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                            let _ = proxy.enable_pairing(120).await;
                        }
                },
                |_| Message::SettingsSaved,
            ),
            Message::DisablePairing => Task::perform(
                async {
                    if let Ok(conn) = zbus::Connection::session().await
                        && let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                            let _ = proxy.disable_pairing().await;
                        }
                },
                |_| Message::SettingsSaved,
            ),
            Message::FixFirewall => {
                let port = self.settings.port() as u32;
                Task::perform(
                    async move {
                        firewall::do_setup(port).await;
                    },
                    |_| Message::SettingsSaved,
                )
            }
            Message::ConnectDbus => server::connect_dbus(),
            Message::DisconnectClient => Task::perform(
                async {
                    if let Ok(conn) = zbus::Connection::session().await {
                        if let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                            let _ = proxy.disconnect().await;
                        }
                    }
                },
                |_| Message::SettingsSaved,
            ),
            Message::ServerError(err) => {
                self.logs.push(format!("[server] {err}\n"));
                Task::none()
            }
            Message::RevokeKey(key) => Task::perform(
                async move {
                    if let Ok(conn) = zbus::Connection::session().await
                        && let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                            let _ = proxy.revoke_key(&key).await;
                        }
                },
                |_| Message::SettingsSaved,
            ),
            Message::BeginRename(key, name) => {
                self.rename_target = Some(key);
                self.rename_text = name;
                Task::none()
            }
            Message::RenameTextChanged(t) => {
                self.rename_text = t;
                Task::none()
            }
            Message::SetEncoder(e) => { self.settings.set_encoder(e); Task::none() }
            Message::SetCodec(c) => { self.settings.set_codec(c); Task::none() }
            Message::SetTenbit(v) => { self.settings.set_tenbit(v); Task::none() }
            Message::SetTcpOnly(v) => { self.settings.set_tcp_only(v); Task::none() }
            Message::SetPort(v) => { if let Ok(n) = v.parse() { self.settings.set_port(n); } Task::none() }
            Message::SetHostname(v) => { self.settings.set_hostname(v); Task::none() }
            Message::SetApplication(v) => { self.settings.set_application(v); Task::none() }
            Message::SetOpenvr(v) => { self.settings.set_openvr(v); Task::none() }
            Message::SetHid(v) => { self.settings.set_hid_forwarding(v); Task::none() }
            Message::SetDebug(v) => { self.settings.set_debug_gui(v); Task::none() }
            Message::SetSteamvrLh(v) => { self.settings.set_steamvr_lh(v); Task::none() }

            Message::ConfirmRename => {
                if let Some(key) = self.rename_target.clone() {
                    let name = self.rename_text.clone();
                    self.rename_target = None;
                    return Task::perform(
                        async move {
                            if let Ok(conn) = zbus::Connection::session().await
                                && let Ok(proxy) = crate::dbus::ServerProxy::new(&conn).await {
                                    let _ = proxy.rename_key(&key, &name).await;
                                }
                        },
                        |_| Message::SettingsSaved,
                    );
                }
                Task::none()
            },
        }
    }

    pub fn view(&self) -> Element<'_, Message> {
        let mut col = column![text("DynaconVR Dashboard").size(24)]
            .spacing(8)
            .padding(12);

        // Server control
        col = col.push(text("Server").size(16));
        col = col.push(text(format!("Status: {:?}", self.server_status)));
        col = col.push(text(format!("D-Bus: {}", if self.dbus_connected { "connected" } else { "disconnected" })));
        {
            let (label, msg) = if !self.server_process_running && !self.dbus_connected {
                ("Start server", Message::StartServer)
            } else if !self.dbus_connected {
                ("Connect to server", Message::ConnectDbus)
            } else {
                ("Stop server", Message::StopServer)
            };
            col = col.push(button(label).on_press(msg));
        }

        // Headset
        col = col.push(text("Headset").size(16));
        col = col.push(text(format!("Connected: {}", if self.snapshot.headset_connected { self.snapshot.system_name.as_str() } else { "Not connected" })));
        col = col.push(text(format!("Session running: {}", self.snapshot.session_running)));
        if self.snapshot.headset_connected {
            col = col.push(button("Disconnect headset").on_press(Message::DisconnectClient));
        }
        if !self.snapshot.steam_command.is_empty() {
            col = col.push(text(format!("Steam command: {}", self.snapshot.steam_command)));
        }

        // Pairing
        col = col.push(text("Pairing").size(16));
        col = col.push(text(format!("Pairing: {} {}", self.snapshot.pairing_enabled, self.snapshot.pin)));
        if !self.snapshot.pairing_enabled {
            col = col.push(button("Enable pairing").on_press(Message::EnablePairing));
        } else {
            col = col.push(button("Cancel pairing").on_press(Message::DisablePairing));
            col = col.push(text(format!("PIN: {}", self.snapshot.pin)));
        }
        for (name, key, _ts) in &self.snapshot.known_keys {
            let key = key.clone();
            let name = name.clone();
            col = col.push(text(format!("{} ({})", name, key)));
            col = col.push(button("Revoke").on_press(Message::RevokeKey(key.clone())));
            col = col.push(button("Rename").on_press(Message::BeginRename(key.clone(), name.clone())));
            if self.rename_target.as_deref() == Some(key.as_str()) {
                col = col.push(text_input("New name", &self.rename_text).on_input(Message::RenameTextChanged));
                col = col.push(button("Confirm rename").on_press(Message::ConfirmRename));
            }
        }

        // Settings
        col = col.push(text("Settings").size(16));
        col = col.push(pick_list(
            vec![settings::Encoder::Auto, settings::Encoder::Nvenc, settings::Encoder::Vaapi, settings::Encoder::X264, settings::Encoder::Vulkan],
            Some(self.settings.encoder()),
            Message::SetEncoder,
        ));
        col = col.push(pick_list(
            self.settings.allowed_codecs(),
            Some(self.settings.codec()),
            Message::SetCodec,
        ));
        col = col.push(checkbox(self.settings.tenbit()).label("10-bit").on_toggle(Message::SetTenbit));
        col = col.push(checkbox(self.settings.tcp_only()).label("TCP only").on_toggle(Message::SetTcpOnly));
        col = col.push(text_input("Port", &self.settings.port().to_string()).on_input(Message::SetPort));
        col = col.push(text_input("Hostname", &self.settings.hostname()).on_input(Message::SetHostname));
        col = col.push(text_input("Application", &self.settings.application()).on_input(Message::SetApplication));
        col = col.push(text_input("OpenVR compat path", &self.settings.openvr()).on_input(Message::SetOpenvr));
        col = col.push(checkbox(self.settings.hid_forwarding()).label("HID forwarding").on_toggle(Message::SetHid));
        col = col.push(checkbox(self.settings.debug_gui()).label("Debug GUI").on_toggle(Message::SetDebug));
        col = col.push(checkbox(self.settings.steamvr_lh()).label("SteamVR LH").on_toggle(Message::SetSteamvrLh));
        col = col.push(button("Save settings").on_press(Message::SaveSettings));

        // ADB
        col = col.push(text("ADB").size(16));
        col = col.push(text(format!("Devices: {}", self.adb_devices.len())));
        for d in &self.adb_devices {
            col = col.push(text(d.clone()));
        }

        // Firewall
        col = col.push(text("Firewall").size(16));
        col = col.push(text(format!("Needs setup: {}", firewall::need_setup())));
        if firewall::need_setup() {
            col = col.push(button("Fix firewall").on_press(Message::FixFirewall));
        }

        col = col.push(text("Logs:"));
        col = col.push(scrollable(container(text(self.logs.join(""))).padding(4)));

        col.into()
    }

    pub fn subscription(&self) -> iced::Subscription<Message> {
        iced::Subscription::none()
    }
}


