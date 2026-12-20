use zbus::{Result as ZResult, proxy};

pub const SERVICE: &str = "io.github.dcvr.Server";
pub const PATH: &str = "/io/github/dcvr/Server";
pub const INTERFACE: &str = "io.github.dcvr.Server";

/// Check whether a DynaconVR server currently owns the session-bus name.
///
/// Used to offer "connect" instead of "start" when a server is already
/// running outside the dashboard.
pub async fn service_running() -> bool {
    let Ok(conn) = zbus::Connection::session().await else {
        return false;
    };
    let Ok(proxy) = zbus::fdo::DBusProxy::new(&conn).await else {
        return false;
    };
    let Ok(name) = zbus::names::BusName::try_from(SERVICE) else {
        return false;
    };
    proxy.name_has_owner(name).await.unwrap_or(false)
}

#[proxy(
    interface = "io.github.dcvr.Server",
    default_service = "io.github.dcvr.Server",
    default_path = "/io/github/dcvr/Server"
)]
pub trait Server {
    #[zbus(property, name = "HeadsetConnected")]
    fn headset_connected(&self) -> ZResult<bool>;

    #[zbus(property, name = "SessionRunning")]
    fn session_running(&self) -> ZResult<bool>;

    #[zbus(property, name = "SteamCommand")]
    fn steam_command(&self) -> ZResult<String>;

    #[zbus(property, name = "JsonConfiguration")]
    fn json_configuration(&self) -> ZResult<String>;

    #[zbus(property, name = "JsonConfiguration")]
    fn set_json_configuration(&self, value: &str) -> ZResult<()>;

    #[zbus(property, name = "ConfigFiles")]
    fn config_files(&self) -> ZResult<String>;

    #[zbus(property, name = "Bitrate")]
    fn bitrate(&self) -> ZResult<u32>;

    #[zbus(property, name = "AvailableRefreshRates")]
    fn available_refresh_rates(&self) -> ZResult<Vec<f64>>;

    #[zbus(property, name = "PreferredRefreshRate")]
    fn preferred_refresh_rate(&self) -> ZResult<f64>;

    #[zbus(property, name = "SpeakerChannels")]
    fn speaker_channels(&self) -> ZResult<u32>;

    #[zbus(property, name = "SpeakerSampleRate")]
    fn speaker_sample_rate(&self) -> ZResult<u32>;

    #[zbus(property, name = "MicChannels")]
    fn mic_channels(&self) -> ZResult<u32>;

    #[zbus(property, name = "MicSampleRate")]
    fn mic_sample_rate(&self) -> ZResult<u32>;

    #[zbus(property, name = "HandTracking")]
    fn hand_tracking(&self) -> ZResult<bool>;

    #[zbus(property, name = "EyeGaze")]
    fn eye_gaze(&self) -> ZResult<bool>;

    #[zbus(property, name = "FaceTracking")]
    fn face_tracking(&self) -> ZResult<bool>;

    #[zbus(property, name = "SupportedCodecs")]
    fn supported_codecs(&self) -> ZResult<Vec<String>>;

    #[zbus(property, name = "SystemName")]
    fn system_name(&self) -> ZResult<String>;

    #[zbus(property, name = "Pin")]
    fn pin(&self) -> ZResult<String>;

    #[zbus(property, name = "KnownKeys")]
    fn known_keys(&self) -> ZResult<Vec<(String, String, i64)>>;

    #[zbus(property, name = "PairingEnabled")]
    fn pairing_enabled(&self) -> ZResult<bool>;

    #[zbus(property, name = "EncryptionEnabled")]
    fn encryption_enabled(&self) -> ZResult<bool>;

    #[zbus(property, name = "ClientTab")]
    fn client_tab(&self) -> ZResult<String>;

    #[zbus(name = "Disconnect")]
    fn disconnect(&self) -> ZResult<()>;

    #[zbus(name = "Quit")]
    fn quit(&self) -> ZResult<()>;

    #[zbus(name = "RevokeKey")]
    fn revoke_key(&self, public_key: &str) -> ZResult<()>;

    #[zbus(name = "RenameKey")]
    fn rename_key(&self, public_key: &str, name: &str) -> ZResult<()>;

    #[zbus(name = "EnablePairing")]
    fn enable_pairing(&self, timeout_secs: i32) -> ZResult<String>;

    #[zbus(name = "DisablePairing")]
    fn disable_pairing(&self) -> ZResult<()>;

    #[zbus(name = "SetClientTab")]
    fn set_client_tab(&self, tab: &str) -> ZResult<()>;

    #[zbus(signal, name = "ServerError")]
    fn server_error(&self, where_: &str, message: &str) -> ZResult<()>;
}
