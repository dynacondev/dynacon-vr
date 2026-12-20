use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoder {
    Auto,
    Nvenc,
    Vaapi,
    X264,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Auto,
    H264,
    H265,
    Av1,
}

/// A choice for the OpenVR compatibility library.
///
/// Mirrors the options the old dashboard offered: the default
/// (auto-detected) library, one of the known installed libraries, a
/// custom path, or none at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenVrOption {
    /// Auto-detect (removes the setting).
    Default,
    /// A known library at the given path.
    Library(String),
    /// Free-form path, typed by the user.
    Custom,
    /// Turn OpenVR compatibility off (`-`).
    Disabled,
}

impl std::fmt::Display for OpenVrOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenVrOption::Default => write!(f, "Default"),
            OpenVrOption::Library(path) => write!(f, "{}", library_name(path)),
            OpenVrOption::Custom => write!(f, "Custom…"),
            OpenVrOption::Disabled => write!(f, "Disabled"),
        }
    }
}

/// A friendly name for a library path, e.g. `/opt/xrizer` → `Xrizer`.
pub fn library_name(path: &str) -> String {
    let base = path
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(path);
    let mut chars = base.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => base.to_string(),
    }
}

impl std::fmt::Display for Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl Encoder {
    pub fn as_str(self) -> &'static str {
        match self {
            Encoder::Auto => "auto",
            Encoder::Nvenc => "nvenc",
            Encoder::Vaapi => "vaapi",
            Encoder::X264 => "x264",
            Encoder::Vulkan => "vulkan",
        }
    }
    pub fn from_str(s: &str) -> Self {
        match s {
            "nvenc" => Encoder::Nvenc,
            "vaapi" => Encoder::Vaapi,
            "x264" => Encoder::X264,
            "vulkan" => Encoder::Vulkan,
            _ => Encoder::Auto,
        }
    }
}

impl std::fmt::Display for Codec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl Codec {
    pub fn as_str(self) -> &'static str {
        match self {
            Codec::Auto => "auto",
            Codec::H264 => "h264",
            Codec::H265 => "h265",
            Codec::Av1 => "av1",
        }
    }
    pub fn from_str(s: &str) -> Self {
        match s {
            "h264" | "avc" => Codec::H264,
            "h265" | "hevc" => Codec::H265,
            "av1" | "AV1" => Codec::Av1,
            _ => Codec::Auto,
        }
    }
}

fn can10bit(c: Codec) -> bool {
    matches!(c, Codec::H265 | Codec::Av1)
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub json: Value,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            json: Value::Object(Default::default()),
        }
    }
}

impl Settings {
    pub fn from_str(s: &str) -> Self {
        let json = serde_json::from_str(s).unwrap_or(Value::Object(Default::default()));
        let json = if json.is_object() {
            json
        } else {
            Value::Object(Default::default())
        };
        Self { json }
    }

    pub fn to_string_pretty(&self) -> String {
        serde_json::to_string_pretty(&self.json).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn simple_config(&self) -> bool {
        match self.json.get("encoder") {
            None => true,
            Some(Value::String(_)) => true,
            Some(Value::Object(_)) => true,
            Some(Value::Array(arr)) => {
                let mut enc = None;
                let mut codec = None;
                for item in arr {
                    let e = encoder_for_item(item);
                    if let Some(prev) = enc
                        && prev != e
                    {
                        return false;
                    }
                    enc = Some(e);
                    let c = codec_for_item(item);
                    if let Some(prev) = codec
                        && prev != c
                    {
                        return false;
                    }
                    codec = Some(c);
                }
                true
            }
            _ => false,
        }
    }

    pub fn encoder(&self) -> Encoder {
        match self.json.get("encoder") {
            None => Encoder::Auto,
            Some(Value::String(s)) => Encoder::from_str(s),
            Some(Value::Object(o)) => o
                .get("encoder")
                .and_then(|v| v.as_str())
                .map(Encoder::from_str)
                .unwrap_or(Encoder::Auto),
            Some(Value::Array(arr)) => arr.first().map(encoder_for_item).unwrap_or(Encoder::Auto),
            _ => Encoder::Auto,
        }
    }

    pub fn set_encoder(&mut self, value: Encoder) {
        if value == self.encoder() {
            return;
        }
        match value {
            Encoder::Auto => {
                self.json.as_object_mut().map(|o| o.remove("encoder"));
            }
            _ => {
                self.json["encoder"] = Value::String(value.as_str().to_string());
            }
        }
        // codec resets to Auto
        if self.codec() != Codec::Auto {
            // ensure no codec key remains
            if let Some(Value::Object(o)) = self.json.get_mut("encoder") {
                o.remove("codec");
            }
        }
        if self.tenbit() && !can10bit(self.codec()) {
            self.set_tenbit(false);
        }
    }

    pub fn codec(&self) -> Codec {
        match self.json.get("encoder") {
            None => Codec::Auto,
            Some(Value::String(_)) => Codec::Auto,
            Some(Value::Object(o)) => o
                .get("codec")
                .and_then(|v| v.as_str())
                .map(Codec::from_str)
                .unwrap_or(Codec::Auto),
            Some(Value::Array(arr)) => arr.first().map(codec_for_item).unwrap_or(Codec::Auto),
            _ => Codec::Auto,
        }
    }

    pub fn set_codec(&mut self, value: Codec) {
        let old = self.codec();
        // mirror simplified logic for string/object
        match self.json.get("encoder").cloned() {
            None => {}
            Some(Value::String(enc)) => {
                if value == Codec::Auto {
                    // keep string
                } else {
                    self.json["encoder"] =
                        serde_json::json!({"encoder": enc, "codec": value.as_str()});
                }
            }
            Some(Value::Object(mut o)) => {
                if value == Codec::Auto {
                    if let Some(enc) = o.get("encoder").cloned() {
                        self.json["encoder"] = enc;
                    } else {
                        self.json.as_object_mut().map(|o| o.remove("encoder"));
                    }
                } else {
                    o.insert(
                        "codec".to_string(),
                        Value::String(value.as_str().to_string()),
                    );
                    self.json["encoder"] = Value::Object(o);
                }
            }
            Some(Value::Array(arr)) => {
                let mut new_arr = Vec::new();
                for item in arr {
                    match item {
                        Value::String(enc) => {
                            if value == Codec::Auto {
                                new_arr.push(Value::String(enc));
                            } else {
                                new_arr.push(
                                    serde_json::json!({"encoder": enc, "codec": value.as_str()}),
                                );
                            }
                        }
                        Value::Object(mut o) => {
                            if value == Codec::Auto {
                                o.remove("codec");
                                new_arr.push(Value::Object(o));
                            } else {
                                o.insert(
                                    "codec".to_string(),
                                    Value::String(value.as_str().to_string()),
                                );
                                new_arr.push(Value::Object(o));
                            }
                        }
                        other => new_arr.push(other),
                    }
                }
                self.json["encoder"] = Value::Array(new_arr);
            }
            _ => {}
        }
        if value != old && can10bit(value) != can10bit(old) {
            self.set_tenbit(can10bit(value));
        }
    }

    pub fn tenbit(&self) -> bool {
        self.json.get("bit-depth").and_then(|v| v.as_i64()) == Some(10)
    }

    pub fn set_tenbit(&mut self, value: bool) {
        if self.codec() == Codec::Auto {
            self.json.as_object_mut().map(|o| o.remove("bit-depth"));
        } else {
            self.json["bit-depth"] = Value::Number((if value { 10 } else { 8 }).into());
        }
    }

    pub fn can10bit(&self) -> bool {
        can10bit(self.codec())
    }

    pub fn allowed_codecs(&self) -> Vec<Codec> {
        match self.encoder() {
            Encoder::Auto => vec![Codec::Auto],
            Encoder::Nvenc | Encoder::Vaapi => {
                vec![Codec::Auto, Codec::H264, Codec::H265, Codec::Av1]
            }
            Encoder::Vulkan => vec![Codec::Auto, Codec::H264, Codec::H265],
            Encoder::X264 => vec![Codec::H264],
        }
    }

    pub fn tcp_only(&self) -> bool {
        self.json
            .get("tcp-only")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }
    pub fn set_tcp_only(&mut self, v: bool) {
        self.json["tcp-only"] = Value::Bool(v);
    }

    pub fn port(&self) -> i64 {
        self.json
            .get("port")
            .and_then(|v| v.as_i64())
            .unwrap_or(9757)
    }
    pub fn set_port(&mut self, v: i64) {
        self.json["port"] = Value::Number(v.into());
    }

    pub fn hostname(&self) -> String {
        self.json
            .get("hostname")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string()
    }
    pub fn set_hostname(&mut self, v: String) {
        if v.is_empty() {
            self.json.as_object_mut().map(|o| o.remove("hostname"));
        } else {
            self.json["hostname"] = Value::String(v);
        }
    }

    pub fn application(&self) -> String {
        match self.json.get("application") {
            None => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => {
                let tokens: Vec<String> = arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect();
                escape_string(&tokens)
            }
            _ => String::new(),
        }
    }
    pub fn set_application(&mut self, v: String) {
        if v.is_empty() {
            self.json.as_object_mut().map(|o| o.remove("application"));
        } else {
            let tokens = unescape_string(&v);
            self.json["application"] =
                Value::Array(tokens.into_iter().map(Value::String).collect());
        }
    }

    pub fn openvr(&self) -> String {
        match self.json.get("openvr-compat-path") {
            None => String::new(),
            Some(Value::Null) => "-".to_string(),
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        }
    }
    pub fn set_openvr(&mut self, v: String) {
        if v == "-" {
            self.json["openvr-compat-path"] = Value::Null;
        } else if v.is_empty() {
            self.json
                .as_object_mut()
                .map(|o| o.remove("openvr-compat-path"));
        } else {
            self.json["openvr-compat-path"] = Value::String(v);
        }
    }

    pub fn hid_forwarding(&self) -> bool {
        self.json
            .get("hid-forwarding")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }
    pub fn set_hid_forwarding(&mut self, v: bool) {
        self.json["hid-forwarding"] = Value::Bool(v);
    }

    pub fn debug_gui(&self) -> bool {
        self.json
            .get("debug-gui")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }
    pub fn set_debug_gui(&mut self, v: bool) {
        self.json["debug-gui"] = Value::Bool(v);
    }

    pub fn steamvr_lh(&self) -> bool {
        self.json
            .get("use-steamvr-lh")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }
    pub fn set_steamvr_lh(&mut self, v: bool) {
        self.json["use-steamvr-lh"] = Value::Bool(v);
    }

    pub fn lh_max_extrapolation(&self) -> i64 {
        self.json
            .get("lh-max-extrapolation")
            .and_then(|v| v.as_i64())
            .unwrap_or(50)
    }
    pub fn set_lh_max_extrapolation(&mut self, v: i64) {
        if v == -1 {
            self.json
                .as_object_mut()
                .map(|o| o.remove("lh-max-extrapolation"));
        } else {
            self.json["lh-max-extrapolation"] = Value::Number(v.into());
        }
    }
    pub fn lh_max_extrapolation_enabled(&self) -> bool {
        self.json
            .get("lh-max-extrapolation")
            .map(|v| v.is_number())
            .unwrap_or(false)
    }

    pub fn lh_stick_deadzone(&self) -> f64 {
        self.json
            .get("lh-stick-deadzone")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0)
    }
    pub fn set_lh_stick_deadzone(&mut self, v: f64) {
        self.json["lh-stick-deadzone"] = serde_json::json!(v);
    }
}

fn encoder_for_item(item: &Value) -> Encoder {
    if let Some(s) = item.as_str() {
        return Encoder::from_str(s);
    }
    if let Some(o) = item.as_object()
        && let Some(e) = o.get("encoder").and_then(|v| v.as_str())
    {
        return Encoder::from_str(e);
    }
    Encoder::Auto
}

fn codec_for_item(item: &Value) -> Codec {
    if let Some(o) = item.as_object()
        && let Some(c) = o.get("codec").and_then(|v| v.as_str())
    {
        return Codec::from_str(c);
    }
    Codec::Auto
}

pub fn escape_string(tokens: &[String]) -> String {
    let mut out = String::new();
    for (i, tok) in tokens.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        for c in tok.chars() {
            if " '\"\\\\".contains(c) {
                out.push('\\');
            }
            out.push(c);
        }
    }
    out
}

pub fn unescape_string(s: &str) -> Vec<String> {
    let mut result = vec![String::new()];
    let chars = s.chars().peekable();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    for c in chars {
        if escaped {
            result.last_mut().unwrap().push(c);
            escaped = false;
            continue;
        }
        if in_single {
            if c == '\\' {
                escaped = true;
            } else if c == '\'' {
                in_single = false;
            } else {
                result.last_mut().unwrap().push(c);
            }
            continue;
        }
        if in_double {
            if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_double = false;
            } else {
                result.last_mut().unwrap().push(c);
            }
            continue;
        }
        match c {
            '\\' => escaped = true,
            '\'' => in_single = true,
            '"' => in_double = true,
            ' ' => {
                if !result.last().unwrap().is_empty() {
                    result.push(String::new());
                }
            }
            _ => result.last_mut().unwrap().push(c),
        }
    }
    if result.last().unwrap().is_empty() && result.len() > 1 {
        result.pop();
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_encoder() {
        let mut s = Settings::default();
        s.set_encoder(Encoder::Nvenc);
        assert_eq!(s.encoder(), Encoder::Nvenc);
    }
    #[test]
    fn tenbit() {
        let mut s = Settings::default();
        s.set_encoder(Encoder::Nvenc);
        s.set_codec(Codec::H265);
        assert!(s.can10bit());
    }
}
