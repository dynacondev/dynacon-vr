import QtCore as Core
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as Controls
import Qt.labs.platform
import org.kde.kirigami as Kirigami

import io.github.wivrn.wivrn

Kirigami.ApplicationWindow {
    id: root
    title: "DynaconVR Dashboard"

    ConnectUsbDialog {
        id: select_usb_device
    }

    SystemTrayIcon {
        id: systray
        visible: true
        icon.source: Qt.resolvedUrl("wivrn.svg")
        onActivated: root.visible = !root.visible
    }

    Component{
        id: error_template
        Kirigami.InlineMessage{
            visible: true
            property string where
            property string message

            Layout.fillWidth: true
            text: where + (where ? "\n" : "") + message
            type: Kirigami.MessageType.Error
            showCloseButton: true
        }
    }

    onClosing: (close) => {
        if (WivrnServer.ownServer && WivrnServer.sessionRunning)
        {
            close.accepted = false;
            confirm_close.open();
        } else {
            Qt.quit();
        }
    }

    Kirigami.PromptDialog {
        id: confirm_close
        title: "Quit DynaconVR"
        subtitle: "The DynaconVR Server is active.\nClosing the window will terminate it."
        iconName: "dialog-warning"
        popupType: Controls.Popup.Native
        standardButtons: Kirigami.Dialog.Ok | Kirigami.Dialog.Cancel
        onAccepted: Qt.quit()
    }

    width: 900
    height: 800

    property bool server_started: WivrnServer.serverStatus == WivrnServer.Started
    property bool json_loaded: false
    property bool prev_headset_connected: false

    property var configFileEntries: []
    property string lastOpenedConfigPath: ""
    property double lastOpenedConfigAt: 0
    function parseConfigFiles() {
        try {
            var parsed = JSON.parse(WivrnServer.configFiles || "[]");
            configFileEntries = Array.isArray(parsed) ? parsed : [];
        } catch (e) {
            configFileEntries = [];
        }
    }
    // Highest-precedence entry currently in use, or null
    function activeConfigEntry() {
        for (var i = configFileEntries.length - 1; i >= 0; i--) {
            if (configFileEntries[i].status === "used")
                return configFileEntries[i];
        }
        return null;
    }
    function openConfigEntry(entry) {
        if (!entry || entry.path === "")
            return;
        // Guard against double activation (delegate click + ComboBox activation)
        var now = Date.now();
        if (entry.path === lastOpenedConfigPath && now - lastOpenedConfigAt < 1000)
            return;
        lastOpenedConfigPath = entry.path;
        lastOpenedConfigAt = now;
        WivrnServer.openConfigLocation(entry.path, entry.status === "used" || entry.status === "invalid", entry.location === "host");
    }
    function configEntryLabel(id) {
        switch (id) {
        case "bundle":
            return "Bundled defaults (read-only)";
        case "host-usr-share":
            return "Host system data";
        case "host-etc":
            return "Host system config";
        case "host-xdg":
            return "Host user config";
        case "etc":
            return Settings.flatpak ? "Sandbox system config (ephemeral)" : "System config";
        case "xdg":
            return Settings.flatpak ? "App config (dashboard)" : "User config";
        default:
            return id;
        }
    }
    function configStatusText(status) {
        switch (status) {
        case "used":
            return "In use";
        case "missing":
            return "Not found";
        case "invalid":
            return "Invalid — see server log";
        case "skipped":
            return "Unavailable";
        default:
            return status;
        }
    }

    Connections {
        target: WivrnServer
        function onServerStatusChanged(value) {
            var started = value == WivrnServer.Started;

            // Only set the switch value if it has changed, to avoid loops
            if (switch_running.checked != started)
                switch_running.checked = started;

            // Set the visible property here because dismissing the message removes the binding
            if (value == WivrnServer.FailedToStart)
                message_failed_to_start.visible = true;

            if (DashboardSettings.first_run && started) {
                console.log("First run");
                root.pageStack.push(Qt.createComponent("WizardPage.qml").createObject());
                DashboardSettings.first_run = false;
            }
        }

        function onPairingEnabledChanged(value) {
            if (switch_pairing.checked != WivrnServer.pairingEnabled)
                switch_pairing.checked = WivrnServer.pairingEnabled;
        }

        function onServerError(info) {
            console.log(info.where);
            console.log(info.message);
            messages.append(error_template.createObject(
                null,
                {
                    where: info.where,
                    message: info.message
                }
            ));
        }

        function onJsonConfigurationChanged(value) {
            Settings.load(WivrnServer);
        }

        function onConfigFilesChanged() {
            parseConfigFiles();
        }
    }

    Connections {
        target: Avahi
        function onRunningChanged(value) {
            if (value) {
                if (WivrnServer.serverStatus != WivrnServer.Started) {
                    WivrnServer.start_server();
                    message_failed_to_start.visible = false;
                }
            }
        }
    }

    Component.onCompleted: {
        parseConfigFiles();
        if (WivrnServer.serverStatus == WivrnServer.Stopped)
            WivrnServer.start_server();

        if (DashboardSettings.last_run_version != ApkInstaller.currentVersion) {
            DashboardSettings.last_run_version = ApkInstaller.currentVersion;
        }
    }

    pageStack.globalToolBar.showNavigationButtons: Kirigami.ApplicationHeaderStyle.NoNavigationButtons
    pageStack.defaultColumnWidth: width // Force non-wide mode
    pageStack.interactive: false // Don't let the back/forward mouse button handle the pagestack

    pageStack.initialPage: Kirigami.ScrollablePage {
        ColumnLayout {
            anchors.fill: parent
            Repeater{
                model: ObjectModel {
                    id: messages

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Avahi daemon is not installed"
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && !Avahi.installed && !Avahi.running
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Avahi daemon is not started"
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && Avahi.installed && !Avahi.running
                        actions: [
                            Kirigami.Action {
                                visible: Avahi.canStart
                                text: "Fix it"
                                onTriggered: Avahi.start()
                            }
                        ]
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Firewall may not allow port 9757"
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && Firewall.needSetup && Settings.port == Settings.default_port
                        actions: [
                            Kirigami.Action {
                                text: "Fix it"
                                onTriggered: Firewall.doSetup()
                            }
                        ]
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "NVIDIA GPUs require at least driver version 565.77, current version is %1".arg(VulkanInfo.driverVersion)
                        type: Kirigami.MessageType.Error
                        showCloseButton: true
                        visible: VulkanInfo.driverId == "NvidiaProprietary" && VulkanInfo.driverVersionCode < 2371043328 /* Version 565.77 */
                        actions: [
                            Kirigami.Action {
                                text: "More info"
                                onTriggered: Qt.openUrlExternally("https://github.com/WiVRn/WiVRn/issues/180")
                            }
                        ]
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: Settings.flatpak ? "Vulkan drivers cannot be found, you may need to run \"flatpak update\"" : "Vulkan drivers cannot be found"
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && (VulkanInfo.type == VulkanInfo.SoftGPU || VulkanInfo.type == VulkanInfo.NoGPU)
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Use the Mesa (radv) driver for AMD GPUs\nHardware encoding with vaapi does not work with AMDVLK and AMDGPU-PRO"
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: VulkanInfo.driverId == "AmdProprietary" || VulkanInfo.driverId == "AmdOpenSource"
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "No OpenVR compatibility detected, Steam games won't be able to load VR.\nInstall xrizer or OpenComposite."
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: WivrnServer.openVRCompat.length == 0 && Settings.openvr == ""
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Steam is installed as a snap. Snaps are not compatible with DynaconVR."
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && Steam.snap
                    }

                    Kirigami.InlineMessage {
                        Layout.fillWidth: true
                        text: "Steam is installed as a flatpak but does not have sufficient permissions."
                        type: Kirigami.MessageType.Warning
                        showCloseButton: true
                        visible: DashboardSettings.show_system_checks && Steam.flatpakNeedPerm
                        actions: [
                            Kirigami.Action {
                                text: "Fix it"
                                onTriggered: Steam.fixFlatpakPerm()
                            }
                        ]
                    }

                    Kirigami.InlineMessage {
                        id: config_restart
                        Layout.fillWidth: true
                        text: "Restart the server for configuration changes to take effect"
                        type: Kirigami.MessageType.Information
                        showCloseButton: true
                        visible: false
                        actions: [
                            Kirigami.Action {
                                text: "Restart now"
                                onTriggered: {
                                    WivrnServer.restart_server();
                                    config_restart.visible = false;
                                }
                            }
                        ]
                        Connections {
                            target: Settings
                            function onSettingsChanged() {
                                if (WivrnServer.sessionRunning)
                                    config_restart.visible = true;
                            }
                        }
                        Connections {
                            target: WivrnServer
                            function onServerStatusChanged(value) {
                                config_restart.visible = false;
                            }
                        }
                    }

                    Kirigami.InlineMessage {
                        id: message_failed_to_start
                        Layout.fillWidth: true
                        text: "Server failed to start"
                        type: Kirigami.MessageType.Error
                        showCloseButton: true
                        // visible: WivrnServer.serverStatus == WivrnServer.FailedToStart
                        actions: [
                            Kirigami.Action {
                                text: "Open server logs"
                                onTriggered: WivrnServer.open_server_logs()
                            }
                        ]
                    }
                }
            }

            GridLayout {
                columns: 3

                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                columnSpacing: 0

                Image {
                    source: Qt.resolvedUrl("wivrn.svg")
                    // keep the logo compact so the server form keeps its space
                    sourceSize.width: 240
                    sourceSize.height: 240
                    Layout.columnSpan: parent.width < implicitWidth + main_form.implicitWidth ? 3 : 1
                }

                Kirigami.FormLayout {
                    id: main_form
                    Layout.alignment: Qt.AlignTop
                    Layout.horizontalStretchFactor: 0

                    Kirigami.Heading {
                        text: "Server status"
                        level: 1
                        type: Kirigami.Heading.Type.Primary
                    }

                    Controls.Switch {
                        Kirigami.FormData.label: "Running"
                        id: switch_running

                        checked: true
                        onCheckedChanged: {
                            if (checked && !root.server_started)
                                WivrnServer.start_server();
                            else if (!checked && root.server_started)
                                WivrnServer.stop_server();
                        }
                    }

                    RowLayout {
                        Kirigami.FormData.label: "Pairing"
                        enabled: root.server_started
                        Controls.Switch {
                            id: switch_pairing
                            onCheckedChanged: {
                                if (checked && !WivrnServer.pairingEnabled)
                                    WivrnServer.enable_pairing();
                                else if (!checked && WivrnServer.pairingEnabled)
                                    WivrnServer.disable_pairing();
                            }
                        }

                        Controls.Label {
                            visible: WivrnServer.pairingEnabled
                            text: WivrnServer.pin
                            font.pointSize: Kirigami.Theme.defaultFont.pointSize * 1.1
                        }
                    }

                    Kirigami.Heading {
                        text: "Headset status"
                        level: 1
                        type: Kirigami.Heading.Type.Primary
                        enabled: root.server_started
                    }

                    RowLayout {
                        Kirigami.FormData.label: "Headset"
                        enabled: root.server_started
                        Controls.Label {
                            text: WivrnServer.headsetConnected ? WivrnServer.systemName : "Not connected"
                        }

                        Controls.Button {
                            text: "Disconnect"
                            icon.name: "network-disconnect-symbolic"
                            onClicked: WivrnServer.disconnect_headset()
                            visible: root.server_started && WivrnServer.headsetConnected
                        }
                    }

                    // USB mode
                    Controls.Button {
                        Kirigami.FormData.label: "USB"
                        text: "Connect (wired)"
                        onClicked: select_usb_device.connect()
                        enabled: root.server_started && !WivrnServer.headsetConnected
                        visible: Adb.adbInstalled && select_usb_device.connected_headset_count > 0
                    }

                    Controls.Label {
                        Kirigami.FormData.label: "USB"
                        visible: !Adb.adbInstalled && !WivrnServer.headsetConnected
                        enabled: root.server_started
                        text: "ADB is not installed"
                    }

                    Controls.Label {
                        Kirigami.FormData.label: "USB"
                        visible: Adb.adbInstalled && select_usb_device.connected_headset_count == 0 && !WivrnServer.headsetConnected
                        enabled: root.server_started
                        text: "No headset is connected or your headset is not in developer mode";
                        Layout.fillWidth: true
                        wrapMode: Text.Wrap
                    }

                    Kirigami.Heading {
                        text: "Configuration files"
                        level: 1
                        type: Kirigami.Heading.Type.Primary
                        enabled: root.server_started
                    }

                    Controls.ComboBox {
                        id: config_combo
                        Kirigami.FormData.label: "Config files:"
                        enabled: root.server_started && root.configFileEntries.length > 0
                        model: root.configFileEntries
                        textRole: "path"
                        displayText: {
                            var active = activeConfigEntry();
                            if (active)
                                return configEntryLabel(active.id) + " — " + active.path;
                            return "No config file found";
                        }
                        delegate: Controls.ItemDelegate {
                            width: config_combo.width
                            contentItem: ColumnLayout {
                                Controls.Label {
                                    Layout.fillWidth: true
                                    text: configEntryLabel(modelData.id)
                                    font.bold: modelData.status === "used"
                                    elide: Text.ElideRight
                                }
                                Controls.Label {
                                    Layout.fillWidth: true
                                    text: modelData.path === "" ? configStatusText(modelData.status) : modelData.path
                                    opacity: 0.7
                                    elide: Text.ElideMiddle
                                }
                                Controls.Label {
                                    Layout.fillWidth: true
                                    text: configStatusText(modelData.status)
                                    opacity: 0.7
                                    color: modelData.status === "used" ? Kirigami.Theme.positiveTextColor : (modelData.status === "invalid" ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.textColor)
                                }
                            }
                            enabled: modelData.path !== ""
                            highlighted: config_combo.highlightedIndex === index
                            onClicked: {
                                config_combo.currentIndex = index;
                                config_combo.popup.close();
                                openConfigEntry(root.configFileEntries[index]);
                            }
                        }
                        onActivated: (index) => {
                            openConfigEntry(root.configFileEntries[index]);
                        }
                    }
                }
                Item {
                    // spacer item
                    Layout.fillWidth: true
                    Layout.horizontalStretchFactor: 1
                }
            }

            Kirigami.Separator {
                Layout.fillWidth: true
                visible: steam_info.visible
            }

            Kirigami.Heading {
                level: 1
                type: Kirigami.Heading.Type.Primary
                wrapMode: Text.WordWrap
                text: "Steam information"
                visible: steam_info.visible
            }
            SteamLaunchOptions {
                id: steam_info
                visible: root.server_started && WivrnServer.steamCommand != ""
            }

            Item {
                // spacer item
                Layout.fillHeight: true
            }
        }

        actions: [
            Kirigami.Action {
                text: "Wizard"
                icon.name: "tools-wizard-symbolic"
                onTriggered: root.pageStack.push(Qt.createComponent("WizardPage.qml").createObject())
                enabled: root.server_started
            },
            Kirigami.Action {
                text: "Install the app"
                icon.name: "install-symbolic"
                onTriggered: root.pageStack.push(Qt.createComponent("ApkInstallPage.qml").createObject())
                enabled: root.server_started && Adb.adbInstalled
                tooltip: {
                    if (!root.server_started)
                        return "";
                    if (!Adb.adbInstalled)
                        return "ADB is not installed";
                    return "";
                }
            },
            Kirigami.Action {
                text: "Headsets"
                icon.name: "item-symbolic"
                onTriggered: root.pageStack.push(Qt.createComponent("HeadsetsPage.qml").createObject())
                enabled: root.server_started
            },
            Kirigami.Action {
                text: "Settings"
                icon.name: "settings-configure-symbolic"
                onTriggered: root.pageStack.push(Qt.createComponent("SettingsPage.qml").createObject())
                enabled: root.server_started
            },
            Kirigami.Action {
                text: "About"
                icon.name: "help-about"
                onTriggered: root.pageStack.push(Qt.createComponent("About.qml").createObject())
            },
            Kirigami.Action {
                text: "Troubleshoot"
                icon.name: "help-contents-symbolic"
                onTriggered: root.pageStack.push(Qt.createComponent("TroubleshootPage.qml").createObject())
            }
        ]

        footer: Controls.Label {
            text: "Version %1".arg(ApkInstaller.currentVersion)
            horizontalAlignment: Text.AlignHCenter
            opacity: 0.6
            padding: Kirigami.Units.smallSpacing
        }
    }
}
