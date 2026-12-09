pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Controls as Controls
import org.kde.kirigami as Kirigami

import io.github.wivrn.wivrn

Kirigami.ScrollablePage {
    title: "Troubleshoot"
    id: page

    Kirigami.Theme.colorSet: Kirigami.Theme.View

    Kirigami.CardsLayout {
        maximumColumns: 1
        rowSpacing: Kirigami.Units.largeSpacing * 2

        TroubleshootCard {
            title: "I cannot find the DynaconVR app on my headset"
            details: "If you installed DynaconVR over USB on a Meta or Pico headset, the app is in the \"unknown sources\" section."
        }
        TroubleshootCard {
            title: "I cannot see my computer in the DynaconVR app"
            details: "If you have a firewall, make sure that port 5353/UDP is open."
        }
        TroubleshootCard {
            title: "Connecting remains stuck on \"Connection to ...\""
            details: "If you have a firewall, make sure that port 9757 is open both for TCP and UDP."
        }
        TroubleshootCard {
            title: "Connection fails with \"no route to host\""
            details: "If you have a firewall, make sure that port 9757 is open both for TCP and UDP."
        }
        TroubleshootCard {
            title: "I have an \"Incompatible DynaconVR Server\" error on my headset"
            details: "<p>The version of the headset app and the server on your computer must match.</p><ul><li>The headset app version is in the \"About\" page</li><li>The server version is <b>%1</b></li></ul>".arg(ApkInstaller.currentVersion)
        }
        TroubleshootCard {
            title: "I have a \"Pairing is disabled\" error"
            details: "If you have reinstalled the server or the client or if you want to connect another headset, you must enable pairing before connecting." + "\n\n" + (WivrnServer.pairingEnabled ? "Pairing is currently enabled with PIN %1.".arg(WivrnServer.pin) : "Pairing is currently disabled.")

            actions: [
                Kirigami.Action {
                    text: "Enable pairing"
                    visible: !WivrnServer.pairingEnabled
                    onTriggered: WivrnServer.enable_pairing()
                },
                Kirigami.Action {
                    text: "Disable pairing"
                    visible: WivrnServer.pairingEnabled
                    onTriggered: WivrnServer.disable_pairing()
                }
            ]
        }
        TroubleshootCard {
            title: "I have no sound on my headset"
            details: "When the headset is connected, select \"DynaconVR\" as the default audio output device for applications to use it."
        }
        TroubleshootCard {
            title: "Some games fail to start or have input issues"
            details: "For game specific issues, check on <a href=\"https://db.vronlinux.org/\">vronlinux DB</a> if there are known bugs or workarounds."
        }
    }

    footer: Controls.DialogButtonBox {
        standardButtons: Controls.DialogButtonBox.NoButton
        onAccepted: applicationWindow().pageStack.pop()

        Controls.Button {
            text: "Back"
            icon.name: "go-previous"
            Controls.DialogButtonBox.buttonRole: Controls.DialogButtonBox.AcceptRole
        }
    }

    actions: [
        Kirigami.Action {
            text: "Report an issue"
            icon.source: Qt.resolvedUrl("Github.svg")
            onTriggered: Qt.openUrlExternally("https://github.com/WiVRn/WiVRn/issues")
        },
        Kirigami.Action {
            text: "Ask on Discord"
            icon.source: Qt.resolvedUrl("Discord.svg")
            onTriggered: Qt.openUrlExternally("https://discord.gg/EHAYe3tTYa")
        },
        Kirigami.Action {
            text: "Open server logs"
            icon.name: "viewlog-symbolic"
            onTriggered: WivrnServer.open_server_logs()
        }
    ]

    Shortcut {
        sequences: [StandardKey.Cancel]
        onActivated: {if (isCurrentPage) applicationWindow().pageStack.pop();}
    }
}
