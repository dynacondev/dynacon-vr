pragma ComponentBehavior: Bound
import QtQml
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as Controls
import org.kde.kirigami as Kirigami

import io.github.wivrn.wivrn

Kirigami.ScrollablePage {
    id: headsets
    title: "Headsets"

    // flickable.interactive: false

    property date now: new Date()

    Timer {
        interval: 1000
        running: true
        repeat: true
        onTriggered: headsets.now = new Date();
    }

    function fuzzy_relative_date(then) {
        var time_difference = (headsets.now.getTime() - then.getTime()) / 1000;

        if (time_difference < 60)
            return ((Math.round(time_difference)) === 1 ? "Last connection: %1 second ago" : "Last connection: %1 seconds ago").arg(Math.round(time_difference));
        if (time_difference < 3600)
            return ((Math.round(time_difference / 60)) === 1 ? "Last connection: %1 minute ago" : "Last connection: %1 minutes ago").arg(Math.round(time_difference / 60));
        if (time_difference < 86400)
            return ((Math.round(time_difference / 3600)) === 1 ? "Last connection: %1 hour ago" : "Last connection: %1 hours ago").arg(Math.round(time_difference / 3600));

        return ((Math.round(time_difference / 86400)) === 1 ? "Last connection: %1 day ago" : "Last connection: %1 days ago").arg(Math.round(time_difference / 86400));
    }

    Kirigami.PromptDialog {
        id: rename_headset
        title: "Rename headset"

        property string publicKey
        property alias headset_name: text_field.text

        standardButtons: Kirigami.Dialog.NoButton
        customFooterActions: [
            Kirigami.Action {
                text: "Rename"
                icon.name: "dialog-ok"
                onTriggered: rename_headset.accept()

                enabled: rename_headset.headset_name != ""
            },
            Kirigami.Action {
                text: "Cancel"
                icon.name: "dialog-cancel"
                onTriggered: rename_headset.close()
            }
        ]
        ColumnLayout {
            Controls.TextField {
                id: text_field
                Layout.fillWidth: true
                placeholderText: "Headset name…"
            }
        }

        onAccepted: {
            WivrnServer.rename_key(rename_headset.publicKey, rename_headset.headset_name);
            rename_headset.close();
        }

        Shortcut {
            sequences: ["Enter", "Return"]
            onActivated: rename_headset.accept()
        }

        onAboutToShow: text_field.selectAll()
    }

    Component {
        id: headset_delegate
        Kirigami.Card {
            id: headset
            required property string name
            required property string publicKey
            required property bool hasLastConnection
            required property date lastConnection

            contentItem: GridLayout {
                id: delegate_layout
                rowSpacing: Kirigami.Units.largeSpacing
                columnSpacing: Kirigami.Units.largeSpacing
                columns: 3

                Controls.Label {
                    Layout.fillWidth: true
                    Layout.column: 0
                    Layout.row: 0
                    wrapMode: Text.WordWrap
                    font.pixelSize: 20
                    text: headset.name
                }

                Controls.Label {
                    Layout.fillWidth: true
                    Layout.column: 0
                    Layout.row: 1
                    wrapMode: Text.WordWrap
                    text: headset.hasLastConnection ? headsets.fuzzy_relative_date(headset.lastConnection) : ""
                }

                Controls.Button {
                    Layout.column: 1
                    Layout.rowSpan: 2
                    text: "Rename"
                    icon.name: "edit-symbolic"
                    onClicked: {
                        rename_headset.publicKey = headset.publicKey;
                        rename_headset.headset_name = headset.name;
                        rename_headset.open();
                    }
                }

                Controls.Button {
                    Layout.column: 2
                    Layout.rowSpan: 2
                    text: "Remove"
                    icon.name: "delete-symbolic"
                    onClicked: WivrnServer.revoke_key(headset.publicKey)
                }
            }
        }
    }

    header: RowLayout {
        Kirigami.InlineMessage {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.topMargin: 2 * Kirigami.Units.largeSpacing
            Layout.leftMargin: 2 * Kirigami.Units.largeSpacing
            Layout.rightMargin: 2 * Kirigami.Units.largeSpacing
            text: "Pairing enabled, PIN: %1".arg(WivrnServer.pin)
            type: Kirigami.MessageType.Information
            visible: WivrnServer.pairingEnabled && !placeholder_message.visible
            actions: [
                Kirigami.Action {
                    text: "Disable pairing"
                    onTriggered: WivrnServer.disable_pairing()
                }
            ]
        }
    }

    Kirigami.CardsListView {
        model: WivrnServer.knownKeys
        delegate: headset_delegate

        Kirigami.PlaceholderMessage {
            id: placeholder_message
            anchors.centerIn: parent
            width: parent.width - (Kirigami.Units.largeSpacing * 4)

            visible: parent.count == 0

            text: WivrnServer.pairingEnabled ? "Start the DynaconVR app on your headset and use the PIN: %1".arg(WivrnServer.pin) : "Enable pairing to allow your headset to connect to this computer"

            // explanation: ""

            helpfulAction: Kirigami.Action {
                text: "Enable pairing"
                onTriggered: WivrnServer.enable_pairing()
                enabled: !WivrnServer.pairingEnabled
            }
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
            text: "Pair a new headset"
            icon.name: "list-add-symbolic"
            onTriggered: WivrnServer.enable_pairing()
            enabled: !WivrnServer.pairingEnabled
        }
    ]

    Shortcut {
        sequences: [StandardKey.Cancel]
        onActivated: {if (isCurrentPage) applicationWindow().pageStack.pop();}
    }
}
