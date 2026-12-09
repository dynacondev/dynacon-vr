pragma ComponentBehavior: Bound

import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as Controls
import org.kde.kirigami as Kirigami

import io.github.wivrn.wivrn

Kirigami.ScrollablePage {
    id: headsets
    title: "Headset statistics"

    Connections {
        target: WivrnServer
        function onHeadsetConnectedChanged(value) {
            if (!value)
                applicationWindow().pageStack.pop();
        }
    }

    // TODO: bling

    // Controls.Label {
	   //  anchors.fill: parent
	   //  horizontalAlignment: Qt.AlignHCenter
	   //  verticalAlignment: Qt.AlignVCenter
	   //  text: "Connected headset"
    // }

    footer: Controls.DialogButtonBox {
        standardButtons: Controls.DialogButtonBox.NoButton
        onAccepted: applicationWindow().pageStack.pop()

        Controls.Button {
            text: "Back"
            icon.name: "go-previous"
            Controls.DialogButtonBox.buttonRole: Controls.DialogButtonBox.AcceptRole
        }
    }

    Shortcut {
        sequences: [StandardKey.Cancel]
        onActivated: {if (isCurrentPage) applicationWindow().pageStack.pop();}
    }
}
