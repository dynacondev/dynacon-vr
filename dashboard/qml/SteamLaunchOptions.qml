import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as Controls
import io.github.wivrn.wivrn

ColumnLayout {
    Controls.Label {
        text: "For Steam games, right click on the game in Steam, go in Properties > General and paste this in \"Launch options\":"
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
    }

    RowLayout {
        Controls.TextField {
            text: WivrnServer.steamCommand
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
            readOnly: true
            // cursorVisible: true
            Controls.ToolTip.text: "Paste this in the Steam launch options for the app you want to start"
            Controls.ToolTip.visible: hovered
            Controls.ToolTip.delay: 1000
        }

        Controls.Button {
            text: "Copy"
            icon.name: "edit-copy-symbolic"
            onClicked: {
                WivrnServer.copy_steam_command();
                showPassiveNotification("Copied Steam launch command", 2000);
            }
        }
    }
}
