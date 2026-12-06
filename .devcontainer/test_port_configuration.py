"""Check host-network editor forwarding policy without Docker or GPU imports."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class HostNetworkPortsTest(unittest.TestCase):
    def test_host_network_does_not_create_or_restore_application_tunnels(self):
        """Host-network listeners must be reached directly, not through themselves."""
        config = json.loads((ROOT / ".devcontainer/devcontainer.json").read_text())
        self.assertIn("--network=host", config["runArgs"])
        self.assertEqual(config.get("forwardPorts"), [])
        self.assertEqual(
            config.get("otherPortsAttributes"), {"onAutoForward": "ignore"}
        )
        settings = config["customizations"]["vscode"]["settings"]
        for key in ("remote.autoForwardPorts", "remote.restoreForwardedPorts"):
            with self.subTest(setting=key):
                self.assertIs(settings.get(key), False)

        workspace_settings_path = ROOT / ".vscode/settings.json"
        if workspace_settings_path.is_file():
            workspace = json.loads(workspace_settings_path.read_text())
            for key in ("remote.autoForwardPorts", "remote.restoreForwardedPorts"):
                with self.subTest(workspace_setting=key):
                    self.assertIsNot(workspace.get(key), True)


if __name__ == "__main__":
    unittest.main()
