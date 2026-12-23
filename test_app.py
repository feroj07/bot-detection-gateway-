"""Automated test suite for Bot Detection Gateway."""
import os
import tempfile
import unittest
import json
import app
import pipeline


class BotDetectionGatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls._orig_db = app.DB_FILE
        app.DB_FILE = os.path.join(cls._tmp.name, "test_users.db")
        app.init_db()
        app.app.config["TESTING"] = True
        cls.client = app.app.test_client()

    @classmethod
    def tearDownClass(cls):
        app.DB_FILE = cls._orig_db
        cls._tmp.cleanup()

    def test_01_index_page(self):
        """Test home page loads with HTTP 200."""
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Secure Access", res.data)

    def test_02_register_user(self):
        """Test new user registration."""
        res = self.client.post(
            "/register",
            json={
                "username": "alice",
                "password": "Password@123",
                "confirm": "Password@123",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data.get("ok"))

    def test_03_register_duplicate(self):
        """Test duplicate username rejected."""
        res = self.client.post(
            "/register",
            json={
                "username": "alice",
                "password": "Password@123",
                "confirm": "Password@123",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertFalse(data.get("ok"))

    def test_04_bot_attack_detection(self):
        """Test straight-line bot simulation is identified as BOT."""
        moves = [[i * 0.01, 100 + i * 15, 200 + i * 8] for i in range(40)]
        keys = [[i * 0.05, i * 0.05 + 0.01] for i in range(10)]
        res = self.client.post(
            "/score",
            json={
                "moves": moves,
                "keys": keys,
                "clicks": [0.45],
                "scrolls": [],
                "source": "simulated bot",
                "save": False,
                "signals": {"webdriver": False, "headless": False, "honeypot": False},
                "username": "demo",
                "password": "Demo@123",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("label"), "BOT")
        self.assertEqual(data.get("decision"), "block")
        self.assertEqual(data.get("final"), "ACCESS DENIED")

    def test_05_selenium_rule_detection(self):
        """Test automation rules trigger when webdriver or honeypot is present."""
        res = self.client.post(
            "/score",
            json={
                "moves": [[0, 10, 10], [0.1, 20, 20], [0.2, 30, 30]],
                "keys": [[0.05, 0.1]],
                "clicks": [],
                "scrolls": [],
                "source": "selenium test",
                "save": False,
                "signals": {"webdriver": True, "headless": False, "honeypot": True},
                "username": "demo",
                "password": "Demo@123",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data.get("label"), "BOT")
        self.assertEqual(data.get("decision"), "block")

    def test_06_dashboard(self):
        """Test dashboard renders properly with calculations and averages."""
        res = self.client.post(
            "/score",
            json={
                "moves": [[0, 100, 100], [0.05, 120, 150], [0.1, 140, 180]],
                "keys": [[0.02, 0.08], [0.12, 0.18]],
                "clicks": [0.2],
                "scrolls": [],
                "source": "test",
                "save": False,
                "signals": {},
                "username": "demo",
                "password": "Demo@123",
            },
        )
        rid = res.get_json()["id"]
        dash_res = self.client.get(f"/dashboard/{rid}")
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(b"Bot Detection Dashboard", dash_res.data)

    def test_07_download_report(self):
        """Test report docx download."""
        res = self.client.get("/download/report")
        self.assertEqual(res.status_code, 200)
        self.assertGreater(len(res.data), 10000)

    def test_08_users_and_history(self):
        """Test users and history pages."""
        u_res = self.client.get("/users")
        self.assertEqual(u_res.status_code, 200)
        h_res = self.client.get("/history")
        self.assertEqual(h_res.status_code, 200)
        d_res = self.client.get("/data")
        self.assertEqual(d_res.status_code, 200)


if __name__ == "__main__":
    unittest.main()
