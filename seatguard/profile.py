"""Local owner templates and recovery credentials."""

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROFILE_FILE = ROOT / ".seatguard" / "profile.json"
MODEL_DIR = ROOT / "models"
PIN_FORMAT = re.compile(r"[0-9]{6,10}")
TEMPLATES_PER_POSE = 3


@dataclass(frozen=True)
class Seat:
    x: float
    y: float
    width: float

    @property
    def bounds(self):
        horizontal = max(0.13, self.width * 0.65)
        vertical = max(0.20, self.width * 0.8)
        return self.x - horizontal, self.y - vertical, self.x + horizontal, self.y + vertical

    def contains(self, face):
        x, y, w, h = face
        left, top, right, bottom = self.bounds
        return (
            left <= x + w / 2 <= right and top <= y + h / 2 <= bottom
            and self.width * 0.64 <= w <= self.width * 1.9
        )

    def close(self, face):
        x, y, w, _ = face
        return abs(x + w / 2 - self.x) <= max(0.32, self.width * 1.55) and w >= self.width * 0.52

    def torso_close(self, body):
        x, y, w, h = body
        return (
            abs(x + w / 2 - self.x) <= max(0.14, self.width * 0.72)
            and abs(y + h * 0.22 - self.y) <= 0.30
            and self.width * 1.18 <= w <= 0.97 and h >= 0.22
        )


@dataclass(frozen=True)
class Profile:
    seat: Seat
    templates: tuple[tuple[float, ...], ...]
    neutral_yaw: float
    salt: str
    pin_hash: str

    def check_pin(self, pin):
        return PIN_FORMAT.fullmatch(pin) is not None and hmac.compare_digest(
            self.pin_hash, hash_pin(pin, bytes.fromhex(self.salt))
        )


def hash_pin(pin, salt):
    return hashlib.scrypt(pin.encode("ascii"), salt=salt, n=16384, r=8, p=1).hex()


def finish_profile(seat, templates, neutral_yaw, pin):
    if not PIN_FORMAT.fullmatch(pin):
        raise ValueError("Choose a recovery PIN with 6–10 digits.")
    salt = secrets.token_bytes(16)
    return Profile(seat, templates, neutral_yaw, salt.hex(), hash_pin(pin, salt))


def save_profile(profile, path=PROFILE_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump({"version": 1, **asdict(profile)}, file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_profile(path=PROFILE_FILE):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("The saved owner profile is damaged. Restore its backup or move it out of .seatguard to enroll again.") from error
    try:
        seat = Seat(**data["seat"])
        templates = tuple(tuple(map(float, row)) for row in data["templates"])
        yaw = float(data["neutral_yaw"])
        salt = bytes.fromhex(data["salt"])
        digest = bytes.fromhex(data["pin_hash"])
        if (
            data["version"] != 1 or len(templates) != 3 * TEMPLATES_PER_POSE
            or any(len(row) != 128 or not all(map(math.isfinite, row)) for row in templates)
            or not 0 <= seat.x <= 1 or not 0 <= seat.y <= 1 or not 0.06 <= seat.width <= 0.85
            or not math.isfinite(yaw) or abs(yaw) > 0.25 or len(salt) != 16 or len(digest) != 64
        ):
            raise ValueError("Invalid owner profile")
        return Profile(seat, templates, yaw, salt.hex(), digest.hex())
    except (TypeError, KeyError, ValueError) as error:
        raise ValueError("The saved owner profile is damaged. Restore its backup or move it out of .seatguard to enroll again.") from error
